"""Row operations for a stream-ordered, cooperatively resident DAE2 grid.

A task reads or writes views of FP32 (batch, row, channel) matrices. A TMA
descriptor load supplies its operands while compute is working on earlier tasks.
Each count is single-use during a launch. The counted acquire/release edges cover
global output stores as well as consumers reusing the same scratch matrices.
"""

import math
import struct
from dataclasses import dataclass

import numpy as np
import torch

from . import runtime
from .instructions import ComputeInstruction, LoopC, RepeatM, TmaLoad1D
from .launcher import Launcher


def _bits(value):
    return struct.unpack("=i", struct.pack("=f", value))[0]


@dataclass
class _Task:
    op: str
    tensors: tuple
    args: tuple
    narrow_out: bool = False
    fp32_dot: bool = False
    narrow_weight: torch.Tensor | None = None
    cta_slice: slice | None = None
    once: bool = False


class TileMask:
    """Pack membership bits and an occupancy map for 16-query by 64-key tiles."""

    def __init__(self, allowed):
        if allowed.ndim != 3 or allowed.dtype != torch.bool:
            raise ValueError("expected a boolean (batch, queries, keys) mask")
        self.shape = allowed.shape
        b, rows, keys = self.shape
        qt, kt = (rows + 15) // 16, (keys + 63) // 64
        padded = torch.nn.functional.pad(allowed, (0, kt * 64 - keys, 0, qt * 16 - rows))
        shifts = torch.arange(32, dtype=torch.int32, device=allowed.device)
        bits = padded.view(b, qt * 16, kt * 2, 32).int() << shifts
        self.words = bits.sum(-1, dtype=torch.int32)
        self.nonempty = self.words.view(b, qt, 16, kt, 2).any(4).any(2).contiguous()
        self.panels = self.order = self.scatter_mask = None
        if rows and 0 < kt <= 32:
            slabs = torch.nn.functional.pad(self.words, (0, 0, 0, -(qt * 16) % 64)).reshape(
                b, -1, 64, kt, 2
            )
            used = slabs.any(4).any(2)
            full = (slabs == -1).all(4).all(2)
            shift = torch.arange(kt, dtype=torch.int32, device=allowed.device)
            self.panels = torch.stack(
                tuple((flags.int() << shift).sum(-1, dtype=torch.int32) for flags in (used, full)),
                -1,
            ).contiguous()


class RowTasks:
    packed_qkv = True

    def __init__(self):
        self.tasks = []

    def _add(self, op, tensors, args):
        self.tasks.append(_Task(op, tensors, args))

    def idle(self, ops, device):
        """Retain positions in a static image for a shape-selected inactive branch."""
        token = torch.empty(1, device=device)
        for op in ops:
            self._add(op, (*([None] * OUTPUT[op]), token), [0] * 15)

    @staticmethod
    def _matrix(x, shape):
        if x.dtype != torch.float32 or x.shape != shape or x.stride(-1) != 1:
            raise ValueError(f"expected FP32 rows {tuple(shape)} with contiguous channels")

    @staticmethod
    def _packed(x, size, dtype=torch.float32):
        if x.dtype != dtype or x.numel() != size or not x.is_contiguous():
            raise ValueError(f"expected {size} contiguous {dtype} values")

    def linear(
        self, x, weight, bias, out, activation=None, residual=None, *,
        swizzle_v=False, gates=None, fp32_dot=False,
    ):
        b, r, k = x.shape
        n = weight.shape[0]
        self._matrix(x, (b, r, k))
        packed = out.ndim == 4
        if packed:
            if (
                (
                    out.dtype != torch.float32
                    and not (isinstance(self, NarrowRows) and out.dtype == torch.float16)
                )
                or n % 96
                or out.shape != (b, n // 32, (r + 63) // 64, 2048)
                or out.data_ptr() % 16
                or any(s % 4 for s in out.stride()[:2])
                or out.stride(3) != 1
                or out.stride(2) != 2048
            ):
                raise ValueError("expected packed Q/K/V blocks for 32-channel heads")
        else:
            self._matrix(out, (b, r, n))
        if weight.shape != (n, k):
            raise ValueError("linear weight must have shape (output, input)")
        self._packed(weight, k * n)
        if bias is not None:
            self._packed(bias, n)
        act = {None: 0, "relu": 1, "gelu": 2, "gelu_tanh": 3, "leaky_relu": 4}[activation]
        extra, base_strides = (), ()
        if residual is not None:
            base, mask, selected, other = residual
            self._matrix(base, (b, r, n))
            self._packed(mask, b * r, torch.bool)
            self._packed(selected, n)
            self._packed(other, n)
            gates = torch.stack((other, selected)) if gates is None else gates
            self._packed(gates, 2 * n)
            extra = (None, None, base, mask, gates)
            base_strides = base.stride()[:2]
        self._add(
            "OP_TILED_LINEAR_TF32",
            (x, weight, bias, out, *extra),
            (
                b,
                r,
                k,
                n,
                *x.stride()[:2],
                *out.stride()[:2],
                act,
                3 if out.dtype == torch.float16 else int(packed) + int(swizzle_v),
                *base_strides,
            ),
        )
        self.tasks[-1].fp32_dot = fp32_dot

    def norm(self, x, out, layer, mask, predicted, known, *, scatter_mask=None):
        b, r, d = x.shape
        self._matrix(x, (b, r, d))
        self._matrix(out, (b, r, d))
        self._packed(mask, b * r, torch.bool)
        if len(predicted) != 2 or len(known) != 2:
            raise ValueError("expected a scale and shift for each normalization branch")
        for param in (layer.weight, layer.bias, *predicted, *known):
            self._packed(param, d)
        if scatter_mask is not None:
            self._packed(scatter_mask, b * r, torch.int32)
        vectors = (x, out, layer.weight, layer.bias, *predicted, *known)
        aligned384 = d == 384 and all(v.data_ptr() % 16 == 0 for v in vectors)
        aligned384 &= all(stride % 4 == 0 for v in (x, out) for stride in v.stride()[:2])
        self._add(
            "OP_ROW_LAYERNORM_AFFINE_F32",
            (
                x,
                out,
                layer.weight,
                layer.bias,
                mask if scatter_mask is None else scatter_mask,
                *predicted,
                *known,
            ),
            (
                b,
                r,
                d,
                *x.stride()[:2],
                *out.stride()[:2],
                _bits(layer.eps),
                int(aligned384),
                int(scatter_mask is not None),
            ),
        )

    def combine(self, base, value, out, mask=None, selected=1.0, other=0.0, *, value_clip=None):
        b, r, d = value.shape
        self._matrix(value, (b, r, d))
        self._matrix(out, (b, r, d))
        if base is not None:
            self._matrix(base, (b, r, d))
        if mask is not None:
            self._packed(mask, b * r, torch.bool)
        low, high = (0.0, 0.0) if value_clip is None else value_clip
        if not low <= high:
            raise ValueError("value_clip requires an ordered lower and upper bound")
        vectors, scalars = [], []
        for scale in (selected, other):
            if isinstance(scale, torch.Tensor):
                self._packed(scale, d)
                vectors.append(scale)
                scalars.append(0)
            else:
                vectors.append(None)
                scalars.append(_bits(scale))
        self._add(
            "OP_MASKED_AXPY_F32",
            (base, value, out, mask, *vectors),
            (
                b,
                r,
                d,
                *(base.stride()[:2] if base is not None else (0, 0)),
                *value.stride()[:2],
                *out.stride()[:2],
                *scalars,
                int(value_clip is not None),
                _bits(low),
                _bits(high),
            ),
        )

    def attention(self, q, k, v, out, mask, scale=None, tf32=False, *, swizzle_v=False):
        b, r, d = out.shape
        keys = mask.shape[-1]
        if d % 32 or mask.shape != (b, r, keys):
            raise ValueError("expected 32-channel heads and a matching indexed mask")
        self._matrix(out, (b, r, d))
        packed = q.ndim == 4
        if swizzle_v and (not packed or mask.panels is None):
            raise ValueError("swizzled V needs packed QKV and at most 32 key panels")
        if packed:
            for x, rows in ((q, r), (k, keys), (v, keys)):
                if (
                    (
                        x.dtype != q.dtype
                        or (
                            x.dtype != torch.float32
                            and not (isinstance(self, NarrowRows) and x.dtype == torch.float16)
                        )
                    )
                    or x.data_ptr() % 16
                    or any(s % 4 for s in x.stride()[:2])
                    or x.shape != (b, d // 32, (rows + 63) // 64, 2048)
                    or x.stride()[2:] != (2048, 1)
                ):
                    raise ValueError("invalid packed attention tile layout")
            if out.data_ptr() % 8 or any(s % 2 for s in out.stride()[:2]):
                raise ValueError("packed attention output requires aligned channel pairs")
            if not tf32:
                raise ValueError("packed attention uses TF32 operands")
            mode = (
                6
                if q.dtype == torch.float16
                else 5
                if swizzle_v
                else 4
                if mask.panels is not None
                else 3
            )
        else:
            for x, shape in ((q, out.shape), (k, (b, keys, d)), (v, (b, keys, d))):
                self._matrix(x, shape)
            aligned = all(
                x.data_ptr() % 16 == 0 and all(s % 4 == 0 for s in x.stride()[:2])
                for x in (q, k, v, out)
            )
            mode = int(tf32) * (2 if aligned else 1)
        self._add(
            "OP_MASKED_ATTENTION_D32_F32",
            (q, k, v, out, mask.words, mask.nonempty, mask.panels, mask.order),
            (
                b,
                r,
                d // 32,
                *q.stride()[:2],
                *k.stride()[:2],
                *v.stride()[:2],
                *out.stride()[:2],
                _bits(1 / math.sqrt(32) if scale is None else scale),
                mode,
                keys,
                mask.nonempty.shape[-1],
            ),
        )


def scaled_tile_width(batch, packed_qkv, gelu, compute_groups=1):
    """Output columns per resident decoder tile on the full Hopper grid."""
    if batch == 1 and compute_groups == 2:
        return 64 if packed_qkv or gelu else 16
    if packed_qkv:
        return 96
    if gelu:
        return 128
    return 32


def pack_scaled_weight(w, width):
    """K-major SW128 layout consumed directly by the Hopper bulk-copy path."""
    n, k = w.shape
    panels = (w * 16384).half().view(n // width, width, k // 64, 64).transpose(1, 2).contiguous()
    ix = torch.arange(width * 64, device=w.device)
    return panels.view(-1, width * 64).index_select(1, ix ^ ((ix >> 3) & 56))


class NarrowRows(RowTasks):
    """Internal FP16 panels with FP32 accumulation for the 384-wide UMA decoder."""

    compute_groups = 1

    def narrow_norm(self, folded):
        t = self.tasks[-1]
        t.tensors = (*t.tensors[:5], *folded)
        t.narrow_out = True

    def narrow_linear(self):
        t = self.tasks[-1]
        width = scaled_tile_width(t.args[0], t.args[9], t.args[8] == 2, self.compute_groups)
        t.narrow_weight = self.weights[t.tensors[1], width]


OUTPUT = {
    "OP_PATCHIFY_RGB_F32": 2,
    "OP_POINT_CONTEXT_F32": 2,
    "OP_ROW_MASK_WORDS": 2,
    "OP_ROW_MASK_PANELS": 2,
    "OP_PROMPT_LAYOUT": 2,
    "OP_PROMPT_ATTENTION_D64": 3,
    "OP_OBSERVATION_IMAGE": 2,
    "OP_OBSERVATION_CAMERA": 2,
    "OP_OBSERVATION_MOTION": 2,
    "OP_OBSERVATION_STATE": 2,
    "OP_OBSERVATION_VALID": 2,
    "OP_FLOW_NOISE": 2,
    "OP_PREPARE_PHILOX": 2,
    "OP_FLOW_INPUTS": 2,
    "OP_DEPTH_RUNS": 2,
    "OP_DEPTH_MERGE": 2,
    "OP_DEPTH_POINTS": 2,
    "OP_POINT_FARTHEST": 2,
    "OP_POINT_PROJECT": 2,
    "OP_POINT_NEIGHBORS": 2,
    "OP_POINT_GROUP_F32": 2,
    "OP_POINT_MAX_F32": 2,
    "OP_WRIST_CONTEXT_F32": 2,
    "OP_SAMPLE_PATCHES_F32": 2,
    "OP_DENSE_ATTENTION_D64_F32": 3,
    "OP_UMA_OUTPUT_F32": 2,
    "OP_TILED_LINEAR_TF32": 3,
    "OP_ROW_LAYERNORM_AFFINE_F32": 1,
    "OP_MASKED_AXPY_F32": 2,
    "OP_MASKED_ATTENTION_D32_F32": 3,
}
RECORD = np.dtype([("before", "<u8"), ("after", "<u8"), ("p", "<u8", 10), ("a", "<i4", 16)])


def _dependencies(tasks, tensors):
    """Find RAW, WAR and WAW edges, conservatively grouping views by backing storage."""
    storage = {id(x): x.untyped_storage().data_ptr() for x in tensors}
    written = {storage[id(t.tensors[OUTPUT[t.op]])] for t in tasks}
    readers = {s: set() for s in written}
    writer, ancestors, edges = {}, [], []
    for i, t in enumerate(tasks):
        output = OUTPUT[t.op]
        dst = storage[id(t.tensors[output])]
        inputs = {storage[id(x)] for j, x in enumerate(t.tensors) if x is not None and j != output}
        prior = readers[dst].copy()
        prior.update(writer[s] for s in inputs | {dst} if s in writer)
        # A release on a downstream task also publishes its acquired ancestors.
        covered, direct = 0, []
        for pred in sorted(prior, reverse=True):
            if not (covered >> pred) & 1:
                direct.append(pred)
                covered |= ancestors[pred] | (1 << pred)
        edges.append(direct)
        ancestors.append(covered)
        for s in (inputs & written) - {dst}:
            readers[s].add(i)
        readers[dst].clear()
        writer[dst] = i
    return edges


def _tile_count(task, tma_width):
    """Number of logical compute-warpgroup tiles, before assignment to CTAs."""
    b, r, d = task.args[:3]

    def blocks(size, tile):
        return (size + tile - 1) // tile

    if task.op == "OP_TILED_LINEAR_TF32":
        n = task.args[3]
        if task.args[9] == 6:
            return blocks(b * r * n, 512)
        if task.fp32_dot and r >= 32 and d % 32 == 0 and n % 32 == 0:
            return b * blocks(r, 32) * blocks(n, 32)
        if n <= 16 or task.fp32_dot:
            return blocks(b * r * n, 4)
        if tma_width:
            return b * blocks(r, 64) * blocks(n, tma_width)
        if r < 32:
            return blocks(b * blocks(r, 16) * blocks(n, 8), 4)
        return b * blocks(r, 32) * blocks(n, 64)
    if task.op == "OP_PROMPT_ATTENTION_D64":
        if not task.args[12] and 32 <= task.args[11] <= 256:
            return b * blocks(r, 16) * d
        return blocks(b * r * d, 4)
    if task.op == "OP_ROW_MASK_WORDS":
        return b * blocks(r, 16) * blocks(d, 64)
    if task.op == "OP_ROW_MASK_PANELS":
        return blocks(b * blocks(r, 64), 4)
    if task.op in ("OP_OBSERVATION_MOTION", "OP_OBSERVATION_STATE"):
        return blocks(b * r, 128)
    if task.op == "OP_FLOW_INPUTS":
        return blocks(b * r * d * task.args[3], 128)
    if task.op == "OP_DEPTH_RUNS":
        return b * blocks(r, 512)
    if task.op == "OP_DEPTH_POINTS":
        return blocks(b * r, 128)
    if task.op == "OP_POINT_FARTHEST":
        return b
    if task.op == "OP_POINT_PROJECT":
        return b * blocks(r, 16)
    if task.op == "OP_POINT_NEIGHBORS":
        return blocks(b * r, 4)
    if task.op == "OP_UMA_OUTPUT_F32":
        return blocks(b * r, 128)
    if task.op == "OP_DENSE_ATTENTION_D64_F32":
        return b * blocks(r, 32 if len(task.args) > 14 and task.args[14] == 32 else 16) * d
    if task.op == "OP_MASKED_ATTENTION_D32_F32":
        mode = task.args[12]
        if mode:
            return b * blocks(r, 16 if mode == 1 else 64) * d
        return blocks(b * r * d, 4)
    if task.op == "OP_ROW_LAYERNORM_AFFINE_F32":
        if len(task.args) > 11 and task.args[11]:
            return b * r
        return blocks(b * r, 4)
    return blocks(b * r * d, 128)


def _linear_maps(tasks, device, records, pointer=torch.Tensor.data_ptr, upload=None):
    descs, by_layout, operands = [], {}, []

    def descriptor(x, dims, strides, box, tf32=True):
        key = (x.data_ptr(), tuple(dims), tuple(strides), tuple(box), tf32)
        if key not in by_layout:
            by_layout[key] = len(descs)
            descs.append(
                runtime.build_tma_desc(
                    x, dims, strides, box, [1] * len(dims), 128, 0, pointer(x), tf32
                )
            )
        return by_layout[key]

    for i, t in enumerate(tasks):
        if t.op != "OP_TILED_LINEAR_TF32" or not t.args[0]:
            continue
        if t.args[9] == 6:
            continue
        if t.fp32_dot:
            records["a"][i, 14] = 1024
            continue
        x, w = t.tensors[:2]
        b, rows, k = x.shape
        if (
            rows < (16 if upload is not None else 32)
            or w.shape[0] < 64
            or k % 4
            or x.data_ptr() % 16
            or w.data_ptr() % 16
        ):
            continue
        rs, bs = x.stride(1), x.stride(0)
        if b == 1:
            bs = rows * rs
        if rs < k or rs % 4 or bs < (rows - 1) * rs + k or bs % 4:
            continue
        bias, out = t.tensors[2:4]
        out_rs = out.stride(1)
        out_bs = rows * out_rs if b == 1 else out.stride(0)
        store_aligned = (
            out.ndim == 3
            and out.data_ptr() % 16 == 0
            and out_rs >= w.shape[0]
            and out_rs % 4 == 0
            and out_bs >= (rows - 1) * out_rs + w.shape[0]
            and out_bs % 4 == 0
        )
        bias_aligned = bias is not None and bias.data_ptr() % 8 == 0
        tiles = b * ((rows + 63) // 64) * ((w.shape[0] + 63) // 64)
        width = 32 if tiles < 80 and k >= 384 else 64
        if upload is not None and k == 384:
            if (
                w.shape[0] == 1152
                and t.args[9]
                and bias_aligned
                and len(t.tensors) == 4
                and t.args[8] == 0
            ):
                width = 96
            elif (
                w.shape[0] == 1536
                and t.args[8] == 2
                and bias_aligned
                and len(t.tensors) == 4
                and store_aligned
            ):
                # Twice as many FC1 tiles use more of the Hopper grid at batch one.
                hopper_mma = runtime.config.row_mma and not runtime.config.row_sm120
                width = 64 if b == 1 and hopper_mma else 128
        narrow = t.narrow_weight is not None
        if narrow:
            width = t.narrow_weight.size(-1) // 64
        if t.args[9] in (4, 5, 8, 10):
            width = 64
        records["a"][i, 12] = width
        # A contiguous channel pair permits vector loads and stores in the epilogue.
        pair = not t.args[9] and w.shape[0] % 2 == 0
        for tensor in (out, bias, *t.tensors[6::2]):
            if tensor is not None:
                pair &= tensor.data_ptr() % 8 == 0
                if tensor.ndim == 3:
                    pair &= all(stride % 2 == 0 for stride in tensor.stride()[:2])
        records["a"][i, 13] = int(pair)
        group = (
            {16: 6 if k == 384 else 4, 32: 3, 64: 3, 96: 2, 128: 2}[width]
            if narrow
            else (1 if width in (96, 128) else 4 if width == 32 else 3)
        )
        if runtime.config.row_sm120:
            if width == 64 or (width == 32 and not narrow):
                group = 2
            elif width == 128 and narrow:
                group = 1
        pooled = t.args[9] == 4
        if pooled:
            group = 2
        if narrow:
            if k % (64 * group):
                raise ValueError("scaled projection must cover every K panel")
            records["p"][i, 1] = pointer(t.narrow_weight)
            # The scaled A/W panels are loaded with flat bulk copies.
            a = weight = None
            records["a"][i, 14] = (4096 if t.args[9] in (5, 8, 10) else 512) | group
        elif (upload is not None or pooled) and k % (32 * group) == 0:
            a = descriptor(x, [32, rows, k // 32, b], [4 * rs, 128, 4 * bs], [32, 64, group, 1])
            weight = descriptor(w, [32, w.shape[0], k // 32], [4 * k, 128], [32, width, group])
            records["a"][i, 14] = group
        else:
            a = descriptor(x, [k, rows, b], [4 * rs, 4 * bs], [32, 64, 1])
            weight = descriptor(w, [k, w.shape[0]], [4 * k], [32, width])
        gated = (
            upload is not None
            and pair
            and store_aligned
            and len(t.tensors) == 9
            and bias is not None
            and w.shape[0] == 384
            and k in (384, 1536)
            and t.args[8] == 0
        )
        if (width == 128 and not narrow) or (gated and width != 16):
            if gated:
                records["a"][i, 14] |= 256
            store = descriptor(
                out,
                [32, rows, w.shape[0] // 32, b],
                [4 * out_rs, 128, 4 * out_bs],
                [32, 64, width // 32, 1],
                False,
            )
            if narrow:
                # The gated epilogue references its sole tensor map through p[5].
                a = weight = store
            records["a"][i, 13] = (store - weight) * 2 + int(pair)
        if a is not None:
            operands.append((i, a, weight))
    for i, task in enumerate(tasks):
        # Even a zero-extent writer must relay its transitive dependencies.
        active = max(1, min(16383, _tile_count(task, int(records["a"][i, 12]))))
        records["a"][i, 15] |= active << 16
    if not descs:
        slots = (
            8
            if any(t.op == "OP_MASKED_ATTENTION_D32_F32" and t.args[12] >= 2 for t in tasks)
            else 2
        )
        return torch.empty((1, 128), dtype=torch.uint8, device=device), slots
    packed = torch.stack(descs)
    table = packed.to(device) if upload is None else upload(packed)
    for i, a, weight in operands:
        records["p"][i, 4:6] = [pointer(table) + 128 * j for j in (a, weight)]
    return table, 9


def _pack_records(tasks, tensors, pending, pointer, upload):
    records = np.zeros(len(tasks), dtype=RECORD)
    after = pointer(pending) + np.arange(len(tasks), dtype=np.uint64) * (4 * pending.stride(0))
    records["after"] = after
    edges = _dependencies(tasks, tensors)
    # A single edge points straight to the producer's count. Joins use a
    # compact list of signed counter offsets, relative to this task.
    joins = [
        (pred - i) * pending.stride(0)
        for i, deps in enumerate(edges)
        if len(deps) > 1
        for pred in deps
    ]
    joins = upload(torch.tensor(joins, dtype=torch.int32))
    cursor = 0
    for i, deps in enumerate(edges):
        if len(deps) == 1:
            records["before"][i] = after[deps[0]]
        elif deps:
            records["before"][i] = pointer(joins) + 4 * cursor
            cursor += len(deps)
        records["a"][i, 15] = len(deps)
    for i, t in enumerate(tasks):
        records["p"][i, : len(t.tensors)] = [pointer(x) if x is not None else 0 for x in t.tensors]
        records["a"][i, : len(t.args)] = t.args
        if t.narrow_out:
            if t.op == "OP_ROW_LAYERNORM_AFFINE_F32":
                records["a"][i, 10] = 1
            elif t.op == "OP_MASKED_ATTENTION_D32_F32":
                records["a"][i, 12] |= 8
    return records, joins


class RowProgram:
    """One prefix, then a repeated instruction body with step-indexed operands."""

    def __init__(self, tasks, prefix=0, steps=1):
        self.tensors = {id(x): x for t in tasks for x in t.tensors if x is not None}
        devices = {x.device for x in self.tensors.values()}
        if len(devices) != 1 or next(iter(devices)).type != "cuda":
            raise ValueError("all tasks must use tensors on the same CUDA device")
        self.device = devices.pop()
        if not 0 <= prefix < len(tasks) or not 1 <= steps <= 65535 or len(tasks) > 65535:
            raise ValueError("invalid prefix or task count for the VM repeat instructions")
        body, rem = divmod(len(tasks) - prefix, steps)
        ops = [t.op for t in tasks]
        if rem or ops[prefix : prefix + body] * steps != ops[prefix:]:
            raise ValueError("flow steps must have the same compute opcode sequence")
        missing = set(ops).difference(runtime.supported_compute_ops)
        if missing:
            raise ValueError(f"rebuild dae.runtime with compute operators {sorted(missing)}")
        with torch.cuda.device(self.device):
            sms = torch.cuda.get_device_properties(self.device).multi_processor_count
            self.pending = torch.empty(len(tasks), dtype=torch.int32, device=self.device)
            records, self.joins = _pack_records(
                tasks,
                self.tensors.values(),
                self.pending,
                torch.Tensor.data_ptr,
                lambda cpu: cpu.to(self.device),
            )
            self.tma, slots = _linear_maps(tasks, self.device, records)
            # A standalone row keeps scratch after its descriptor in the same
            # allocation. The 32-query camera tile holds both K/V components.
            if any(
                t.op == "OP_DENSE_ATTENTION_D64_F32" and len(t.args) > 14 and t.args[14] == 32
                for t in tasks
            ):
                slots = max(slots, runtime.config.row_scratch_slots)
            self.records = torch.from_numpy(records.view(np.uint8)).to(self.device)
            # All CTAs execute the same instruction stream, taking grid-strided tiles.
            # Serialize it once, then broadcast its bytes to the resident blocks.
            launcher = Launcher(1, device=self.device)
            if prefix + body + 2 > launcher.max_insts:
                raise ValueError("row program exceeds compute instruction capacity")
            for op in ops[: prefix + body]:
                launcher.i(ComputeInstruction(getattr(runtime.opcode, op), []))
            if steps > 1:
                launcher.i(LoopC(steps, prefix))
            size = records.dtype.itemsize
            if runtime.config.row_sm120:
                # The row instruction owns all eleven slots, from descriptor to tile.
                slots = runtime.config.physical_slots
            launcher.s(
                RepeatM.on(len(tasks), (TmaLoad1D(self.records, bytes=size, numSlots=slots), size))
            )
            launcher.build_instructions()
            self.compute = (
                launcher.cinsts.to(self.device).expand(sms, -1, -1).contiguous().view(-1, 8)
            )
            self.memory = (
                launcher.minsts.to(self.device).expand(sms, -1, -1).contiguous().view(-1, 16)
            )
            self.bars = launcher.bars
            self.profile = torch.empty(
                (sms * runtime.config.num_profile_events, 8), dtype=torch.uint8, device=self.device
            )
            self.sms, self.shared = sms, launcher.smem_size
            self.stream = torch.cuda.current_stream(self.device)
            for x in self.tensors.values():
                x.record_stream(self.stream)

    def launch(self):
        with torch.cuda.device(self.device):
            if self.stream != torch.cuda.current_stream(self.device):
                raise ValueError("launch the row program on the stream on which it was prepared")
            self.pending.fill_(self.sms)
            runtime.launch_dae_cooperative(
                self.sms,
                self.shared,
                self.compute,
                self.memory,
                self.tma,
                self.bars,
                self.profile,
                self.stream.cuda_stream,
            )
