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


class RowTasks:
    packed_qkv = True

    def __init__(self):
        self.tasks = []

    def _add(self, op, tensors, args):
        self.tasks.append(_Task(op, tensors, args))

    @staticmethod
    def _matrix(x, shape):
        if x.dtype != torch.float32 or x.shape != shape or x.stride(-1) != 1:
            raise ValueError(f"expected FP32 rows {tuple(shape)} with contiguous channels")

    @staticmethod
    def _packed(x, size, dtype=torch.float32):
        if x.dtype != dtype or x.numel() != size or not x.is_contiguous():
            raise ValueError(f"expected {size} contiguous {dtype} values")

    def linear(self, x, weight, bias, out, activation=None, residual=None):
        b, r, k = x.shape
        n = weight.shape[0]
        self._matrix(x, (b, r, k))
        packed = out.ndim == 4
        if packed:
            if (
                out.dtype != torch.float32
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
        act = {None: 0, "relu": 1, "gelu": 2}[activation]
        extra, base_strides = (), ()
        if residual is not None:
            base, mask, selected, other = residual
            self._matrix(base, (b, r, n))
            self._packed(mask, b * r, torch.bool)
            self._packed(selected, n)
            self._packed(other, n)
            extra = (None, None, base, mask, torch.stack((other, selected)))
            base_strides = base.stride()[:2]
        self._add(
            "OP_TILED_LINEAR_TF32",
            (x, weight, bias, out, *extra),
            (b, r, k, n, *x.stride()[:2], *out.stride()[:2], act, int(packed), *base_strides),
        )

    def norm(self, x, out, layer, mask, predicted, known):
        b, r, d = x.shape
        self._matrix(x, (b, r, d))
        self._matrix(out, (b, r, d))
        self._packed(mask, b * r, torch.bool)
        if len(predicted) != 2 or len(known) != 2:
            raise ValueError("expected a scale and shift for each normalization branch")
        for param in (layer.weight, layer.bias, *predicted, *known):
            self._packed(param, d)
        vectors = (x, out, layer.weight, layer.bias, *predicted, *known)
        aligned384 = d == 384 and all(v.data_ptr() % 16 == 0 for v in vectors)
        aligned384 &= all(stride % 4 == 0 for v in (x, out) for stride in v.stride()[:2])
        self._add(
            "OP_ROW_LAYERNORM_AFFINE_F32",
            (x, out, layer.weight, layer.bias, mask, *predicted, *known),
            (b, r, d, *x.stride()[:2], *out.stride()[:2], _bits(layer.eps), int(aligned384)),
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

    def attention(self, q, k, v, out, mask, scale=None, tf32=False):
        b, r, d = out.shape
        keys = mask.shape[-1]
        if d % 32 or mask.shape != (b, r, keys):
            raise ValueError("expected 32-channel heads and a matching indexed mask")
        self._matrix(out, (b, r, d))
        packed = q.ndim == 4
        if packed:
            for x, rows in ((q, r), (k, keys), (v, keys)):
                if (
                    x.dtype != torch.float32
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
            mode = 3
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
            (q, k, v, out, mask.words, mask.nonempty),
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


OUTPUT = {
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
    """Number of CTAs with output tiles, before clamping to the actual grid."""
    b, r, d = task.args[:3]

    def blocks(size, tile):
        return (size + tile - 1) // tile

    if task.op == "OP_TILED_LINEAR_TF32":
        n = task.args[3]
        if n <= 16:
            return blocks(b * r * n, 4)
        if r < 32:
            return blocks(b * blocks(r, 16) * blocks(n, 8), 4)
        if tma_width:
            return b * blocks(r, 64) * blocks(n, tma_width)
        return b * blocks(r, 32) * blocks(n, 64)
    if task.op == "OP_MASKED_ATTENTION_D32_F32":
        mode = task.args[12]
        if mode:
            return b * blocks(r, 16 if mode == 1 else 64) * d
        return blocks(b * r * d, 4)
    if task.op == "OP_ROW_LAYERNORM_AFFINE_F32":
        return blocks(b * r, 4)
    return blocks(b * r * d, 128)


def _linear_maps(tasks, device, records, pointer=torch.Tensor.data_ptr, upload=None):
    descs, by_layout, operands = [], {}, []

    def descriptor(x, dims, strides, box):
        key = (x.data_ptr(), tuple(dims), tuple(strides), tuple(box))
        if key not in by_layout:
            by_layout[key] = len(descs)
            descs.append(
                runtime.build_tma_desc(
                    x, dims, strides, box, [1] * len(dims), 128, 0, pointer(x), True
                )
            )
        return by_layout[key]

    for i, t in enumerate(tasks):
        if t.op != "OP_TILED_LINEAR_TF32":
            continue
        x, w = t.tensors[:2]
        b, rows, k = x.shape
        if rows < 32 or w.shape[0] < 64 or k % 4 or x.data_ptr() % 16 or w.data_ptr() % 16:
            continue
        rs, bs = x.stride(1), x.stride(0)
        if b == 1:
            bs = rows * rs
        if rs < k or rs % 4 or bs < (rows - 1) * rs + k or bs % 4:
            continue
        a = descriptor(x, [k, rows, b], [4 * rs, 4 * bs], [32, 64, 1])
        tiles = b * ((rows + 63) // 64) * ((w.shape[0] + 63) // 64)
        width = 32 if tiles < 80 and k >= 384 else 64
        records["a"][i, 12] = width
        # A contiguous channel pair permits vector loads and stores in the epilogue.
        bias, out = t.tensors[2:4]
        pair = not t.args[9] and w.shape[0] % 2 == 0
        for tensor in (out, bias, *t.tensors[6::2]):
            if tensor is not None:
                pair &= tensor.data_ptr() % 8 == 0
                if tensor.ndim == 3:
                    pair &= all(stride % 2 == 0 for stride in tensor.stride()[:2])
        records["a"][i, 13] = int(pair)
        weight = descriptor(w, [k, w.shape[0]], [4 * k], [32, width])
        operands.append((i, a, weight))
    for i, task in enumerate(tasks):
        # Even a zero-extent writer must relay its transitive dependencies.
        active = max(1, min(32767, _tile_count(task, int(records["a"][i, 12]))))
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
    after = pointer(pending) + np.arange(len(tasks), dtype=np.uint64) * 4
    records["after"] = after
    edges = _dependencies(tasks, tensors)
    # A single edge points straight to the producer's count. Joins use a
    # compact list of signed counter offsets, relative to this task.
    joins = [pred - i for i, deps in enumerate(edges) if len(deps) > 1 for pred in deps]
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
            sms = min(132, torch.cuda.get_device_properties(self.device).multi_processor_count)
            self.pending = torch.empty(len(tasks), dtype=torch.int32, device=self.device)
            records, self.joins = _pack_records(
                tasks,
                self.tensors.values(),
                self.pending,
                torch.Tensor.data_ptr,
                lambda cpu: cpu.to(self.device),
            )
            self.tma, slots = _linear_maps(tasks, self.device, records)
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
