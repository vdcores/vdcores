"""Lower a private BF16 projection followed by stable argmax to bounded search.

This is a token-only output contract. The ordinary Decoder still produces the
full, rounded logit vector. Neither type of graph predicts future positions.
"""

import ctypes as C
import hashlib
from copy import copy
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import torch

from . import flow
from .cuda import Args, InfeasiblePlacement, flow_version
from .runtime import Call, compile_graph, index_stage, schedule_edges


@dataclass(frozen=True)
class Placement:
    bits: int = 4
    digits: int = 2
    read: int = 1
    rows: int = 1
    warps: int = 4
    seeds: int = 256
    seed_warps: int = 4
    tail: str = "warp"
    tail_warps: int = 4
    span: int = 32
    queues: int = 1
    blocks: int = 264
    prefix: int = 0
    pdl: bool = False
    hint: str = "codes"
    advance: bool = True

    def __post_init__(self):
        for k, domain in DOMAINS.items():
            x = getattr(self, k)
            if type(x) is not type(domain[0]) or x not in domain:
                raise ValueError(f"Unsupported {k}={x}")
        if self.tail == "queue" and self.blocks * self.tail_warps % self.queues:
            raise ValueError("Queue groups require balanced worker counts")

    def record(self):
        values = asdict(self)
        if self.tail != "queue":
            for key in ("queues", "blocks", "prefix"):
                del values[key]
        if self.tail != "warp":
            del values["span"]
        return values


DOMAINS = dict(
    bits=(4, 3),
    digits=(2, 1),
    read=(1, 0),
    rows=(1, 2, 4),
    warps=(4, 2, 8, 16),
    seeds=(256, 64, 128, 132, 264, 384, 512, 768, 1056, 2048),
    seed_warps=(4, 2, 8, 16),
    tail=("warp", "local", "queue"),
    tail_warps=(4, 2, 8, 1, 16),
    span=(32, 4, 8, 16, 64, 128),
    queues=(1, 2, 4, 8),
    blocks=(264, 132, 528, 1056, 2112),
    prefix=(0, 1, 2, 4),
    pdl=(False, True),
    hint=("codes", "off", "raw"),
    advance=(True, False),
)


@dataclass(frozen=True)
class Launch:
    op: str
    blocks: int
    threads: int
    flags: int = 0

    @property
    def code(self):
        return header() + f"\n__global__ void ENTRY(Args a){{greedy::{self.op}(a);}}\n"


@lru_cache(None)
def header():
    return Path(__file__).with_suffix(".cuh").read_text()


def version():
    src = Path(__file__).read_bytes() + header().encode() + flow_version().encode()
    return hashlib.sha256(src).hexdigest()


def lower(n, p):
    """Compose a token reduction from an activation, row and exact-work stream."""
    if n <= 0 or n % (p.warps * p.rows):
        raise ValueError("Incomplete projection CTA")
    signal = int(p.pdl)
    yield Launch(f"prep<{p.digits},{signal}>", 1, 256, signal * 2)
    yield Launch(
        f"scores<{p.bits},{p.digits},{p.read},{p.rows},{signal}>",
        n // (p.rows * p.warps),
        32 * p.warps,
        signal,
    )
    yield Launch("seed", p.seeds, 32 * p.seed_warps)
    w = p.tail_warps
    if p.tail == "queue":
        yield Launch(f"enqueue<{p.queues}>", (n + 255) // 256, 256)
        yield Launch(f"dequeue<{p.queues},{p.prefix}>", p.blocks, 32 * w)
    elif p.tail == "local":
        yield Launch(f"local<{w}>", (n + 32 * w - 1) // (32 * w), 32 * w)
    else:
        yield Launch(f"finish<{p.span}>", (n + w * p.span - 1) // (w * p.span), 32 * w)
    yield Launch(f"commit<{int(p.advance)}>", 1, 32)


def build(n, plans):
    flow.build({s.code for plan in plans for s in lower(n, plan)})


def _encode(weight, bits):
    """Choose a scale offline. The guard uses the actual encoding, independent of the fit."""
    w = weight.float()
    half = 1 << (bits - 1)
    s = w.square().mean(1, keepdim=True).sqrt().clamp_min(1e-10) * (1 + bits * 0.43) / half
    for _ in range(3):
        codes = (w / s).floor().clamp(-half, half - 1) + 0.5
        s = ((w * codes).sum(1, keepdim=True) / codes.square().sum(1, keepdim=True)).clamp_min(1.0e-15)
    step = s.flatten() * 0.5
    # w' is an odd integer times step. Compute lengths in double precision,
    # including the residual of the exact FP32 scale used on the device.
    error = (w.double() - s.double() * codes.double()).norm(dim=1)
    norm = w.double().norm(dim=1)
    inflated = (norm + error) * 2**-10
    meta = torch.stack((step, error + inflated, norm + error + inflated, norm), dim=1).float()
    # For lane l the bytes of record i multiply x[(i/2)*256+l*8+(i%2)*4:][:4].
    c = (codes + half - 0.5).byte().view(len(w), 8, 32, 2, 4).transpose(2, 3).reshape(len(w), 16, 32, 4)

    def planes(width):
        n = 8 // width
        a = c.view(len(w), 16 // n, n, 32, 4)
        y = a[:, :, 0] & ((1 << width) - 1)
        for i in range(1, n):
            y |= (a[:, :, i] & ((1 << width) - 1)) << (i * width)
        return y

    if bits == 4:
        payload = planes(4).view(len(w), 2, 4, 32, 4).transpose(2, 3).flatten(1)
    else:
        low = planes(2).transpose(1, 2).flatten(1)
        c = c >> 2
        payload = torch.cat((low, planes(1).transpose(1, 2).flatten(1)), dim=1)
    return payload.contiguous(), meta


def encode(weight, bits):
    """Bound startup workspace independently of the full context capacity."""
    if (
        weight.ndim != 2
        or weight.shape[1] != 2048
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or bits not in (3, 4)
    ):
        raise ValueError("Expected contiguous BF16 rows of width 2048 and 3 or 4 bits")
    lo, hi = torch.aminmax(weight.detach())
    if not ((lo >= -1024) & (hi <= 1024)):
        raise ValueError("Unbounded or nonfinite projection weight")
    codes = torch.empty((len(weight), bits * 256), device=weight.device, dtype=torch.uint8)
    meta = torch.empty((len(weight), 4), device=weight.device, dtype=torch.float32)
    for i in range(0, len(weight), 2048):
        c, m = _encode(weight[i : i + 2048], bits)
        codes[i : i + len(c)].copy_(c)
        meta[i : i + len(c)].copy_(m)
    return codes, meta


def workspace(n, device):
    """One stream-private scratch allocation per buffer, reused on every replay."""

    def buf(count, t=torch.int32):
        return torch.empty(count, device=device, dtype=t)

    return (buf(1024), buf(32), buf(n, torch.float32), buf(n, torch.float32), buf(n + 255))


def bind(inputs, p):
    n = len(inputs[0])
    args = Args((C.c_void_p * 12)(*(t.data_ptr() for t in inputs)), n, 0, 0, 0)
    params = (C.c_void_p * 1)(C.addressof(args))

    def bind_one(s):
        mod, fn = flow._MODULES[s.code]
        info = (C.c_int * 4)()
        rc = mod.issue(fn, 1, s.threads, 0, 0, None, None, info)
        if rc:
            raise RuntimeError(f"Resource lookup returned {rc}")
        if not info[3]:
            raise InfeasiblePlacement(s.op)

        def run(stream, keep=(args, inputs)):
            rc = mod.issue(fn, s.blocks, s.threads, 0, s.flags & 1, params, stream, None)
            if rc:
                raise RuntimeError(f"Launch of {s.op} returned {rc}")

        return Call(s.op, run, s.blocks, s.threads, 0, 0, s.flags)

    return [bind_one(s) for s in lower(n, p)]


def projection(regions):
    """Find a projection whose only live result is a stable greedy ID."""
    mv, sample, step = regions[-3:]
    if (
        mv.kind != "mv"
        or len(mv.reads) != 2
        or len(mv.writes) != 1
        or sample.kind != "sample"
        or sample.reads != mv.writes
        or len(sample.writes) != 1
        or step.kind != "advance"
        or step.reads[2:] != sample.writes
        or step.writes != step.reads[:2]
    ):
        raise ValueError("No private projection feeding argmax and advance")
    return mv, sample, step


class Compiler:
    """Refine the output contract of a serial schedule. Keep its prefix intact."""

    def __init__(self, model):
        self.model = model
        mv, sample, step = projection(model.regions)
        self.mv, self.sample, self.step = mv, sample, step
        self.operands = tuple(model.buf[k] for k in (*mv.reads, *sample.writes, *step.writes))
        weight = self.operands[0]
        self.n = len(weight)
        self.scratch = workspace(self.n, weight.device)
        self.encoded = {}
        # Share immutable packet storage between the reference and the
        # rewritten launches. Only the physical hint operand can differ.
        if not hasattr(model, "packets"):
            model.packets = {}
        self.view = copy(model)
        self.view.weights = dict(model.weights)
        self.prefixes = {}

    def prepare(self, placements):
        for bits in sorted({p.bits for p in placements}):
            if bits not in self.encoded:
                self.encoded[bits] = encode(self.operands[0], bits)
        build(self.n, placements)

    def layout(self, options, p):
        # Remove the single projection after discovering its SSA operands.
        # Any existing upstream prefetch can target its replacement packet.
        layout = dict(options.get("flow", {}))
        pc = self.mv.first
        owner = layout.pop(str(pc), None)
        if owner and (not owner.get("packet") or owner.get("length", 1) != 1):
            raise ValueError("Projection has a different owner")
        for k, cfg in list(layout.items()):
            if cfg.get("hint", {}).get("pc") == pc and p.hint == "off":
                layout[k] = {x: v for x, v in cfg.items() if x != "hint"}
        return {k: v for k, v in options.items() if k != "flow"}, layout

    def precompile(self, policy, placements):
        """Batch the prefix emitters across regions before allocating CUDA graphs."""
        self.prepare(placements)
        programs = set()
        for (_, options), p in zip(policy, placements, strict=True):
            opts, layout = self.layout(options, p)
            self.view.weights[self.mv.reads[0]] = (
                self.encoded[p.bits][0] if p.hint == "codes" else self.operands[0]
            )
            flow.compose(self.view, opts, layout, programs)
        flow.build(programs)

    def calls(self, options, p):
        from inst_evolve import digest

        identity = (digest(options), p.hint, p.bits)
        if identity not in self.prefixes:
            w = self.operands[0]
            self.view.weights[self.mv.reads[0]] = self.encoded[p.bits][0] if p.hint == "codes" else w
            opts, layout = self.layout(options, p)
            calls = compile_graph(self.view, dict(opts, flow=layout))
            if [c.first for c in calls[-3:]] != [self.mv.first, self.sample.first, self.step.first]:
                raise ValueError("Cannot split a fused producer or a live crossing")
            self.prefixes[identity] = calls
        original = self.prefixes[identity]
        params = (*self.operands[:3], *self.encoded[p.bits], *self.scratch, *self.operands[3:])
        ops = bind(params, p)
        # The projected value now consists of an interval and a refinement.
        # Own each logical action once. Intermediate launches carry only
        # private values, never additional writes to the original graph.
        ops[0].first, ops[0].end = self.mv.first, self.mv.first + 1
        ops[1].first, ops[1].end = self.mv.first + 1, self.mv.end
        ops[2].first, ops[2].end = self.sample.first, self.sample.first + 1
        ops[-1].first = self.sample.first + 1
        ops[-1].end = self.step.end if p.advance else self.sample.end
        result = original[:-3] + ops + ([] if p.advance else original[-1:])
        schedule_edges(self.model.actions, result)
        return result

    def capture(self, options, p, dense=False):
        model = self.model
        calls = self.calls(options, p)
        if dense:
            calls = [c for c in calls if not index_stage(c)]
        stream = model.stream
        model.reset([42])
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for c in calls:
                c.invoke(stream.cuda_stream)
        stream.synchronize()
        model.reset([42])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for c in calls:
                c.invoke(stream.cuda_stream)
        return graph

    def install(self, policy, placements):
        """Install token-only graphs. Never expose stale full logits as output."""
        if not policy or policy[0][0] != 0 or any(a[0] >= b[0] for a, b in zip(policy, policy[1:], strict=False)):
            raise ValueError("Expected increasing context cuts starting at zero")
        self.precompile(policy, placements)
        schedules = []
        for i, ((cut, options), p) in enumerate(zip(policy, placements, strict=True)):
            upper = policy[i + 1][0] if i + 1 < len(policy) else self.model.capacity
            schedules.append(
                (cut, self.capture(options, p, dense=bool(options.get("index_lanes") and upper <= 2051)))
            )
        self.model.schedule = tuple(reversed(schedules))
        self.model.graph = schedules[0][1]
        self.model.greedy = self
        return self.model.schedule
