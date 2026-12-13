"""Compose a rolling register stream and a per-token precision decision for greedy decode."""

import ctypes as C
import hashlib
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import torch

from . import flow, greedy, pipeline
from .cuda import Args, InfeasiblePlacement, substitute
from .runtime import key_stage, schedule_edges

HERE = Path(__file__).parent


def version():
    h = hashlib.sha256(pipeline.version().encode())
    for filename in (__file__, "rolling.cuh", "butterfly.cuh", "screen.cuh"):
        h.update((HERE / filename).read_bytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Placement(pipeline.Placement):
    # Preserve the selected schedule when lanes == 0. All alternatives
    # implement the original increasing-distance reduction tree.
    lanes: int = 0
    batch: int = 4
    grid: int = 256
    threads: int = 256
    ceiling: int = 128
    expanded: bool = True
    overlap: bool = True
    interleave: bool = False
    # 0 uses the parent, -1 always uses the transformed interval, and
    # a positive limit selects on the norm of this decode activation.
    limit: int = 0
    precision: int = 2

    def __post_init__(self):
        super().__post_init__()
        for attr, domain in (
            ("lanes", (0, 4, 8, 16, 32)),
            ("batch", range(1, 7)),
            ("grid", (128, 132, 256, 264, 384, 396, 512, 528)),
            ("threads", (128, 256, 512)),
            ("ceiling", (0, 64, 80, 96, 112, 128, 144, 160)),
            ("precision", (1, 2)),
            ("limit", range(-1, 1025)),
        ):
            if (
                type(getattr(self, attr)) is not int
                or getattr(self, attr) not in domain
            ):
                raise ValueError(f"Invalid {attr}")
        if any(
            type(flag) is not bool
            for flag in (self.overlap, self.expanded, self.interleave)
        ):
            raise ValueError("Invalid register assignment")
        if self.limit and (self.bits != 4 or self.digits != 2):
            raise ValueError(
                "The fallback needs a four-bit row and two activation digits"
            )


@lru_cache(None)
def rolling():
    body = (HERE / "index.cuh").read_text().split("template <bool Redux =")[0]
    body = substitute(
        body,
        "template <int Width,",
        "template <bool Interleave, bool Advance, bool Expand, int Width,",
    )
    start = body.index("    for (int base = idx / Width")
    end = body.index("        float score[Rows]", start)
    tail = body[end:].replace("base + t", "base + t * WidthStep")
    body = body[:start] + (HERE / "rolling.cuh").read_text() + tail
    body = substitute(
        body,
        "    // Privatize",
        """    float ready[4][4][W];
    if constexpr (Expand) {
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < W; ++e)
                    ready[h][j][e] = float(reinterpret_cast<B *>(&held[h][j])[e]);
    }
    // Privatize""",
    )
    body = substitute(
        body, "query[e] = float(", "query[e] = Expand ? ready[h][j][e] : float("
    )
    return (
        "\n#ifndef WF_ROLLING\n#define WF_ROLLING\nnamespace rolling {\n"
        "#define cta int(blockIdx.x)\n#define nt int(blockDim.x)\n#define idx (cta*nt+tid)\n"
        + body
        + "\n#undef cta\n#undef nt\n#undef idx\n}\n#endif\n"
    )


def key_code(p):
    budget = f"__maxnreg__({p.ceiling}) " if p.ceiling else ""
    spec = f"{int(p.interleave)},{int(p.overlap)},{int(p.expanded)},{p.lanes},true,{p.batch},true,5"
    return (
        rolling()
        + f"__global__ void {budget}ENTRY(Args a){{rolling::issue_scores<{spec}>(a);}}"
    )


def axes(shared):
    """Derive a dyadic diagonal solely from immutable checkpoint statistics."""
    if shared.shape != (2048, 512):
        raise ValueError("Unexpected output axis")
    x = shared.float().std(1)
    seed = torch.Generator(device=x.device).manual_seed(182)
    signs = (torch.rand(2048, generator=seed, device=x.device) > 0.5).float() * 2 - 1
    powers = torch.log2((x / x.median().clamp_min(1.0e-15)).clamp(0.0625, 16)) * 0.5
    return powers.round().exp2() * signs


def rotate(t):
    """Two independent normalized order-1024 Walsh-Hadamard transforms."""
    for i in range(10):
        a, b = t.view(len(t), -1, 2, 1 << i).unbind(2)
        t = torch.stack([a + b, a - b], dim=2).view(t.shape)
    return t * (1 / 32)


def repack(raw):
    """Six direct codes plus two straddling codes per three bytes."""
    n = len(raw)
    low = raw[:, :512].view(n, 32, 4, 4).transpose(1, 2)
    high = raw[:, 512:].view(n, 32, 2, 4).transpose(1, 2)
    c = [
        ((low[:, i // 4] >> (i % 4 * 2)) & 3)
        | (((high[:, i // 8] >> (i % 8)) & 1) << 2)
        for i in range(16)
    ]
    lo, hi = [], []
    for i in (0, 8):
        lo.extend(
            [
                c[i] | c[i + 1] << 3 | c[i + 6] << 6,
                c[i + 2] | c[i + 3] << 3 | ((c[i + 6] & 4) << 4) | (c[i + 7] << 7),
            ]
        )
        hi.append(c[i + 4] | c[i + 5] << 3 | ((c[i + 7] & 6) << 5))
    return torch.cat([torch.stack(ls, dim=2).reshape(n, -1) for ls in (lo, hi)], dim=1)


def encode(h, d):
    # The top-one compiler has already checked the actual BF16 operand.
    codes = torch.empty((len(h), 768), device=h.device, dtype=torch.uint8)
    meta = torch.empty((len(h), 4), device=h.device, dtype=torch.float32)
    for i in range(0, len(h), 2048):
        part = h[i : i + 2048]
        c, m = greedy._encode(rotate(part.float() * d), 3)
        codes[i : i + len(part)].copy_(repack(c))
        meta[i : i + len(part)].copy_(m)
    return codes, meta


@lru_cache(None)
def screen():
    text = greedy.header()
    prep = text.index("template <int Mode, bool Signal>")
    body = text[prep : text.index("D unsigned order(")]
    a = body.index("    float v[8];")
    b = body.index("    float peak =")
    body = body[:a] + (HERE / "butterfly.cuh").read_text() + body[b:]
    a = body.index("                auto l = reinterpret_cast<unsigned *>(tile)")
    b = body.index("            }\n            low = __dp4a", a)
    body = (
        body[:a]
        + """                U u = reinterpret_cast<unsigned*>(tile)[4*r+2*(i/8)];
                U v = reinterpret_cast<unsigned*>(tile)[4*r+2*(i/8)+1];
                U w = reinterpret_cast<unsigned*>(upper)[2*r+i/8];
                int j = i % 8;
                if (j < 6) {
                    U packed = j < 2 ? u : (j < 4 ? v : w);
                    c = (packed >> ((j%2)*3)) & 0x07070707u;
                } else if (j == 6)
                    c = ((u >> 6) & 0x03030303u) | ((v >> 4) & 0x04040404u);
                else
                    c = ((v >> 7) & 0x01010101u) | ((w >> 5) & 0x06060606u);
"""
        + body[b:]
    )
    return (
        text + "\n#ifndef WF_SCREEN\n#define WF_SCREEN\nnamespace adaptive {\n"
        "using greedy::State;\nusing greedy::fold;\n"
        + body
        + (HERE / "screen.cuh").read_text()
        + "\n}\n#endif\n"
    )


def codes(p):
    if p.lanes:
        yield "keys", key_code(p)
    if p.limit:
        a = f"select<{p.precision},{p.limit},{int(p.pdl)}>"
        b = f"project<{p.precision},{int(p.limit > 0)},{p.read},{p.rows},{int(p.pdl)}>"
        for op, expr in [("prepare", a), ("rows", b)]:
            yield (
                op,
                screen() + f"__global__ void ENTRY(Args a){{adaptive::{expr}(a);}}",
            )


def bind(call, src, inputs, threads, blocks, n):
    a = Args(
        (C.c_void_p * 12)(*(v.data_ptr() for v in inputs)), n, 0, call.s, call.flags
    )
    params = (C.c_void_p * 1)(C.addressof(a))
    mod, fn = flow._MODULES[src]
    info = (C.c_int * 4)()
    if mod.issue(fn, 1, threads, 0, 0, None, None, info):
        raise RuntimeError("Resource lookup failed")
    if not info[3]:
        raise InfeasiblePlacement(call.name)

    def invoke(stream, keep=(a, inputs)):
        if mod.issue(fn, blocks, threads, 0, call.flags & 1, params, stream, None):
            raise RuntimeError(f"Cannot issue {call.name}")

    return replace(
        call,
        name="adaptive_" + hashlib.sha256(src.encode()).hexdigest()[:12],
        threads=threads,
        grid=blocks,
        invoke=invoke,
        sparse=call.sparse or key_stage(call),
    )


class Compiler(pipeline.Compiler):
    def __init__(self, model):
        super().__init__(model)
        self.rotated = None
        self.scratch = (self.scratch[0].new_empty(3073), *self.scratch[1:])

    def prepare(self, placements):
        super().prepare(placements)
        if self.rotated is None and any(p.limit for p in placements):
            d = axes(self.model.weights["39.shared"])
            self.scratch[0][1024:3072].view(torch.float32).copy_(d.reciprocal())
            self.rotated = encode(self.operands[0], d)
        flow.build({src for p in placements for _, src in codes(p)})

    def calls(self, options, p):
        calls = super().calls(options, p)
        compiled = dict(codes(p))
        if p.limit and self.rotated is None:
            raise ValueError("Missing transformed weights")
        found = set()
        for i, c in enumerate(calls):
            if p.lanes and key_stage(c):
                if (
                    c.name
                    not in ("index8x2localstream_hold", "index16x4localstream_hold")
                    or c.flags & 3
                ):
                    raise InfeasiblePlacement(f"Changed score ABI {c.name}")
                calls[i] = bind(c, compiled["keys"], c.operands, p.threads, p.grid, c.n)
                found.add("keys")
            if p.limit and c.first in (self.mv.first, self.mv.first + 1):
                op = "prepare" if c.first == self.mv.first else "rows"
                inputs = (
                    *self.operands[:3],
                    *self.encoded[4],
                    *self.scratch,
                    *self.rotated,
                )
                calls[i] = bind(c, compiled[op], inputs, c.threads, c.grid, self.n)
                found.add(op)
        if compiled.keys() != found:
            raise InfeasiblePlacement(f"Missing streams {compiled.keys() - found}")
        schedule_edges(self.model.actions, calls)
        return calls
