"""Rebind immutable reads and collapse the final publication cut when profitable."""

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

from . import adaptive, flow, greedy
from .cuda import InfeasiblePlacement, substitute
from .runtime import schedule_edges


def version():
    return hashlib.sha256(
        Path(__file__).read_bytes() + adaptive.version().encode()
    ).hexdigest()


@dataclass(frozen=True)
class Placement(adaptive.Placement):
    # A dynamic projection can issue a bounded hint only after its dispatch.
    deferred_mib: int = 0
    retire: bool = False

    def __post_init__(self):
        super().__post_init__()
        if type(self.retire) is not bool or type(self.deferred_mib) is not int:
            raise ValueError("Invalid publication or movement")
        if self.deferred_mib not in (0, 1, 2, 4) or (
            self.deferred_mib and (self.limit <= 0 or self.hint != "codes")
        ):
            raise ValueError("Deferred issue requires a dynamic score operand")


def deferred(p):
    """All lanes see the same decision. Both operands are immutable and equally aligned."""
    src = dict(adaptive.codes(p))["prepare"]
    # Use a unique wrapper around the shared screen definition. The original
    # prepare entry contains no independent reads before the norm test.
    signal = "cudaTriggerProgrammaticLaunchCompletion();" if p.pdl else ""
    return substitute(
        src,
        src[src.rindex("__global__ void ENTRY") :],
        f"""
__global__ void ENTRY(Args a) {{
    {signal}
    uint4 tile = load(a.get(1) + tid * 8);
    float r = 0;
#pragma unroll
    for(int i=0;i<8;i++) {{
        float v=float(reinterpret_cast<B*>(&tile)[i]);
        r=fmaf(v,v,r);
    }}
    __shared__ int choice;
    float norm=greedy::fold<0>(r);
    if(!tid) a.get<int>(5)[3072]=choice=norm<={p.limit * p.limit}.f;
    __syncthreads();
    auto packet=a.get<char>(choice ? 10 : 3);
    if(tid<{p.deferred_mib * 64})
        asm volatile("cp.async.bulk.prefetch.L2.global [%0],16384;" ::
                     "l"(packet + tid*16384) : "memory");
    if(choice) adaptive::prep<{p.precision},false>(a);
    else greedy::prep<2,false>(a);
}}
""",
    )


def retirement(n, p):
    tail, end = list(greedy.lower(n, p))[-2:]
    # Every CTA releases its atomic maximum before the last CTA reads it.
    # The counter lives outside State, in a stream-private 128-byte record.
    return (
        greedy.header()
        + f"""
__global__ void ENTRY(Args a){{
    static_assert(sizeof(greedy::State)<=124);
    greedy::{tail.op}(a);
    if(last_arrival(a.get<unsigned>(6)+31)) greedy::{end.op}(a);
}}
"""
    )


def redirect(p, rotated, original, operand):
    """A cross-cut hint can only name a buffer known before the dispatch."""
    if operand is not original:
        return operand
    if p.hint == "off" or (p.hint == "codes" and p.limit > 0):
        return None
    if p.limit < 0 and p.hint == "codes":
        if rotated is None:
            raise ValueError("Missing transformed operand")
        return rotated[0]
    return original


class Compiler(adaptive.Compiler):
    def __init__(self, model):
        super().__init__(model)
        self.scratch[1][31].zero_()

    def prepare(self, placements):
        super().prepare(placements)
        sources = set()
        for p in placements:
            if p.retire:
                sources.add(retirement(self.n, p))
            if p.deferred_mib:
                for w in (self.rotated[0], self.encoded[4][0]):
                    if w.data_ptr() % 16 or w.nbytes < p.deferred_mib * 2**20:
                        raise InfeasiblePlacement(
                            "Deferred read exceeds the projection"
                        )
                sources.add(deferred(p))
        flow.build(sources)

    def layout(self, options, p):
        # Strip inherited hints as well as newly scheduled movements. A
        # constant three-bit operand is rebound explicitly by programs().
        if p.hint == "codes":
            p = replace(p, hint="off", deferred_mib=0)
        return super().layout(options, p)

    def programs(self, options, p):
        programs = super().programs(options, p)
        original = self.view.weights[self.mv.reads[0]]
        for pc, (parts, src, threads, operand) in list(programs.items()):
            if operand is not original:
                continue
            target = redirect(p, self.rotated, original, operand)
            if target is None:
                # The ordinary prefix already has its inherited hint removed.
                # Retain independent changes to this issuer, e.g. PDL timing.
                _, streams = self.streams(options, p)
                site = next(s for s, group, _, _ in streams if group[0].first == pc)
                without = replace(p, moves=tuple(m for m in p.moves if m.site != site))
                replacement = super().programs(options, without).get(pc)
                if replacement is None:
                    del programs[pc]
                else:
                    programs[pc] = replacement
            else:
                move = next(
                    m
                    for m in p.moves
                    if m.site
                    == next(
                        s
                        for s, group, _, _ in self.streams(options, p)[1]
                        if group[0].first == pc
                    )
                )
                if target.nbytes < move.mib * 2**20 or target.data_ptr() % 16:
                    raise InfeasiblePlacement("Unaligned or incomplete projection")
                programs[pc] = parts, src, threads, target
        return programs

    def calls(self, options, p):
        calls = super().calls(options, p)
        data = (*self.operands[:3], *self.encoded[p.bits], *self.scratch)
        if p.deferred_mib:
            i = next(i for i, c in enumerate(calls) if c.first == self.mv.first)
            calls[i] = adaptive.bind(
                calls[i], deferred(p), (*data, *self.rotated), 256, 1, self.n
            )
        if p.retire:
            i = next(i for i, c in enumerate(calls) if c.first == self.sample.first + 1)
            tail, end = calls[i - 1 : i + 1]
            if tail.flags or end.flags or tail.end or tail.first:
                raise ValueError("Changed private reduction cut")
            calls[i - 1 : i + 1] = [
                adaptive.bind(
                    end,
                    retirement(self.n, p),
                    (*data, *self.operands[3:]),
                    tail.threads,
                    tail.grid,
                    self.n,
                )
            ]
        schedule_edges(self.model.actions, calls)
        return calls
