"""Partition the ready sets of split SSA tiles. Only the adapter knows CUDA names."""

from dataclasses import dataclass, replace
from math import ceil

from .runtime import Call


@dataclass(frozen=True)
class Slice:
    port: str
    first: int = 0
    end: int = 1 << 48

    def overlaps(self, other):
        return self.port == other.port and self.first < other.end and other.first < self.end


@dataclass(frozen=True)
class Work:
    data: int
    begin: int
    end: int
    reads: tuple
    writes: tuple
    cost: int


def layers(work, slack=0, reverse=False):
    """Schedule anonymous warp ranges by intersecting ports, including WAR and WAW."""
    if not 0 <= slack <= 1:
        raise ValueError("Invalid movement fraction")
    deps = []
    earliest = []
    for i, v in enumerate(work):
        pred = [
            j
            for j, u in enumerate(work[:i])
            if any(x.overlaps(y) for x in u.writes for y in (*v.reads, *v.writes))
            or any(x.overlaps(y) for x in u.reads for y in v.writes)
        ]
        deps.append(pred)
        earliest.append(1 + max((earliest[j] for j in pred), default=-1))
    depth = max(earliest)
    latest = [depth] * len(work)
    for i in reversed(range(len(work))):
        for j in deps[i]:
            latest[j] = min(latest[j], latest[i] - 1)
    groups = [[] for _ in range(depth + 1)]
    for i, v in enumerate(work):
        at = earliest[i] + round(slack * (latest[i] - earliest[i]))
        groups[at].append(v)
    return [sorted(g, key=lambda v: -v.cost, reverse=reverse) for g in groups]


def split(model, calls):
    """Derive the operand footprints once, before assigning warps to launches.

    A warp job writes either a row, a fixed affine vector, or an entire
    reduction. Break rows wherever a consumer footprint starts or stops.
    """
    ops = []
    work = []

    def add(c, n, cost, reads, writes):
        work.append(Work(len(ops), 0, n, tuple(reads), tuple(writes), cost))
        ops.append(c)

    for c in calls:
        r = model.regions_by_pc[c.first]
        x, y = r.reads, r.writes
        ins = list(map(Slice, x))
        out = list(map(Slice, y))
        if c.name in ("mv2048_stage", "mv2048", "mv512") and not c.flags & 56:
            add(c, c.n, c.operands[0].shape[1], ins, [Slice(y[0], 0, c.n)])
        elif c.name == "conv":
            add(c, 65, 256, [Slice(x[0], 0, 8192), Slice(x[0], 12288, 12352), *ins[1:]], out)
        elif c.name == "delta":
            add(c, 4096, 512, ins, out)
        elif c.name == "gate_stage":
            add(c, 32, 128, [*ins[:2], Slice(x[2], 8192, 12288)], out)
        elif c.name in ("route", "dispatch"):
            add(
                replace(c, name="route", operands=c.operands[:3], extra=()),
                1,
                512,
                [Slice(x[0], 0, 257)],
                out,
            )
            for lo, hi in c.extra:
                t = model.regions_by_pc[lo]
                args = tuple(model.buf[p] for p in t.reads + t.writes)
                a = Call(t.kind, None, 1, 32, lo, hi, operands=args, n=16)
                if t.kind == "quant":
                    add(a, 16, 128, map(Slice, t.reads), map(Slice, t.writes))
                elif t.kind == "shared_act":
                    add(a, 16, 64, [Slice(x[0], 257, 1281)], map(Slice, t.writes))
                else:
                    raise ValueError("Missing tile adapter")
        elif c.name == "shared_act":
            add(c, 16, 64, [Slice(x[0], 257, 1281)], out)
        elif c.name == "quant":
            add(c, c.n, 128, ins, out)
        else:
            raise ValueError("No independent warp variant")
    pieces = []
    for i, w in enumerate(work):
        if len(w.writes) != 1 or w.end != w.writes[0].end:
            pieces.append(w)
            continue
        v = w.writes[0]
        cuts = {0, w.end}
        for u in work[i + 1 :]:
            for a in u.reads:
                if a.overlaps(v):
                    cuts.update((a.first, min(w.end, a.end)))
        starts = sorted(cuts)
        for lo, hi in zip(starts, starts[1:], strict=False):
            pieces.append(replace(w, begin=lo, end=hi, writes=(Slice(v.port, lo, hi),)))
    return ops, pieces


def plan(model, calls, conf):
    ops, work = split(model, calls)
    groups = layers(work, conf.get("slack", 0), conf.get("reverse", False))
    for i, g in enumerate(groups):
        warps = conf.get("widths", {}).get(str(i), conf.get("warps", 4))
        if not 1 <= warps <= 32:
            raise ValueError("Invalid warp width")
        members = []
        total = sum(t.end - t.begin for t in g)
        for w in g:
            c = ops[w.data]
            flags = (calls[0].flags & 1 if not i else 0) | (
                calls[-1].flags & 2 if i + 1 == len(groups) else 0
            )
            members.append(replace(c, threads=32 * warps, grid=ceil(total / warps), flags=flags))
        yield (
            members,
            dict(
                link="bundle",
                spans=[(w.begin, w.end) for w in g],
                redux=[str(j) for j, c in enumerate(members) if c.name == "route" and conf.get("integer")],
            ),
        )


def bundle(phases, spans, hint):
    """Place individual warp jobs from the same ready set side by side.

    In a virtual one-warp tile, global rank equals virtual CTA plus physical
    warp id. Adjust the virtual rank so assignments may start mid-CTA.
    """
    lines = [
        "__global__ void ENTRY(" + ",".join(f"Args a{i}" for i in range(len(phases))) + ",unsigned*sync){",
        "int rank=blockIdx.x*(blockDim.x/32)+warp;",
        hint,
    ]
    if phases[-1].flags & 2:
        lines.append("cudaTriggerProgrammaticLaunchCompletion();")
    offset = 0
    for i, (p, (start, end)) in enumerate(zip(phases, spans, strict=True)):
        # Preserve a split-phase load only when the implementation has an acquire.
        early = p.name in ("mv2048_stage", "gate_stage", "delta")
        lines.append(f"if(rank<{offset + end - start}){{")
        if p.flags & 1 and not early:
            lines.append("cudaGridDependencySynchronize();")
        lines.append(f"a{i}.flags=(32<<8)|{int(early and p.flags & 1)};a{i}.k=rank+({start - offset})-warp;")
        lines.append(f"run_{p.name}(a{i});return;}}")
        offset += end - start
    lines.append("}")
    return "\n".join(lines)


def weave(model, calls, conf, prepare):
    from .flow import lower

    programs = [lower(model, group, options, prepare) for group, options in plan(model, calls, conf)]
    if prepare is not None:
        return calls[0]

    def invoke(stream):
        for p in programs:
            p.invoke(stream)

    # Graph capture records every generated kernel separately. Expose a
    # single owner externally, since one SSA output can have several writers.
    ranges = [(c.first, c.end) for c in calls] + [e for c in calls for e in c.extra]
    return Call(
        "weave_" + "_".join(p.name[5:] for p in programs),
        invoke,
        sum(p.grid for p in programs),
        max(p.threads for p in programs),
        *ranges[0],
        (calls[0].flags & 1) | (calls[-1].flags & 2),
        tuple(ranges[1:]),
    )
