"""Place anonymous read/write ranges together or rebuild private values at use."""

from dataclasses import replace
from itertools import product

from . import packets, ready, span


def interval(t):
    return ready.Slice("device", t.data_ptr(), t.data_ptr() + t.nbytes)


def disjoint(xs, ys):
    return not any(interval(x).overlaps(interval(y)) for x, y in product(xs, ys))


def private(model, group):
    """The ring write has a unique owner. Only the pure row expressions can be copied."""
    if len(group) != 2:
        return False
    a, d = group
    if len(a.operands) != 8 or len(d.operands) != 4:
        return False
    if not span.matches(model, a, "conv") or not span.matches(model, d, "delta"):
        return False
    if any(x.data_ptr() != y.data_ptr() for x, y in zip(a.operands[4:6], d.operands[1:3], strict=True)):
        return False
    if not disjoint(
        [a.operands[2], d.operands[0], d.operands[3]], [*a.operands[:2], a.operands[3], *a.operands[6:]]
    ):
        return False
    if not disjoint([a.operands[2]], [d.operands[0], d.operands[3]]) or not disjoint(
        d.operands[:1], d.operands[3:]
    ):
        return False
    # Multiple SSA ports may have the same producer. Check actual uses.
    if not hasattr(model, "uses"):
        model.uses = {}
        for edge in model.actions["edges"]:
            model.uses.setdefault(edge["operand"], set()).add(edge["consumer"])
    for pc in a.instructions():
        for name in model.actions["instructions"][pc]["outputs"]:
            if name in model.actions["instructions"][a.first]["outputs"][1:]:
                continue  # elected state update
            if not model.uses.get(name, set()).issubset((*a.instructions(), *d.instructions())):
                return False
    return True


def continuation(model, calls):
    """Prove exclusive ownership of the 128-row reduction input."""
    if len(calls) != 3 or not private(model, calls[:2]):
        return False
    a, d, g = calls
    if len(g.operands) != 4 or not span.matches(model, g, "gated_norm"):
        return False
    source, weight, branch, dest = g.operands
    return (
        source.data_ptr() == d.operands[3].data_ptr()
        and branch.data_ptr() == a.operands[0].data_ptr()
        and (source.numel(), weight.numel(), dest.numel()) == (4096, 128, 4096)
        and branch.numel() >= 12288
        and model.uses.get(model.actions["instructions"][d.end - 1]["outputs"][0]) == {g.first}
        and disjoint([dest], [*a.operands, *d.operands, weight])
        and disjoint([weight], [a.operands[2], d.operands[0], source])
    )


def contract(model, c):
    return (
        len(c.operands) == 4
        and span.matches(model, c, "mv", "mix")
        and tuple(c.operands[0].shape) == (8192, 256)
    )


def teams(extent, jobs, widths, sms):
    """Retile contiguous rows; a short job span may overlap the main warp range."""
    choices = []
    for w in widths:
        for n in range(1, min(16, extent // w) + 1):
            if extent % (w * n):
                continue
            blocks = extent // (n * w)
            for offset in range(min(w, 32 - jobs) + 1):
                width = max(w, offset + jobs)
                # Cover the device, then minimize duplicated work, depth
                # and resident warps that do not own a consumer row.
                coverage = min(blocks, sms)
                waves = (blocks + sms - 1) // sms
                score = coverage / (waves * (n + jobs / w) * (width / w))
                choices.append((-score, offset, w, n))
    for _, offset, w, n in sorted(choices):
        yield w, n, offset


def layouts(kind, sms):
    if kind == "replica":
        # Every consumer uses all terms of its group, so sharing stops
        # at a group boundary even when that leaves a partial SM wave.
        for w, n, offset in teams(4096, 4, (1, 2, 4, 8, 16, 32), sms):
            if 128 % (w * n):
                continue
            for ahead in (True, False):
                yield dict(link=kind, length=2, warps=w, rows=n, offset=offset, advance=ahead, early=True)
    elif kind == "contract":
        for w, v, stage in product((32, 16, 8, 4, 2, 1), (2, 4, 1), (True, False)):
            if w * v % 4 == 0:
                yield dict(link=kind, warps=w, fold=v, stage=stage)


def emit(model, calls, conf, hint=""):
    w = conf["warps"]
    if type(w) is not int or not 1 <= w <= 32:
        raise ValueError("Invalid warp count")
    if conf["link"] == "replica":
        n, offset = conf["rows"], conf["offset"]
        if (
            not private(model, calls[:2])
            or type(n) is not int or type(offset) is not int
            or n not in range(1, 17)
            or 128 % (w * n)
            or not 0 <= offset <= min(w, 28)
        ):
            raise ValueError("Cannot rebuild a live or partial row group")
        if bool(calls[0].flags & 1) != bool(conf["early"]):
            raise ValueError("Unmatched replica acquire")
        move = "at" in conf.get("hint", {})
        if "finish" in conf:
            scope = conf["finish"]
            count = 128 // (w * n)
            owner = conf["owner"]
            if (
                not continuation(model, calls)
                or offset + 4 > w
                or type(owner) is not int
                or not 0 <= owner < w
                or scope not in ("cta", "arrival", "cluster")
                or (scope == "cta") != (count == 1)
                or scope == "cluster" and count not in (2, 4, 8)
            ):
                raise ValueError("Invalid continuation, writer group or reader warp")
            mode = ("cta", "arrival", "cluster").index(scope) + 1
            cluster = f"__cluster_dims__({count},1,1) " if scope == "cluster" else ""
            args = f"{w},{n},{int(conf['advance'])},{offset},{mode},{owner},{int(bool(conf['eager']))}"
            step = "move" if move else "NoMove{}"
            body = f"restate<{args}>(a0,a1,{step},a2,sync);"
            return (
                f"__global__ void {cluster}ENTRY(Args a0,Args a1,Args a2,unsigned*sync){{{body}}}",
                32 * w,
                32 * count,
            )
        if len(calls) != 2:
            raise ValueError("Missing continuation")
        extra = ",move" if move else ""
        body = f"restate<{w},{n},{int(conf['advance'])},{offset}>(a0,a1{extra});"
        return (
            "__global__ void ENTRY(Args a0,Args a1,unsigned*sync){" + body + "}",
            32 * max(w, offset + 4),
            4096 // (w * n),
        )
    v = conf["fold"]
    if len(calls) != 1 or not contract(model, calls[0]) or v not in (1, 2, 4) or w * v % 4 or 8192 % (w * v):
        raise ValueError("Incomplete lane teams")
    scope = conf.get("scope", 0)
    transpose = int(bool(conf.get("transpose")))
    if (
        type(scope) is not int
        or scope
        and (scope < 1 or w % scope or scope * v % 4 or w // scope > 16 or v == 4)
    ):
        raise ValueError("A barrier group splits a fold or exhausts named barriers")
    if transpose and v != 2:
        raise ValueError("The two row axes must both have extent two")
    step = f",{conf['announce']}" if conf.get("announce") else ""
    body = hint + f"squeeze<{w},{v},{int(conf['stage'])},{scope},{transpose}{step}>(a0);"
    return "__global__ void ENTRY(Args a0,unsigned*sync){" + body + "}", 32 * w, 8192 // (w * v)


def ports(model, c):
    """Only this adapter knows the ABI. Each returned unit is independently movable."""
    if c.extra or not c.operands:
        return None
    a = c.operands
    if (
        len(a) == 3
        and c.n
        and c.n % 16 == 0
        and span.matches(model, c, "mv")
        and tuple(a[0].shape) == (c.n, 2048)
    ):
        return "packet", a[:2], a[2:], c.n, 32
    if len(a) == 7 and span.matches(model, c, "rope"):
        return "rope", (*a[:3], *a[5:]), a[3:5], 18, 256
    if len(a) == 7 and span.matches(model, c, "pool"):
        return "pool", a[:6], (a[3], a[6]), 5, 128
    if len(a) == 3 and span.matches(model, c, "norm"):
        return "rms", a[:2], a[2:], 4, 256
    return None


def frontier(model, calls):
    """Build a new schedule from storage hazards, independent of the imported grids."""
    ops = [ports(model, c) for c in calls]
    if len(calls) < 2 or not all(ops) or calls[0].flags & ~1 or any(c.flags for c in calls[1:]):
        return None
    work = [
        ready.Work(i, 0, n, tuple(map(interval, reads)), tuple(map(interval, writes)), n)
        for i, (_, reads, writes, n, _) in enumerate(ops)
    ]
    sets = [[w.data for w in group] for group in ready.layers(work)]
    if len(sets) >= len(calls) or sets[0][0] != 0:
        return None
    for layer, group in enumerate(sets):
        kinds = {ops[i][0] == "packet" for i in group}
        if len(kinds) > 1 or (layer == 0 and calls[0].flags and False in kinds):
            return None
        if True in kinds:
            # Only immutable weights may be read before the acquire.
            if any(
                model.actions["instructions"][calls[i].first]["inputs"][0] not in model.weights
                for i in group
            ):
                return None
    return sets


def merge(model, calls, conf, prepare):
    from .flow import lower

    plan = frontier(model, calls)
    if not plan:
        raise ValueError("Missing independent ranges")
    result = []
    for layer, indices in enumerate(plan):
        group = [replace(calls[i], flags=0 if layer else calls[0].flags) for i in indices]
        result.append(lower(model, group, dict(conf, link="ranges"), prepare))
    return result


def ranges(model, calls, conf):
    """Map disjoint ranks to one physical grid with private CTA collectives."""
    info = [ports(model, c) for c in calls]
    packets_only = info[0][0] == "packet"
    size = sum(p[3] for p in info)
    w = conf["warps"]
    if type(w) is not int or w not in range(1, 33) or (packets_only and size % w):
        raise ValueError("Invalid range width")
    threads = 32 * w if packets_only else max(p[4] for p in info)
    blocks = size // w if packets_only else size
    args = ",".join(f"Args a{i}" for i in range(len(calls)))
    code = ["__global__ void ENTRY(" + args + ",unsigned*sync){"]
    code.append(f"int rank=blockIdx.x*{w}+warp;" if packets_only else "int rank=blockIdx.x;")
    order = list(range(len(calls)))
    if conf.get("reverse"):
        order.reverse()
    for i in order:
        name, _, _, n, active = info[i]
        code.append(f"if(rank<{n}){{")
        if packets_only:
            base = packets.constant(conf["band"])
            early = int(bool(conf["early"]))
            code.append(f"packet_dot<1,{base}u,{early}>(a{i},rank);")
        else:
            code.append(f"if(tid<{active}){{a{i}.k=rank;a{i}.flags={active}<<8;run_{name}(a{i});}}")
        code.append(f"return;}}rank-={n};")
    return "".join(code) + "}", threads, blocks


def frontiers(model, calls):
    """Find disjoint independent groups. Stop growing at the next unsupported ABI."""
    i = 0
    while i < len(calls):
        if not ports(model, calls[i]):
            i += 1
            continue
        end = i + 1
        while end < len(calls) and end - i < 8 and not calls[end].flags and ports(model, calls[end]):
            end += 1
        for last in range(end, i + 1, -1):
            plan = frontier(model, calls[i:last])
            if plan:
                yield i, last, plan
                i = last
                break
        else:
            i += 1
