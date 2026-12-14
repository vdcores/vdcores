"""Resource-driven proposals for full decoding, including the iteration edge."""

from collections import Counter, defaultdict
from dataclasses import replace

from inst_evolve import digest
from inst_frontier import diagnose, layouts, priority

from . import explore, repartition
from .schedule import Placement


def key(opt, p):
    return digest([opt, p.record()])[:20]


def record(parent, opt, p, family, kind, evidence=None):
    patch = {k: v for k, v in opt.items() if k != "flow" and parent.get(k) != v}
    a, b = parent["flow"], opt["flow"]
    edits = {k: b.get(k) for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)}
    return dict(
        patch=patch,
        edits=edits,
        placement=p.record(),
        family=family,
        kind=kind,
        evidence=evidence,
    )


def recover(parent, proposal):
    layout = dict(parent["flow"])
    for k, v in proposal["edits"].items():
        if v is None:
            layout.pop(k)
        else:
            layout[k] = v
    return dict(parent, **proposal["patch"], flow=layout), Placement(
        **proposal["placement"]
    )


def formats(model, b):
    """Import arithmetic choices once per distinct typed shape. No warp role is imported."""
    if b.kind == "splice":
        l, r = b.ports
        return [
            dict(left=i, right=j) for i in formats(model, l) for j in formats(model, r)
        ]
    w = model.buf[b.ports[0]]
    if b.kind == "project":
        inject = b.end - b.pc == 5
        return [dict(inject=inject)] + [
            dict(inject=inject, packet=True, band=band, read=read, fix=fix)
            for addr, band in model.packets
            if addr == w.data_ptr()
            for read, fix in ((2, 0), (0, 1), (1, 2))
        ]
    if b.kind == "expert":
        return [dict(groups=w.shape[-1] // 128)]
    return [{}]


def shape(model, b):
    if b.kind == "splice":
        return tuple(shape(model, s) for s in b.ports)
    return (
        b.kind,
        b.end - b.pc,
        tuple((tuple(model.buf[k].shape), str(model.buf[k].dtype)) for k in b.ports),
    )


def overlay(p, item):
    pcs = {pc for a, b in item["pcs"] for pc in range(a, b)}
    keep = []
    for m in p.maps:
        windows = [pair for pair in m["pcs"] if not pcs.intersection(range(*pair))]
        if windows:
            keep.append(dict(m, pcs=windows))
    return replace(p, maps=(*keep, item))


def expressions(compiler, p, trace, state, rng):
    model = compiler.model
    hw = compiler.hw
    signals = diagnose(trace, hw)
    seen = Counter(
        item["evidence"]["shape"]
        for r in state["rounds"]
        for item in r["plans"].values()
        if item.get("evidence") and "shape" in item["evidence"]
    )
    clusters = defaultdict(list)
    for b in compiler.available.values():
        if p.join != "graph" and b.pc == 0:
            continue
        if all(i in signals for i in range(b.pc, b.end)):
            clusters[shape(model, b)].append(b)
    ranked = []
    for sig, items in clusters.items():
        shape_id = digest(sig)[:10]
        ranks = []
        for b in items:
            cost = sum(priority(signals[i], seen[shape_id]) for i in range(b.pc, b.end))
            ranks.append((cost, b))
        ranks.sort(key=lambda v: -v[0])
        ranked.append((sum(k for k, _ in ranks), shape_id, ranks))
    ranked.sort(key=lambda r: -r[0])
    number = len(state["rounds"])
    mode = ("rank", "claim", "resident", "static")[number % 4]
    queue = ("queue", "hybrid")[number % 2]
    fabric = ("cluster", "grid")[number % 2]
    quotas = [
        ("local", dict(warps=1)),
        ("parallel", {}),
        ("staged", dict(async_copy=True)),
        ("boundary", {}),
        ("transport", dict(split=("pdl", "cuda")[number % 2])),
        ("physical", dict(mode=mode)),
        ("dynamic", dict(mode=queue)),
        ("remote", dict(fabric=fabric)),
    ]
    used = set()
    for j, (kind, params) in enumerate(quotas):
        pool = list(ranked)
        if j > 1 and (number % 2 or state["stale"]):
            rng.shuffle(pool)
        for _, ident, ranks in pool:
            b = ranks[0][1]
            if (kind == "boundary") != (b.kind == "splice"):
                continue
            if ident in used and len(used) < min(len(pool), 4):
                continue
            possible = formats(model, b)
            recipe = rng.choice(possible)
            try:
                tile = b.tile(model, hw, recipe)
            except ValueError:
                continue
            observed = max(
                (signals[pc] for pc in range(b.pc, b.end)), key=lambda v: v["exposed"]
            )
            choices = list(
                layouts(tile, observed, hw, rng, restart=bool(state["stale"]), **params)
            )
            if not choices:
                continue
            # The best predicted placements compete with completely different
            # allocations, including plans the resource model rates poorly.
            plan, info = (
                rng.choice(choices)
                if rng.random() < 0.25
                else min(choices, key=lambda x: x[1]["ns"])
            )
            group = [k for _, k in ranks if recipe in formats(model, k)]
            take = (
                len(group)
                if kind in ("local", "parallel") and number % 2 == 0
                else min(len(group), rng.choice((1, 2, 4)))
            )
            pairs = [[x.pc, x.end] for x in group[:take]]
            if state["stale"] and len(group) > take:
                pairs = [[x.pc, x.end] for x in rng.sample(group, take)]
            item = dict(pcs=pairs, plan=plan, params=recipe, acquire=rng.random() < 0.8)
            used.add(ident)
            yield (
                kind,
                overlay(p, item),
                dict(
                    shape=ident, profile=observed, estimate=info, feasible=len(choices)
                ),
            )
            break


def feedback(model, p, rng, round_no):
    eligible = [
        (i, model.weights[op["inputs"][0]].nbytes)
        for i, op in enumerate(model.actions["instructions"])
        if op["inputs"]
        and op["inputs"][0] in model.weights
        and model.weights[op["inputs"][0]].nbytes >= 1 << 20
    ]
    for join in ("graph", "pdl", "fold"):
        repeat = (2, 3, 4, 2, 8)[round_no % 5]
        bridge = dict(
            repeat=repeat,
            join=join,
            entry_warps=rng.randint(1, 16),
            broadcast_rows=rng.choice((1, 2, 4)),
            disjoint=rng.choice((False, True)),
            retire=False if join == "fold" else p.retire,
            ahead=0,
            ahead_pc=-1,
            route="cta",
        )
        if join != "graph" and round_no % 2:
            pc, size = rng.choice(eligible[:6])
            bridge.update(
                ahead_pc=pc,
                ahead=rng.choice([i for i in (1, 2, 4, 8, 16) if i << 20 <= size]),
                route=rng.choice(("cta", "sm", "even", "odd")),
            )
        if join != "graph" and any(a == 0 for m in p.maps for a, _ in m["pcs"]):
            continue
        yield join, replace(p, **bridge)


def registry(compiler, opt, trace, state, rng, width):
    """Put the previously imported multi-operation implementations in the same pool."""
    model = compiler.model
    raw = diagnose(trace, compiler.hw)
    costs = {str(pc): priority(v, 0) / 1000 for pc, v in raw.items()}
    profile = dict(
        sms=model.sms,
        rows={str(trace["length"]): dict(cost=costs)},
        resources=model.lib.resources,
    )
    families = defaultdict(list)
    for move in explore.choices(model, opt, profile):
        families[move.kind].append((move.cost, move))
    prior = Counter(v["kind"] for r in state["rounds"] for v in r["plans"].values())
    kinds = sorted(
        families,
        key=lambda k: (prior[k], -max(v[0] for v in families[k]) * rng.random()),
    )
    for kind in kinds[:width]:
        choices = sorted(families[kind], key=lambda pair: -pair[0])
        score, move = rng.choice(choices if state["stale"] else choices[:4])
        yield kind, move.apply(opt), dict(pool=len(choices), cost=score)
    edits = defaultdict(list)
    for kind, option in repartition.edits(model, opt, model.sms, rng):
        edits[kind].append(option)
    for k in sorted(edits, key=lambda k: (prior[k], rng.random()))[:2]:
        yield k, rng.choice(edits[k]), dict(pool=len(edits[k]))


def feedback_off(p):
    return replace(
        p,
        repeat=1,
        join="graph",
        ahead=0,
        ahead_pc=-1,
        route="cta",
        entry_warps=8,
        broadcast_rows=1,
        disjoint=False,
    )


def physical_key(calls):
    """Identify an emitted program in this process, including the bound argument packets.

    The native library binds tensors directly. Generated calls retain Args
    objects for their private ports. Compare their contents, never the Python
    wrapper's identity. Keep the result local to this compilation.
    """
    import ctypes
    import hashlib

    from .cuda import Args

    checksum = hashlib.sha256()

    def include(x):
        if isinstance(x, Args):
            checksum.update(bytes(x))
        elif isinstance(x, ctypes.c_void_p):
            checksum.update(bytes(x))
        elif type(x) in (tuple, list):
            for v in x:
                include(v)

    for launch in calls:
        checksum.update(
            repr(
                (
                    launch.name,
                    launch.grid,
                    launch.threads,
                    launch.flags,
                    launch.n,
                    launch.s,
                    tuple(t.data_ptr() for t in launch.operands),
                )
            ).encode()
        )
        include(launch.invoke.__defaults__)
        # Ready graphs contain multiple generated launches.
        if launch.name.startswith("weave_"):
            names = launch.invoke.__code__.co_freevars
            inner = launch.invoke.__closure__[names.index("programs")].cell_contents
            checksum.update(physical_key(inner).encode())
    return checksum.hexdigest()
