"""Build candidate schedules for stream bindings from the joint allocator."""

from random import Random

from inst_donors.fragments import vector_program
from inst_donors.streams import contracts, max_depth
from inst_fragments import stages
from inst_joint import estimate, priority, proposals, select
from inst_mapping import Instruction
from inst_population import fingerprint, redistribute, specialists
from inst_resources import folded


def candidates(site, capacity, dim, state, device, seed, count):
    p = vector_program(capacity, site["region"], dim)
    costs = contracts(p)
    prior = site["prior"]
    if not prior:
        prior = dict(
            groups=folded(p.graph, costs, 1),
            execution=dict(slots=min(max_depth(p), 2), short=True, bounded=True),
            links=["pdl"],
        )
    seen = state["candidates"]
    anchors = [prior] + [
        seen[k]["schedule"] for k in specialists(state["history"])[:3] if "execution" in seen[k]["schedule"]
    ]
    _, splits, stripes = p.extent
    offset = len(p.graph) - stripes - 3
    rng = Random(seed)
    pool = {}
    # The dense scan has a vector lowering. All downstream instructions
    # have first-class lane bodies and can change owner independently.
    parts = [n for n in range(1, dim // 32 + 1) if dim % (32 * n) == 0]
    spans = [n for n in range(1, splits + 1) if not splits % n]

    def add(anchor, part, span, trim, origin, tail=None, link=None, inherit=False, **extra):
        first = anchor["groups"][0]
        if inherit:
            tail = dict(
                groups=[[[i - offset, w] for i, w in g] for g in anchor["groups"][1:]],
                links=anchor["links"][1:],
                ctas=anchor["ctas"][offset:],
                fabrics=anchor["fabrics"][1:],
            )
        if tail is None:
            tail = dict(
                groups=[[[i - offset, w] for i, w in prior["groups"][1]]],
                links=[],
                ctas=[0] * (len(p.graph) - offset),
                fabrics=["cluster"],
            )
        d = dict(
            groups=[first, *[[[i + offset, w] for i, w in group] for group in tail["groups"]]],
            ctas=[0] * offset + tail["ctas"],
            fabrics=["cluster", *tail["fabrics"]],
            links=[link or anchor["links"][0], *tail["links"]],
            execution=anchor["execution"],
            tiles=dict(parts=part, span=span, trim=trim, **extra),
        )
        k = fingerprint(d)
        if k in pool or k in seen:
            return
        try:
            model = cost(p, d, device)
        except ValueError:
            return
        pool[k] = dict(schedule=d, origin=origin, rank=priority(model))

    for a in anchors:
        # Cross a measured placement with different storage lifetimes,
        # lane assignments and an independent tile traversal.
        opts = a.get("tiles", dict(parts=1, span=1, trim=False, native=True)).copy()
        args = [opts.pop(key) for key in ("parts", "span", "trim")]
        inherit = "ctas" in a
        if not a["execution"].get("collective"):
            add(a, *args, "storage", inherit=inherit, **dict(opts, private=not opts.get("private", False)))
        if p.geometry[1] == 16:
            owner = a["groups"][0][-1][1]
            peer = (owner + 1) % (1 + max(w for _, w in a["groups"][0]))
            for private in (False, True):
                add(a, *args, "parallel", inherit=inherit, **dict(opts, peer=peer, private=private))
        if not a["execution"].get("local_async"):
            simple = dict(a, groups=folded(p.graph, costs, 1))
            simple = redistribute(costs, simple, rng)
            add(
                dict(a, groups=[simple["groups"][0], *a["groups"][1:]]),
                *args,
                "redistribute",
                inherit=inherit,
                **{k: v for k, v in opts.items() if k != "peer"},
            )
        add(a, args[0], rng.choice(spans), args[2], "cross", inherit=inherit, **opts)
    for part in parts:
        for trim in (False, True):
            add(prior, part, 1, trim, "trim" if trim else "stripe")
    # Pass only dependency IDs, shapes and footprints across the boundary.
    graph = [
        Instruction(tuple(u - offset for u in op.inputs), op.size, width=op.width) for op in p.graph[offset:]
    ]
    variants, _ = proposals(
        graph, costs[offset:], [32] * len(graph), dict(history=[], candidates={}), seed, max(6, count), device
    )
    for item in variants.values():
        add(prior, 1, 1, False, item["origin"], item["schedule"])
    for _ in range(max(16, 6 * count)):
        parent = rng.choice(anchors)
        part = rng.choice(parts)
        span = rng.choice(spans)
        trim = rng.choice([True, False])
        add(parent, part, span, trim, "order" if span > 1 else "combine")
        e = parent["execution"]
        changed = (
            dict(e, slots=rng.randint(1, max_depth(p)))
            if rng.random() < 0.5
            else dict(e, flat=not e.get("flat"))
        )
        if not (changed.get("local_async") and changed["slots"] < 2):
            add(dict(parent, execution=changed), part, span, trim, "occupancy")
        if rng.random() < 0.3:
            add(parent, part, span, trim, "link", link="cuda")
    # Price whole-graph placements alongside accelerated array patterns.
    # Never make a whole decoder spill the full KV working set per layer.
    for k, v in lane_candidates(p, device, seed, min(3, count), rng.choice(parts)).items():
        if k not in seen:
            pool[k] = v
    return select(pool, state, count, seed)


def lane_candidates(p, device, seed, count, parts=1):
    opts = dict(lanes=True, parts=parts)
    body = p.retile(p, opts)
    costs = contracts(body, bulk=False)
    extent = [a["blocks"] or body.blocks for a in body.actions]
    items, _ = proposals(body.graph, costs, extent, dict(history=[], candidates={}), seed, count, device)
    pool = {}
    for v in items.values():
        d = dict(v["schedule"], tiles=opts)
        _, scratch, _ = stages(p, d, [], None)
        if scratch > 8 * 1024**2:
            continue
        pool[fingerprint(d)] = dict(schedule=d, origin="lanes", rank=v["rank"])
    return pool


def cost(p, d, device, compiled=None):
    # Array lowerings coalesce shared views or add private generations.
    # Price the actual buffer layout before spending an NVCC trial.
    storage = None
    if compiled is None:
        plan = stages(p, d, [], None)[2]
        storage = [m["shared_bytes"] for m in plan["macros"]]
    p = p.retile(p, d["tiles"])
    blocks = [p.actions[g[0][0]]["blocks"] or p.blocks for g in d["groups"]]
    return estimate(
        p.graph, contracts(p, bulk="execution" in d), d, blocks, device, compiled, storage=storage
    )


def learn_regressions(report, sites):
    """Turn rejected holdout slowdowns into constraints on the next search.

    Project to the nearest training point in the same region. Changing only
    the emission order of independent operands cannot evade the penalty.
    """

    def placement(d):
        return dict(d, groups=[sorted(g) for g in d["groups"]])

    for previous in report.get("previous", []):
        if previous["selection"]["winner"] == "candidate":
            continue
        for site, state, choices in zip(sites, report["sites"], previous["decisions"], strict=True):
            for n, ratio in previous["ratios"].items():
                n = int(n)
                if (
                    ratio <= 1.01
                    or not site["left"] <= n < site["right"]
                    or n > report["capacity"] - report["steps"]
                ):
                    continue
                name = next(k for start, k in reversed(choices) if start <= n)
                if name == "incumbent":
                    continue
                old = placement(state["candidates"][name]["schedule"])
                point = min(site["lengths"], key=lambda index: abs(index - n))
                excluded = state.setdefault("excluded", {}).setdefault(str(point), [])
                for k, v in state["candidates"].items():
                    if k not in excluded and placement(v["schedule"]) == old:
                        excluded.append(k)
