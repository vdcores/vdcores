"""Bounded search over launch, tile team, CTA and aligned warp locations.

The core sees SSA dependencies and resource contracts only. A tile team
is the set of CTA ranks executing one instance of a launch. Tile counts
are independent of the number of participating ranks.
"""

from collections import Counter
from math import ceil
from random import Random
from statistics import mean

from inst_mapping import compile_mapping, feasible_groups, topology
from inst_population import fingerprint, progress, scores, strategies
from inst_resources import Device, Variant, reserve

DEFAULT_DEVICE = Device()


def estimate(graph, costs, schedule, blocks, device, compiled=None, *, storage=None):
    """Cost a critical path with separate unit calendars on each CTA rank."""
    plan = compile_mapping(graph, schedule)
    if len(blocks) != len(plan["macros"]) or any(b <= 0 for b in blocks):
        raise ValueError("Supply a positive tile count per launch")
    if compiled is not None and len(compiled) != len(blocks):
        raise ValueError("Expected one footprint per compiled launch")
    edges = {(e["src"], e["dst"]): e for e in plan["edges"]}
    records = []
    for j, macro in enumerate(plan["macros"]):
        ranks = macro.get("ranks", 1)
        warps = macro["threads"] // 32
        owners = macro.get("ctas", {})
        lanes = [[0] * warps for _ in range(ranks)]
        units = [{} for _ in range(ranks)]
        finish = {}
        crossing = Counter()
        local_bytes = 0
        regs = 0
        for i, w in macro["ops"]:
            v = costs[i]
            if v.width != graph[i].width:
                raise ValueError("Contract and selected collective disagree")
            r = owners.get(i, 0)
            ready = 0
            for u, fmt in zip(graph[i].inputs, v.inputs, strict=True):
                if costs[u].output != fmt:
                    raise ValueError("Physical format mismatch")
            for u in graph[i].parents:
                e = edges[u, i]
                b = graph[u].size * 32 * graph[u].width if e["data"] else 0
                mode = e["transport"]
                if u not in finish:
                    crossing["spill"] += b
                    continue
                if mode in ("cta", "shared"):
                    latency = 28 + ceil(b / 128)
                elif mode in ("dsm", "cluster"):
                    latency = 140 + ceil(b / 32)
                elif mode in ("global", "grid"):
                    latency = 550 + ceil(2 * b / device.bandwidth)
                else:
                    latency = 0
                if mode not in ("order", "register"):
                    crossing[mode] += b
                ready = max(ready, finish[u] + latency)
            units[r], lanes[r], _, finish[i] = reserve(units[r], lanes[r], ready, v, w, device)
            regs = max(regs, v.registers + ceil(graph[i].size / 4))
            local_bytes += v.traffic
        shared = macro["shared_bytes"]
        if storage is not None:
            shared = storage[j]
        else:
            # Reserve private scratch on its owner. Lane values crossing
            # ranks already have a distinct allocation in compile_mapping.
            scratch = [0] * ranks
            for i, _ in macro["ops"]:
                scratch[owners.get(i, 0)] += costs[i].shared
            shared += max(scratch)
        if compiled:
            actual = compiled[j]
            if actual["threads"] != macro["threads"]:
                raise ValueError("Wrong compiled width")
            regs, shared = actual["registers"], actual["shared"]
        resident = device.resident(warps, regs, shared)
        if not resident or regs > 255:
            raise ValueError("Infeasible CTA footprint")
        tiles = blocks[j]
        waves = ceil(tiles * ranks / (resident * device.sms))
        span = max(finish.values())
        traffic = local_bytes + 2 * (crossing["spill"] + crossing["global"])
        cycles = max(span * waves, ceil(traffic * tiles / (device.sms * device.bandwidth)))
        if j:
            cycles += 190 if schedule["links"][j - 1] == "pdl" else 380
        records.append(
            dict(
                warps=warps,
                ranks=ranks,
                tiles=tiles,
                waves=waves,
                resident=resident,
                registers=regs,
                shared=shared,
                cycles=cycles,
                span=span,
                exchange=dict(crossing),
            )
        )
    return records


def pack(graph, costs, order, ranks, width, pressure=1.0, device=DEFAULT_DEVICE):
    """Assign a topological region, keeping high-volume producer chains together."""
    lanes = [[0] * width for _ in range(ranks)]
    units = [{} for _ in lanes]
    owner, finish = {}, {}
    group = []
    for i in order:
        v = costs[i]
        parents = [p for p in graph[i].parents if p in owner]
        best = None
        for r in range(ranks):
            for w in range(0, width - v.width + 1, v.width):
                ready = 0
                for u in parents:
                    old, prev = owner[u]
                    size = graph[u].size * 32 * graph[u].width if u in graph[i].inputs else 0
                    tax = 0 if (old, prev) == (r, w) else 24 + size / 128 if old == r else 140 + size / 32
                    ready = max(ready, finish[u] + ceil(tax * pressure))
                unit, lane, start, end = reserve(units[r], lanes[r], ready, v, w, device)
                score = (end, start, sum(lanes[r]), r, w)
                if best is None or score < best[0]:
                    best = score, unit, lane
        if not best:
            raise ValueError("No aligned warp range")
        (_, _, _, r, w), units_new, lanes_new = best
        units[r], lanes[r] = units_new, lanes_new
        owner[i] = r, w
        finish[i] = best[0][0]
        group.append([i, w])
    return group, {i: r for i, (r, w) in owner.items()}


def select(pool, state, count, seed):
    """Keep winners per workload, explore other families and periodically restart."""
    history, seen = state["history"], state["candidates"]
    restart = bool(history) and (
        len(history) % 3 == 2 or progress(history) >= progress(history[:-1]) - 0.0005
    )
    unseen = {k: v for k, v in pool.items() if k not in seen}
    if not unseen:
        return {}, restart
    wins = strategies(history, seen)
    # Retire slow neighborhoods from exploitation. A rare restart probe
    # can still revisit them in a different combination.
    ratios = {}
    for row in scores(history).values():
        for k, v in row.items():
            ratios.setdefault(k, []).append(v)
    best = {}
    for k, values in ratios.items():
        family = seen[k]["origin"]
        best[family] = min(best.get(family, float("inf")), mean(values))

    # Learn from the compiled stack size as well as timings. A new
    # traversal with the same physical footprint is a poor restart when
    # every previous instance spilled heavily and lost to the control.
    def shape(v):
        d = v["schedule"]
        ctas = d.get("ctas") or [0] * sum(map(len, d["groups"]))
        return tuple((1 + max(ctas[i] for i, _ in g), 1 + max(w for _, w in g)) for g in d["groups"])

    costly = {
        shape(seen[k])
        for k, vs in ratios.items()
        if mean(vs) > 1.05 and any(m.get("stack", 0) >= 1024 for m in seen[k].get("compiled", []))
    }
    costly.difference_update(shape(seen[k]) for k, vs in ratios.items() if mean(vs) <= 1.005)
    if any(shape(v) not in costly for v in unseen.values()):
        unseen = {k: v for k, v in unseen.items() if shape(v) not in costly}

    def loss(k):
        return max(0, best.get(unseen[k]["origin"], 1) - 1)

    chosen = {}
    rng = Random(seed)
    # Never spend all trials on the winner's neighborhood.
    explore = max(1, count // (2 if restart else 4)) if count > 1 else 0
    families = set()
    while unseen and len(chosen) < count - explore:

        def cost(k):
            v = unseen[k]
            f = v["origin"]
            return (
                loss(k) > 0.005,
                f in families,
                v["rank"] * (1 + 20 * loss(k)) / (1 + wins.get(f, 0) * 0.15),
                k,
            )

        k = min(unseen, key=cost)
        families.add(unseen[k]["origin"])
        chosen[k] = unseen.pop(k)

    def features(v):
        d = v["schedule"]
        ranks = d.get("ctas", [])
        loc = {(i, g, ranks[i] if ranks else 0, w) for g, ops in enumerate(d["groups"]) for i, w in ops}
        return (
            loc
            | set(enumerate(d["links"]))
            | set(d.get("tiles", {}).items())
            | set(d.get("execution", {}).items())
            | set(enumerate(d.get("fabrics", [])))
        )

    # A fixed-size novelty sample keeps planning cost bounded across resumes.
    reference = rng.sample(list(seen.values()), min(24, len(seen)))
    past = [features(v) for v in reference + list(chosen.values())]
    while unseen and len(chosen) < count:
        ranked = sorted(unseen, key=lambda k: (loss(k) > 0.005, unseen[k]["rank"]))
        if not restart or len(chosen) + 1 < count:
            ranked = [k for k in ranked if loss(k) <= 0.005] or ranked[:4]
        rng.shuffle(ranked)

        def novelty(k):
            f = features(unseen[k])
            return (
                min((len(f ^ p) for p in past), default=0) + 4 * (unseen[k]["origin"] not in families)
            ) / (1 + 50 * loss(k))

        k = max(ranked, key=novelty)
        families.add(unseen[k]["origin"])
        chosen[k] = unseen.pop(k)
        past.append(features(chosen[k]))
    return chosen, restart


def priority(model):
    """Screen aggregate exchange in addition to individual critical paths.

    Independent edges still contend at a rank's shared memory interface.
    Charge remote readers and long-lived spills once in the ranking prior.
    """
    total = 0
    for m in model:
        sizes = m["exchange"]
        remote = sizes.get("dsm", 0)
        offchip = sizes.get("spill", 0) + sizes.get("global", 0)
        total += m["cycles"] + m["waves"] * (ceil(remote / 32) + ceil(offchip / 8))
    return total


def proposals(graph, costs, tiles, state, seed, count, device=DEFAULT_DEVICE, *, max_ranks=8):
    """Generate launch boundaries, ranks and warp owners from the same edges.

    tiles[i] is the logical grid size of instruction i. One-to-one operands
    require equal grids. Grid completion edges can connect different grids.
    """
    if (
        len(tiles) != len(graph)
        or any(type(n) is not int or n <= 0 for n in tiles)
        or not graph
        or count < 1
        or max_ranks < 1
    ):
        raise ValueError("Invalid search domain")
    # Only readiness levels are needed. Avoid building the quadratic
    # transitive closure for a model-sized chain.
    canonical = topology(graph)
    levels = {}
    for i in canonical:
        levels[i] = 1 + max((levels[u] for u in graph[i].parents), default=-1)
    widest = max(Counter(levels.values()).values())
    if any(v.width != op.width for v, op in zip(costs, graph, strict=True)):
        raise ValueError("Resolve collective width before joint placement")
    for i, op in enumerate(graph):
        if tuple(costs[u].output for u in op.inputs) != costs[i].inputs:
            raise ValueError("Physical format mismatch")
        if any(tiles[i] != tiles[j] for j in (*op.inputs, *op.after)):
            raise ValueError("A tile edge requires a common index space")
    rng = Random(seed)
    pool = {}
    limit = max(16, 12 * count)
    if widest == 1 and not any(op.grid_after or op.after for op in graph):
        limit = 1
    for t in range(limit):
        order = topology(graph, rng) if t % 3 else canonical
        cuts = {j for j in range(1, len(order)) if tiles[order[j]] != tiles[order[j - 1]]}
        if t % 5 == 4 and len(order) > 1:
            # Sample several cuts. Avoid moving a high-volume value out of
            # registers just to separate a direct producer/consumer pair.
            def exchange(j, order=order):
                before = set(order[:j])
                live = {u for i in order[j:] for u in graph[i].inputs if u in before}
                return sum(graph[u].size * graph[u].width for u in live)

            cut = min(rng.sample(range(1, len(order)), min(4, len(order) - 1)), key=exchange)
            # Permit cheap data cuts at a real change of footprint, e.g.
            # a register-heavy prefix followed by a wide fanout.
            left = order[:cut]
            right = order[cut:]
            footprint = abs(max(costs[i].registers for i in left) - max(costs[i].registers for i in right))
            if not exchange(cut) or (exchange(cut) <= 32 and footprint >= 32 and widest > 1) or widest > 32:
                cuts.add(cut)
        regions = feasible_groups(graph, order, cuts)
        groups, links, fabrics, extent = [], [], [], []
        placement = [0] * len(graph)
        for region in regions:
            ready = Counter()
            for i in region:
                ready[levels[i]] += costs[i].width
            lanes = max(ready.values())
            minimum = max(costs[i].width for i in region)
            blocks = tiles[region[0]]
            cap = min(max_ranks, max(1, lanes // minimum))
            # No independent work or excess pressure: more CTAs only add traffic.
            if blocks >= device.sms and lanes <= 32:
                cap = 1
            ranks = 1 if t % 4 == 0 else rng.randint(1, cap)
            width = max(minimum, min(32, ceil(lanes / ranks)))
            if t % 3 == 1:
                width = rng.randint(minimum, width)
            group, owners = pack(graph, costs, region, ranks, width, rng.choice((0.5, 1, 2)), device)
            for i, r in owners.items():
                placement[i] = r
            groups.append(group)
            extent.append(blocks)
            fabrics.append("grid" if max(owners.values()) and rng.random() < 0.25 else "cluster")
            if len(groups) > 1:
                links.append(rng.choice(("pdl", "cuda")))
        d = dict(groups=groups, links=links, ctas=placement, fabrics=fabrics)
        k = fingerprint(d)
        if k in pool or k in state["candidates"]:
            continue
        try:
            model = estimate(graph, costs, d, extent, device)
        except ValueError:
            continue
        # Screen dense cross-rank traffic when the same frontier fits
        # locally and independent tiles can already occupy most SMs.
        if any(
            m["ranks"] > 1
            and m["tiles"] * 2 >= device.sms
            and m["ranks"] * m["warps"] <= 32
            and m["exchange"].get("dsm", 0) + m["exchange"].get("global", 0) > m["span"] * 32
            for m in model
        ):
            continue
        origin = (
            ("grid" if "grid" in fabrics else "cluster") if max(placement) else "launch" if links else "local"
        )
        pool[k] = dict(schedule=d, model=model, origin=origin, rank=priority(model))
    return select(pool, state, count, seed)


def vector_schedule(ir, *, allow_pdl=True, device=DEFAULT_DEVICE, count=8, seed=0):
    """Whole-graph entry point for the BF16 lane binding."""
    from inst_fragments import vector_program

    p, _ = vector_program(ir)
    # This binding has one physical format. Resource estimation happens
    # before scheduling and does not depend on any prior macro cover.
    costs = []
    for op in p.graph:
        memory = not op.inputs or not op.size
        costs.append(
            Variant(
                ("bf16x8",) * len(op.inputs),
                "bf16x8" if op.size else "",
                (("ldst", 4),) if memory else (("fp32", 8),),
                320 if memory else 16,
                8,
                traffic=512 if memory else 0,
            )
        )
    items, _ = proposals(
        p.graph, costs, [p.blocks] * len(p.graph), dict(history=[], candidates={}), seed, count, device
    )
    if not items:
        raise ValueError("No feasible vector placement within budget")
    best = min(items.values(), key=lambda v: v["rank"])["schedule"]
    if not allow_pdl:
        best = dict(best, links=["cuda"] * len(best["links"]))
    return best
