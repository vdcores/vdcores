"""Explore alternative reductions before assigning warp owners to their DAGs."""

import math
import random
from dataclasses import asdict, replace

from inst_donors.fragments import vector_program
from inst_donors.streams import contracts, max_depth
from inst_population import (
    fingerprint,
    progress,
    propose,
    scores,
    specialists,
    strategies,
)
from inst_reduction import Reduction
from inst_resources import colocate, folded, predict


def domain(shape, capacity, base, lengths):
    from inst_length import compile_regions

    # One search population can compete across the full length axis.
    # Retain the lane ABI of the longest region, not its tile decomposition.
    regions = compile_regions(shape, capacity, base)[1]
    r = regions[-1]
    prior = next(
        (
            s["mapping"]
            for s in reversed(regions)
            if "mapping" in s and all(s[k] == r[k] for k in ("x", "y", "z", "t", "merge_warps"))
        ),
        None,
    )
    return dict(
        left=0,
        right=capacity,
        region=r,
        prior=prior,
        dims=tuple(r[k] for k in ("x", "y", "z", "t", "splits", "merge_warps")),
        lengths=lengths,
    )


def program_for(site, capacity, dim, schedule):
    spec = Reduction(**schedule["reduction"])
    return vector_program(capacity, spec.bind(site["region"], dim, capacity), dim)


def same_graph(state, reduction):
    """Restrict evidence to one DAG before comparing physical placements."""
    candidates = {k: v for k, v in state["candidates"].items() if v["schedule"]["reduction"] == reduction}
    history = []
    for epoch in state["history"]:
        new = [k for k in epoch["new"] if k in candidates]
        if not new:
            continue
        measurements = {}
        for n, row in epoch["measurements"].items():
            times = {k: t for k, t in row["median_ms"].items() if k in candidates or k == "incumbent"}
            measurements[n] = dict(median_ms=times)
        history.append(dict(new=new, measurements=measurements))
    return dict(history=history, candidates=candidates)


def recompose(site, dim, state, device, parent, seed, count):
    """Apply the ordinary placement optimizer to the transformed graph."""
    schedule = parent["schedule"]
    p = program_for(site, site["right"], dim, schedule)
    reduction = schedule["reduction"]
    local = same_graph(state, reduction)
    result, _ = propose(
        p.graph,
        contracts(p),
        [p.blocks, 32],
        [min(5, p.steps), 1],
        max_depth(p),
        device,
        local,
        seed,
        max(3, count),
    )
    for item in result.values():
        d = dict(item["schedule"], reduction=reduction)
        yield (
            fingerprint(d),
            dict(
                item,
                schedule=d,
                origin="recompose." + item["origin"],
                recipe=parent["recipe"],
                instructions=len(p.graph),
            ),
        )


def propose_graphs(site, dim, state, device, seed, count):
    """Transfer a placement recipe, never old operation IDs, to each new graph."""
    r, history, seen = site["region"], state["history"], state["candidates"]
    capacity = site["right"]
    rng = random.Random(seed)
    initial = Reduction(r["z"], r["t"], r["splits"], r["merge_warps"])
    prior = site["prior"]
    starting_graph = vector_program(capacity, r, dim)
    initial_costs = contracts(starting_graph)
    if not prior or sum(map(len, prior["groups"])) != len(starting_graph.graph):
        prior = dict(
            groups=folded(starting_graph.graph, initial_costs, 1),
            execution=dict(slots=min(2, max_depth(starting_graph)), short=True, flat=True, bounded=True),
            links=["pdl"],
        )
    owners = dict(prior["groups"][0])
    issuers = {w for i, w in owners.items() if initial_costs[i].view >= 0}
    extra = len(issuers)
    recipe = dict(
        extra=extra,
        affine=extra == 1,
        join=colocate(starting_graph.graph, initial_costs, prior) == prior,
        execution=prior["execution"],
        links=prior["links"],
    )
    restart = bool(history) and (
        len(history) % 3 == 2 or progress(history) >= progress(history[:-1]) - 0.0005
    )
    parents = specialists(history)
    board = scores(history)
    if parents:
        parents.sort(key=lambda k: sum(min(1.0, row.get(k, 1.0)) for row in board.values()))
    pool = {}

    def add(spec, how, origin):
        if spec.splits > 512 or spec.splits // spec.merge_warps > 32:
            return
        try:
            region = spec.bind(r, dim, capacity)
            p = vector_program(capacity, region, dim)
            costs = contracts(p)
            groups = folded(p.graph, costs, how["extra"], affine=how["affine"], spread=2)
            e = dict(how["execution"])
            e["slots"] = min(max_depth(p), e["slots"])
            d = dict(groups=groups, execution=e, links=how["links"], reduction=asdict(spec))
            if how["join"]:
                d = colocate(p.graph, costs, d)
            if not spec.rescale:
                d["reduction"].pop("rescale")
            k = fingerprint(d)
            if k in seen or k in pool:
                return
            # Keep issue latency, CTA waves and reduction work separate.
            plans = predict(p.graph, costs, d, [p.blocks, 32], [min(5, p.steps), 1], device)
        except ValueError:
            return
        a, b = plans
        if a["warps"] > 32:
            return
        # The short simulation estimates steady-state work, not the
        # entire pass. Account for every remaining tile and the last wave.
        resident = [
            v["model"][0]["resident"]
            for v in seen.values()
            if v["compiled"][0]["threads"] == 32 * a["warps"] and v["compiled"][0]["shared"] == a["shared"]
        ]
        live = min(resident) if resident else a["resident"]
        waves = math.ceil(p.blocks / (device.sms * live))
        factor = p.steps / min(5, p.steps)
        estimate = max(a["span"] * waves, a["cycles"]) * factor + b["cycles"]
        pool[k] = dict(origin=origin, schedule=d, recipe=how, rank=estimate, instructions=len(p.graph))

    if not history:
        # Factor-of-two probes independently vary fan-out, scan work,
        # final association, and the grid, starting at the previous winner.
        s = initial
        for n in [s.merge_warps * 2, s.merge_warps // 2]:
            if 1 <= n <= 32 and s.splits % n == 0:
                add(replace(s, merge_warps=n), recipe, "stripe")
        for change in [
            dict(z=s.z * 2),
            dict(t=16 if s.t == 8 else 8),
            dict(splits=s.splits * 2),
            dict(splits=s.splits // 2),
            dict(radix=4),
            dict(z=max(1, s.z // 2)),
            dict(rescale=True),
            dict(),
        ]:
            try:
                v = replace(s, **change)
            except ValueError:
                continue
            add(v, recipe, "factor")
    if history:
        # Compare a different arithmetic implementation on identical geometry
        # at both the longest prompt and the control, before crossing factors.
        longest = board[max(board)]
        lead = seen[min(longest, key=longest.get)]
        for spec, how in [(Reduction(**lead["schedule"]["reduction"]), lead["recipe"]), (initial, recipe)]:
            add(replace(spec, rescale=not spec.rescale), how, "paired")
            add(replace(spec, radix=0, rescale=True), how, "paired")
    for name in parents[:4]:
        parent = seen[name]
        s = Reduction(**parent["schedule"]["reduction"])
        how = parent["recipe"]
        add(replace(s, rescale=not s.rescale), how, "arithmetic")
        for n in [4, 8, 16, 32]:
            if not s.splits % n:
                add(replace(s, merge_warps=n, radix=0), how, "stripe")
                add(replace(s, merge_warps=n, radix=0, rescale=True), how, "arithmetic")
        for fan in [0, 2, 4, 8]:
            if fan < s.merge_warps:
                try:
                    tree = replace(s, radix=fan)
                except ValueError:
                    continue
                add(tree, how, "tree")
        for z, t in [(s.z * 2, s.t), (max(1, s.z // 2), s.t), (s.z, 8), (s.z, 16)]:
            add(replace(s, z=z, t=t), how, "tile")
        # Round to a complete stripe and probe adjacent occupancy waves.
        occupancy = parent["model"][0]["resident"]
        for waves in range(1, 5):
            n = max(1, round(device.sms * occupancy * waves / (8 * s.merge_warps)))
            add(replace(s, splits=n * s.merge_warps), how, "waves")
        for n in [s.splits - s.merge_warps, s.splits + s.merge_warps]:
            if n > 0:
                add(replace(s, splits=n), how, "neighbor")
        for extra in [0, 1, 2]:
            add(s, dict(how, extra=extra, join=extra == 2), "placement")
        for depth in (1, 2, 3, 4):
            add(s, dict(how, execution=dict(how["execution"], slots=depth)), "buffer")
        for donor in parents:
            add(s, seen[donor]["recipe"], "crossover")
    for _ in range(48):
        z = rng.choice((2, 3, 4, 6, 8))
        t = rng.choice((8, 12, 16))
        stripes = rng.choice((4, 8, 16, 32))
        splits = stripes * rng.randint(2, min(24, 320 // stripes))
        fan = rng.choice([n for n in (0, 0, 2, 4) if n < stripes])
        how = recipe if not parents or rng.random() < 0.5 else seen[rng.choice(parents)]["recipe"]
        add(Reduction(z, t, splits, stripes, fan), how, "explore")

    chosen = {}
    if not history:
        return dict(list(pool.items())[:count]), restart

    # Mix low modeled cost with maximum distance from all observed graphs.
    def coords(v):
        spec = v["schedule"]["reduction"]
        return [math.log2(n + 1) for n in asdict(Reduction(**spec)).values()]

    visited = [coords(v) for v in seen.values()]
    reserved = max(1, count // (2 if restart else 4))
    families = {}
    for k, v in pool.items():
        families.setdefault(v["origin"], []).append(k)
    priorities = strategies(history, seen)

    def order(name):
        return -priorities.get(name, math.inf)

    for k in families.pop("paired", [])[: min(2, count - reserved)]:
        chosen[k] = pool.pop(k)
        visited.append(coords(chosen[k]))
    if len(chosen) < count - reserved:
        for k, item in recompose(site, dim, state, device, seen[parents[0]], seed, count // 3):
            if k not in seen and k not in chosen and k not in pool:
                chosen[k] = item
                visited.append(coords(item))
                if len(chosen) >= min(count - reserved, max(2, count // 3)):
                    break
    for key in sorted(families, key=order):
        family = families[key]
        if len(chosen) >= count - reserved:
            break
        k = min(family, key=lambda k: pool[k]["rank"])
        chosen[k] = pool.pop(k)
        visited.append(coords(chosen[k]))
    while pool and len(chosen) < count:
        ranked = sorted(pool, key=lambda k: pool[k]["rank"])
        choices = ranked if restart and len(chosen) == count - 1 else ranked[: max(5, len(ranked) // 5)]
        k = max(choices, key=lambda k: min(math.dist(coords(pool[k]), p) for p in visited))
        chosen[k] = pool.pop(k)
        visited.append(coords(chosen[k]))
    return chosen, restart
