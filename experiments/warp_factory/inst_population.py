"""Persistent, multi-objective placement search over physical instruction contracts.

Each context is a separate objective. Preserve specialists, cross their mappings,
and reserve trials for unfamiliar layouts even after several losing rounds.
"""

import math
import random
import statistics
from collections import defaultdict
from dataclasses import replace

from inst_evolve import digest
from inst_resources import colocate, folded, predict


def fingerprint(d):
    return digest(d)[:12]


def features(d):
    return [
        *d["links"],
        *(tuple(w for _, w in g) for g in d["groups"]),
        *(
            d["execution"].get(k, False)
            for k in (
                "slots",
                "last_use",
                "short",
                "bounded",
                "late",
                "flat",
                "local_async",
                "collective",
            )
        ),
    ]


def distance(a, b):
    return sum(x != y for x, y in zip(features(a), features(b), strict=True))


def scores(history):
    """Normalize against the concurrently measured control before pooling."""
    cells = {}
    for epoch in history:
        for n, row in epoch["measurements"].items():
            baseline = row["median_ms"]["incumbent"]
            for k, t in row["median_ms"].items():
                if k != "incumbent":
                    cells.setdefault(int(n), {}).setdefault(k, []).append(t / baseline)
    return {n: {k: statistics.median(v) for k, v in row.items()} for n, row in cells.items()}


def specialists(history):
    names = []
    for _, row in sorted(scores(history).items()):
        if row:
            names.append(min(row, key=row.get))
    return list(dict.fromkeys(names))


def progress(history):
    board = scores(history)
    return statistics.mean(min(1, min(row.values())) for row in board.values()) if board else 1.0


def strategies(history, candidates):
    """Rank proposal families by an upper confidence bound on measured wins.

    Credit a trial for the fraction of lengths where it improved the earlier
    best. Compare peers with the same pre-round frontier, independent of order.
    Each family gets one vote per candidate, excluding specialist replays.
    """
    wins = defaultdict(list)
    best = defaultdict(lambda: 1.0)
    for epoch in history:
        board = scores([epoch])
        for k in epoch["new"]:
            gain = statistics.mean(int(row[k] < best[n] - 0.0005) for n, row in board.items())
            wins[candidates[k]["origin"]].append(gain)
        for n, row in board.items():
            best[n] = min(best[n], min(row.values()))
    total = sum(map(len, wins.values()))
    return {
        k: statistics.mean(values) + math.sqrt(2 * math.log(total) / len(values))
        for k, values in wins.items()
    }


def access_costs(costs, d):
    if not d["execution"].get("local_async"):
        return costs
    return [
        replace(
            v,
            service=(("ldst", v.traffic // 128), ("issue", v.traffic // 512)),
            latency=360,
        )
        if v.view >= 0
        else v
        for v in costs
    ]


def localize(graph, costs, d):
    """When each moved slice has one reader, its owner can wait locally."""
    if not 2 <= d["execution"]["slots"] <= 8:
        return None
    owners = dict(d["groups"][0])
    moved = {i for i in owners if costs[i].view >= 0}
    for i in moved:
        readers = {owners[j] for j in owners if i in graph[j].inputs}
        if len(readers) != 1:
            return None
        owners[i] = next(iter(readers))
    return dict(
        d,
        groups=[[[i, w] for i, w in owners.items()], *d["groups"][1:]],
        execution=dict(d["execution"], local_async=True, short=True),
    )


def redistribute(costs, d, rng):
    """Break the affine assignment without splitting register chains.

    Start with no extra warps. Permute entire chains, then independently
    assign each movable shared subview to an existing or a new issue lane.
    The transaction coalescer will join any resulting adjacent runs.
    """
    original, *rest = d["groups"]
    width = 1 + max(w for _, w in original)
    lanes = list(range(width))
    rng.shuffle(lanes)
    active = rng.sample(lanes, rng.randint(1, width))
    out = []
    for i, w in original:
        owner = lanes[w]
        if costs[i].view >= 0:
            if width < 32 and rng.random() < 0.25:
                active.append(width)
                width += 1
            owner = rng.choice(active)
        out.append([i, owner])
    # Renumber the extra lanes if some received no work.
    packing = {w: j for j, w in enumerate(sorted({w for _, w in out}))}
    return dict(d, groups=[[[i, packing[w]] for i, w in out], *rest])


def propose(graph, costs, blocks, steps, depth, device, state, seed, count):
    """Return unique, legal layouts. Hardware cost screens the proposals only."""
    history = state["history"]
    seen = state["candidates"]
    rng = random.Random(seed)
    parents = specialists(history)
    pool = {}
    visited_features = {tuple(features(v["schedule"])) for v in seen.values()}
    views = len({c.view for c in costs if c.view >= 0})
    stalled = bool(history) and progress(history) >= progress(history[:-1]) - 0.0005
    restart = stalled or len(history) % 3 == 2

    def try_add(d, origin):
        if d["execution"].get("local_async"):
            if d != localize(graph, costs, d):
                return
        k = fingerprint(d)
        signature = tuple(features(d))
        if k in seen or k in pool or signature in visited_features:
            return
        # Sampling several live generations retains reuse pressure without
        # simulating the entire prefix for every neighbor.
        try:
            estimates = predict(graph, access_costs(costs, d), d, blocks, steps, device)
        except ValueError:
            return
        primary = estimates[0]
        # Refit occupancy using the closest compiled layout of the same width.
        fits = [v for v in seen.values() if v["compiled"][0]["threads"] == 32 * primary["warps"]]
        if fits:
            near = min(fits, key=lambda v: distance(d, v["schedule"]))
            reg = near["compiled"][0]["registers"]
            active = device.resident(primary["warps"], reg, primary["shared"])
            if not active:
                return
            primary["resident"] = active
            primary["cycles"] = max(
                primary["cycles"],
                math.ceil(blocks[0] / (active * device.sms)) * primary["span"],
            )
        cost = sum(q["cycles"] + q["span"] / q["resident"] for q in estimates)
        pool[k] = dict(schedule=d, origin=origin, rank=cost)
        visited_features.add(signature)

    def layout(e, slots, join, affine=False, link="pdl", **kw):
        groups = folded(graph, costs, e, spread=views, affine=affine)
        execution = dict(flat=True, short=True, bounded=True, slots=slots)
        execution.update(kw)
        d = dict(groups=groups, execution=execution, links=[link] * (len(groups) - 1))
        return colocate(graph, costs, d) if join else d

    if not history:
        for slots, join in ((2, False), (3, True), (1, True)):
            try_add(layout(views, min(slots, depth), join), "seed")
        try_add(layout(1, min(2, depth), False, True, "cuda"), "seed")
    for slots in range(2, min(5, depth) + 1):
        for affine in (False, True):
            for link in ("cuda", "pdl"):
                other = localize(graph, costs, layout(0, slots, False, affine, link))
                if other:
                    try_add(other, "local")
    for k in parents:
        base = seen[k]["schedule"]
        old = base["execution"]
        for n in [old["slots"] - 1, old["slots"] + 1]:
            if 1 <= n <= depth:
                try_add(dict(base, execution=dict(old, slots=n)), "depth")
        try_add(
            dict(base, links=["cuda" if x == "pdl" else "pdl" for x in base["links"]]),
            "link",
        )
        try_add(colocate(graph, costs, base), "publication")
        for flag in ("last_use", "late", "short", "flat", "bounded"):
            try_add(dict(base, execution=dict(old, **{flag: not old.get(flag)})), "mutation")
        for j in parents:
            donor = seen[j]["schedule"]
            if donor["execution"].get("local_async") != old.get("local_async"):
                continue
            try_add(
                dict(base, execution=donor["execution"], links=donor["links"]),
                "crossover",
            )
    for _ in range(48):
        extra = rng.randint(0, 2 * views)
        slots = rng.randint(1, depth) if rng.random() < 0.4 else rng.randint(1, min(depth, 4))
        d = layout(
            extra,
            slots,
            rng.choice([True, False]),
            rng.choice([True, False]),
            rng.choice(["cuda", "pdl"]),
            last_use=rng.random() < 0.5,
            flat=rng.random() < 0.75,
            short=rng.random() < 0.8,
            bounded=rng.random() < 0.75,
            late=rng.random() < 0.25,
        )
        # Same FP32 association, alternative issue lanes in the last domain.
        if rng.random() < 0.3:
            group = d["groups"][-1]
            width = 1 + max(w for i, w in group)
            divisor = rng.choice([2, 4])
            for op in group:
                op[1] %= max(1, width // divisor)
        if restart and rng.random() < 0.5:
            base = folded(graph, costs, 0, affine=rng.choice([True, False]))[0]
            free = dict(d, groups=[base, *d["groups"][1:]])
            try_add(redistribute(costs, free, rng), "redistribute")
        try_add(d, "explore")
    chosen = {}

    def take(k):
        chosen[k] = pool.pop(k)

    for k in list(pool):
        if len(chosen) >= count - 1:
            break
        if pool[k]["origin"] == "seed":
            take(k)
    if parents:
        # Retain at least one independent trial even on a winning streak.
        # Give previously untried proposal families priority over known ones.
        budget = count - (max(2, count // 2) if restart else 1)
        priority = strategies(history, seen)
        by_family = {}
        for k in sorted(pool, key=lambda k: pool[k]["rank"]):
            by_family.setdefault(pool[k]["origin"], k)
        for family in sorted(by_family, key=lambda name: -priority.get(name, math.inf)):
            if len(chosen) >= budget:
                break
            take(by_family[family])
    while len(chosen) < count and pool:
        visited = [v["schedule"] for v in [*seen.values(), *chosen.values()]]

        def novelty(k, visited=visited):
            return min((distance(pool[k]["schedule"], p) for p in visited), default=0)

        ranked = sorted(pool, key=lambda k: pool[k]["rank"])
        # A restart can bypass the estimate completely.
        candidates = ranked if restart else ranked[: max(4, len(ranked) // 3)]
        take(max(candidates, key=novelty))
    return chosen, restart
