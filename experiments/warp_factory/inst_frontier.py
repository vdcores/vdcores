"""Generate alternative warp placements without looking at instruction names."""

from collections import Counter
from dataclasses import replace
from math import ceil, sqrt

from inst_mapping import compile_mapping
from inst_schedule import arrange, estimate, partition


def diagnose(sample, hw):
    """Use measured activity and compiled footprints. Occupancy is an upper bound."""
    result = {}
    for call in sample["kernels"]:
        pressure = Counter()
        for a in call["launches"]:
            warps = ceil(a["threads"] / 32)
            active = max(1, hw.device.resident(warps, a["registers"], a["shared"]))
            wave = hw.device.sms * active
            fill = ((a["blocks"] - 1) % wave + 1) / wave
            pressure.update(
                dict(
                    idle=1 - fill,
                    reg=a["registers"] / 255,
                    local=int(a["local"] > 0),
                    occupancy=warps * active / hw.device.warps,
                    smem=a["shared"] / hw.device.shared,
                )
            )
        pcs = call["pcs"]
        for pc in pcs:
            result[pc] = dict(
                exposed=call["exposed"] / len(pcs),
                overlap=1 - call["exposed"] / call["ns"],
                **{k: v / len(call["launches"]) for k, v in pressure.items()},
            )
    return result


def assess(tile, plan, hw, actual=()):
    stages = plan.get("stages", 0)
    copies = plan.get("copies", 1)
    costs = [
        replace(v, async_bytes=512) if stages and e.address else v
        for e, v in zip(tile.expressions, tile.costs, strict=True)
    ]
    mapping = compile_mapping(tile.graph, plan)
    stats = estimate(tile.graph, costs, plan, hw, tile.tiles, copies, actual)
    total = 0
    for s, macro in zip(stats, mapping["macros"], strict=True):
        workers = {w for i, w in macro["ops"] if tile.expressions[i].address}
        rows = max(tile.expressions[i].extent for i, _ in macro["ops"])
        if not actual:
            s["shared"] += 512 * stages * len(workers) * copies
            if s["shared"] > 48 * 1024:
                raise ValueError("Shared memory overcommit")
            if plan.get("mode") == "resident":
                s["shared"] += 120 * 1024
            s["resident"] = hw.device.resident(s["warps"], s["registers"], s["shared"])
            if not s["resident"]:
                raise ValueError("Zero residency")
        active = s["resident"]
        blocks = ceil(rows / copies) * macro.get("ranks", 1)
        wave = min(blocks, active * hw.device.sms, plan.get("workers", blocks))
        s["occupancy"] = active * s["warps"] / hw.device.warps
        s["tail"] = ((blocks - 1) % wave + 1) / wave
        s["rows"] = rows
        s["workers"] = wave
        s["handoffs"] = len(macro["sync"]) + len(macro.get("remote_sync", ()))
        work = s["ns"] - hw.global_ns
        cost = (
            work
            * ceil(blocks / wave)
            / ceil(s["blocks"] / max(1, hw.device.sms * active))
        )
        total += (
            hw.global_ns
            + cost
            + sum(s["waits"].values()) / (hw.mhz * 0.001 * max(1, wave))
        )
    # Cross-grid stores must reach device memory even on PDL edges.
    spill = mapping["stride"] * tile.tiles
    if spill > 80 * 1024**2:
        raise ValueError("Spill too large")
    total += 2 * spill / (hw.device.bandwidth * hw.mhz * 0.001 * hw.device.sms)
    return dict(
        ns=round(total),
        spill=spill,
        grids=stats,
        edges=dict(Counter(e["transport"] for e in mapping["edges"])),
    )


def layouts(
    tile,
    observed,
    hw,
    rng,
    *,
    mode="direct",
    fabric=None,
    split=None,
    async_copy=False,
    attempts=8,
    restart=False,
    warps=None,
):
    """Explore physical ownership, serialization, staging and parallelism jointly.

    Modes provide diversification quotas. Within each quota the same DAG
    can use any legal warp, including entirely overlapping assignments.
    """
    width = max(v.width for v in tile.graph)
    limits = max(width, min(32, len(tile.graph)))
    seen = set()
    for attempt in range(attempts):
        w = warps or (
            width
            if not attempt and not fabric
            else rng.randint(width, min(limits, 8 if not restart else 32))
        )
        ranks = rng.choice((2, 2, 4)) if fabric else 1
        order, cta = arrange(
            tile.graph,
            tile.costs,
            hw,
            warps=w,
            ranks=ranks,
            pressure=rng.choice((0, 0.1, 0.5, 1, 3)) if attempt else 1,
            seed=rng.getrandbits(31),
            jitter=rng.random() * (0.5 if restart else 0.1),
            spread=rng.choice((0, 0.1, 0.5, 1)) if attempt else 0,
        )
        cuts = ()
        if split and len(order) > 1:
            # Include arbitrary crossings as well as low-volume cuts.
            def volume(pos, order=order):
                live = {i for i, _ in order[:pos]}
                return sum(
                    tile.graph[u].size
                    for u in {
                        u
                        for j, _ in order[pos:]
                        for u in tile.graph[j].inputs
                        if u in live
                    }
                )

            options = rng.sample(
                range(1, len(order)), min(len(order) - 1, 1 if restart else 8)
            )
            cuts = (min(options, key=volume),)
        plan = partition(
            tile.graph,
            order,
            cta,
            cuts,
            split or rng.choice(("cuda", "pdl")),
            fabric or "cluster",
        )
        if fabric and not max(plan["ctas"]):
            continue
        count = max(a + tile.graph[i].width for i, a in order)
        slots = min(32 // count, max(1, ceil(tile.tiles / hw.device.sms)))
        copies = rng.randint(1, slots) if attempt else min(slots, 2)
        plan.update(mode=mode, copies=copies, barrier=rng.choice(("block", "named")))
        if mode != "direct":
            jobs = ceil(tile.tiles / copies)
            cap = hw.device.sms * (1 if mode == "resident" else rng.randint(1, 4))
            plan.update(workers=min(cap, jobs))
            if mode in ("queue", "hybrid"):
                plan["queues"] = rng.randint(1, min(plan["workers"], 16))
        if async_copy:
            if not any(e.address for e in tile.expressions):
                return
            plan["stages"] = rng.randint(1, 8)
        if observed["reg"] > 0.20 and rng.random() < 0.45:
            plan["cap"] = rng.randint(6, 16) * 8
        identity = str(plan)
        if identity in seen:
            continue
        seen.add(identity)
        try:
            info = assess(tile, plan, hw)
        except ValueError:
            continue
        yield plan, info


def priority(signal, novelty):
    """Reserve exploration for exposed work, tail waves and allocation pressure."""
    return (
        (signal["exposed"] + 10)
        * (
            1
            + signal["idle"]
            + signal["reg"]
            + signal["local"]
            + signal["smem"]
            + 0.5 * (1 - signal["occupancy"])
        )
        / sqrt(1 + novelty)
    )


def finalists(screen, candidates, count, rounds):
    """Always confirm the fastest and independently protect structural niches."""
    from statistics import geometric_mean

    def rank(k):
        return geometric_mean(
            v["median_ms"][k] / v["median_ms"]["incumbent"] for v in screen.values()
        )

    keys = sorted(
        (k for k in next(iter(screen.values()))["samples"] if k != "incumbent"),
        key=rank,
    )
    by_group = {}
    for k in keys:
        by_group.setdefault(candidates[k]["family"], k)
    if not keys:
        return []
    taken = keys[:1]
    visits = Counter(
        row["plans"][k]["family"] for row in rounds for k in row["finalists"]
    )
    visits[candidates[keys[0]]["family"]] += 1
    while len(taken) < min(count, len(keys)):
        available = [k for k in by_group.values() if k not in taken]
        if not available:
            available = [k for k in keys if k not in taken]
        k = min(available, key=lambda k: (visits[candidates[k]["family"]], rank(k)))
        taken.append(k)
        visits[candidates[k]["family"]] += 1
    return taken
