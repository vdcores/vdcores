"""Bounded proposal and selection for a circular sequence of decode instructions."""

import json
from pathlib import Path
from random import Random
from statistics import mean

from inst_evolve import digest

ACTIONS = json.loads(Path(__file__).with_name("inst-cycle-approaches.json").read_text())


def effects(report):
    """Compare normalized times so separated calibration arms remain comparable."""
    scores = {name: score for score, _, name in trials(report)}
    result = {}
    for family, action in ACTIONS.items():
        costs = {
            key: scores[key] / scores[control] - 1
            for key, control in action.get("pairs", [])
            if key in scores and control in scores
        }
        if costs:
            result[family] = dict(incremental=costs, mean=mean(costs.values()))
    return result


def move(source, route="cta", size=1024, **kw):
    return dict(moves=[dict(source=source, bytes=size * 1024, route=route, **kw)])


def place(key, **kw):
    return dict(placement={key: kw})


def ratio(rows, name):
    return mean(row["median_ms"][name] / row["median_ms"]["incumbent"] for row in rows.values())


def trials(report):
    return sorted(
        (
            (ratio(h["measurements"], name), arm, name)
            for h in report["history"]
            for name, arm in h["arms"].items()
        ),
        key=lambda x: x[0],
    )


def calibrate(index, sms):
    dense = [k for k, v in index.items() if v["kind"] == "dense"]
    target = max(dense, key=lambda k: index[k]["bytes"])
    head = dense[-1]
    shapes = sorted(dense, key=lambda k: index[k]["bytes"] * len(index[k]["ids"]), reverse=True)
    big = shapes[0]
    yield {
        "resident": place(target, residency="resident", worker_ctas=sms),
        "ranked": place(target, residency="ranked", worker_ctas=sms),
        "retire_cta": move(head, tail=True, phase="before_reduce"),
        "retire_sm": move(head, "sm", tail=True, phase="before_reduce"),
        "sample_cta": move("argmax"),
        "sample_sm": move("argmax", "sm"),
    }
    yield {
        "atomic_or_pdl": dict(token_link="pdl"),
        "cuda": dict(token_link="cuda"),
        "shards": dict(sampler=2048),
        "cta": move(big),
        "sm": move(big, "sm"),
        "sm_tail": move(big, "even", phase="before_reduce", tail=True, warp=1),
    }
    yield {
        "scan_cta": move("phase0"),
        "merge_cta": move("phase1"),
        "interleave": place(big, tile_stripes=8),
        "compact": place(big, compact_partials=True),
        "unroll": place(big, unroll_k=True),
        "packet": place(big, order="stream"),
    }

    # Hold the number of instructions and the volume per issuer constant.
    short = min((k for k in dense if index[k]["splits"] == 1), key=lambda k: index[k]["tiles"])
    batch = {}
    for method in ("cta", "sm"):
        for i, key in enumerate([big, head]):
            batch[f"cap{i}_{method}"] = move(key, method, workers=64, phase="before_reduce", tail=True)
    for mode in ("resident", "ranked"):
        batch[mode + "_early"] = dict(
            **place(short, residency=mode, worker_ctas=sms, prefetch="none"), **move(short, workers=64)
        )
    yield batch
    # Probe the critical transitions into high-volume consumers. Each
    # changes delivery without changing packed operands or FP association.
    batch = {}
    for i, key in enumerate(shapes[:2]):
        for method in ("register", "bulk_cta"):
            batch[f"deliver{i}_{method}"] = place(key, link="pdl", prefetch=method)
        batch[f"delivery_control{i}"] = (
            place(key, link="cuda") if index[key]["acquire"] else place(key, link="pdl")
        )
    yield batch
    batch = {}
    for i, key in enumerate(dense[:2]):
        batch[f"compact{i}"] = place(key, compact_partials=True)
        batch[f"order{i}"] = place(key, order="stream")
    batch["early_input"] = (
        place(dense[0], norm_delivery="warp_registers")
        if index[dense[0]]["norm"]
        else place(dense[0], link="pdl", prefetch="register")
    )
    batch["early_output"] = (
        place(dense[1], prefetch="register") if index[dense[1]]["acquire"] else place(dense[1], unroll_k=True)
    )
    yield batch

    # Retest snapshot assignment with multiple co-resident CTAs. Distinguish
    # a placement effect from independent motion across a replay boundary.
    batch = {}
    for mode in ("ranked_shared", "resident_shared"):
        for hint in (False, True):
            arm = place(head, residency=mode, worker_ctas=sms * 2)
            if hint:
                arm.update(move(head, workers=64, tail=True, phase="before_reduce"))
            batch[mode + ("_hint" if hint else "")] = arm
    for route in ("cta", "sm"):
        batch["future_" + route] = move("argmax", route, workers=64, size=4096, chunk=65536)
    yield batch


def combine(a, b):
    """Cross over at a port, retaining only one issuer per source."""
    result = {**a, **b}
    if "placement" in a and "placement" in b:
        result["placement"] = {**a["placement"], **b["placement"]}
    if "moves" in a and "moves" in b:
        result["moves"] = list({m["source"]: m for m in a["moves"] + b["moves"]}.values())
    return result


def propose(report, width, seed):
    index = report["sites"]
    ranked = trials(report)
    seen = {digest(arm) for _, arm, _ in ranked}
    batch = {}
    controls = list(calibrate(index, report["sms"]))
    calibrated = sum(map(len, controls))
    adaptive = len(ranked) - calibrated
    for block in controls:
        new = {k: arm for k, arm in block.items() if digest(arm) not in seen}
        if new:
            return dict(list(new.items())[:width])
    # Exploit a successful cut by changing lookahead and adjoining
    # measured improvements on disjoint ports. After the first six new
    # candidates, probe nonblocking claims. Reserve matched pairs across
    # the replay boundary for a larger budget (24+ adaptive trials).
    leaders = []
    for score, arm, _ in ranked:
        if score >= 1:
            break
        if arm.get("moves") and any("moves" in a for a in leaders):
            continue
        if any(set(arm.get("placement", {})) & set(a.get("placement", {})) for a in leaders):
            continue
        leaders.append(arm)
        if len(leaders) >= 3:
            break
    if leaders and adaptive < 6:
        best = leaders[0]
        for i, other in enumerate(leaders[1:]):
            joined = combine(best, other)
            if digest(joined) not in seen:
                batch["join" + str(i)] = joined
            best = joined
        source = next(
            (
                a["moves"][0]["source"]
                for _, a, _ in ranked
                if a.get("moves") and a["moves"][0]["source"].startswith("phase")
            ),
            None,
        )
        if source:
            for size in [2048, 4096, 512, 6144]:
                m = move(source, size=size)
                if digest(m) not in seen:
                    batch["expand" + str(size)] = m
        if len(batch) >= width:
            return dict(list(batch.items())[:width])
        seen.update(digest(b) for b in batch.values())
    head = next(reversed(report["critical_us"]))
    if adaptive >= 6:
        for mode in ("claim_id", "claim"):
            for hint in (False, True):
                arm = place(head, residency=mode, worker_ctas=report["sms"] * 2)
                if hint:
                    arm.update(move(head, workers=64, tail=True, phase="before_reduce"))
                if digest(arm) not in seen:
                    batch[mode + ("_hint" if hint else "")] = arm
        if len(batch) >= width:
            return dict(list(batch.items())[:width])
    if adaptive >= 24:
        # Match the first packet addresses on the two sides of the replay
        # cut. One packet contains 96 16-byte vectors per compute warp.
        first = next(iter(report["critical_us"]))
        chunk = index[first]["warps"] * 96 * 16
        for mode in ("resident", "ranked", "claim"):
            count = min(index[first]["tiles"], report["sms"] * (2 if mode == "claim" else 1))
            endpoint = dict(residency=mode, worker_ctas=count)
            for hint in (False, True):
                arm = dict(placement={head: endpoint, first: dict(endpoint, occurrence=0)})
                if hint:
                    arm.update(move(head, size=count * chunk // 1024, chunk=chunk, phase="before_reduce"))
                if digest(arm) not in seen:
                    batch["pair_" + mode + ("_hint" if hint else "")] = arm
        if len(batch) >= width:
            return dict(list(batch.items())[:width])
    rng = Random(seed)
    weights = report["critical_us"]
    resources = report["history"][-1]["profiles"]["incumbent"]["resources"]
    dense = list(weights)
    # Sample for leverage, but leave a path back to every site. Favor
    # work with room for another resident CTA for weight staging.
    pressure = [weights[k] * (1 + 0.1 * resources[k]["active_cta_bound_per_sm"]) for k in dense]
    pool = [arm for _, arm, _ in ranked[: max(3, len(ranked) // 6)]]
    learned = effects(report)
    # After the paired controls, direct most proposals to the cheaper
    # route. Preserve a minority of alternative issuers and fresh starts.
    routes = ["cta", "cta", "sm", "even", "odd"]
    if adaptive >= 30 and "routing" in learned:
        preferred = "sm" if learned["routing"]["mean"] < 0 else "cta"
        routes.extend([preferred] * 6)
        # Reprobe a losing placement only as an exploration. Keep
        # winners eligible for crossover with new issuer placements.
        specialists = [
            (s, a) for s, a, _ in ranked if any("residency" in opt for opt in a.get("placement", {}).values())
        ]
        if specialists and (specialists[0][0] < 1 or rng.random() < 0.1):
            pool.append(specialists[0][1])
    for attempt in range(width * 64):
        key = rng.choices(dense, weights=pressure)[0] if rng.random() < 0.7 else rng.choice(dense)
        d = index[key]
        ops = [
            dict(compact_partials=True),
            dict(tile_stripes=rng.choice([2, 4, 8, 16])),
            dict(order=rng.choice(["stream", "packet_first", "preload"])),
            dict(unroll_k=True),
            dict(depth=rng.choice([4, 8, 12, 16])),
        ]
        if d["acquire"]:
            ops.extend([dict(prefetch=v) for v in ["none", "register", "bulk_cta", "l2_full"]])
            if d["packets"] // d["splits"] <= 2:
                ops.append(dict(prefetch="register_all"))
        if d["trigger"]:
            ops.extend(dict(release_at=v) for v in ["input_ready", "before_reduce"])
        pick = rng.random()
        if adaptive >= 30 and pick < 0.13:
            scorable = [a["moves"][0] for _, a, _ in ranked if a.get("moves")]
            m = rng.choice(scorable[:4])
            # Perturb lookahead and granularity without changing a data edge.
            mutation = dict(
                moves=[dict(m, chunk=rng.choice([4096, 8192, 32768, 65536]), distance=rng.choice([1, 1, 2]))]
            )
        elif pick < 0.2:
            mutation = combine(*rng.sample(pool, 2))
        elif pick < 0.5:
            source = rng.choice([key, "argmax", dense[-1]])
            opts = dict(workers=rng.choice([16, 32, 64]), distance=rng.choice([1, 1, 2]))
            if source != "argmax":
                opts.update(
                    warp=rng.randrange(index[source]["warps"]),
                    tail=rng.choice([True, False]),
                    phase=rng.choice(["entry", "before_reduce"]),
                )
            mutation = move(source, rng.choice(routes), rng.choice([256, 512, 1024, 2048, 4096]), **opts)
        elif pick < 0.6:
            mutation = dict(sampler=rng.choice([512, 2048, 4096, 8192]))
        else:
            mutation = place(key, **rng.choice(ops))
        # Preserve independent restarts on every epoch, even after a long plateau.
        arm = combine(rng.choice(pool), mutation) if attempt % 3 else mutation
        h = digest(arm)
        if h not in seen:
            seen.add(h)
            batch["cycle_" + h[:10]] = arm
            if len(batch) == width:
                break
    return batch


def select(report, arms, rows):
    """Require a gain across lengths and cap the worst observed regression."""
    scores = {}
    for key in arms:
        ratios = [r["median_ms"][key] / r["median_ms"]["incumbent"] for r in rows.values()]
        scores[key] = dict(mean=mean(ratios), worst=max(ratios), wins=sum(r < 1 for r in ratios))
    eligible = [
        k for k, s in scores.items() if s["mean"] < 0.998 and s["worst"] <= 1.01 and s["wins"] * 2 > len(rows)
    ]
    name = min(eligible, key=lambda k: scores[k]["mean"], default="incumbent")
    policy = report["control"]
    if name in arms:
        policy = dict(policy, cycle_schedule=arms[name])
    return dict(policy=policy, name=name, scores=scores, epochs=len(report["history"]))
