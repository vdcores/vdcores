"""Profile-guided alternatives for partition, warp assignment and edge lowering.

The CUDA adapters provide legality and operand footprints. The ranking and
search use the tile DAG, observed critical work, resource limits and replay
times. Every alternative is a delta on an incumbent, never a frozen deck.
"""

from collections import defaultdict
from dataclasses import dataclass
from random import Random
from statistics import mean

from inst_evolve import digest

from .flow import natives, packet
from .placement import widths
from .ready import split
from .runtime import compile_graph
from .tiles import accesses


@dataclass
class Move:
    kind: str
    cost: float
    patch: dict
    flow: dict
    pcs: set

    def apply(self, options):
        original = {pc: conf for pc, conf in options.get("flow", {}).items() if pc not in self.pcs}
        return {**options, **self.patch, "flow": {**original, **self.flow}}


def skeleton(m, options):
    return compile_graph(m, {k: v for k, v in options.items() if k != "flow"})


def choices(m, options, profile):
    """Generate moves over repeated operand shapes. Ranges can cross cuts."""
    calls = skeleton(m, options)

    def signature(c):
        return (
            tuple(m.actions["instructions"][pc]["op"] for pc in c.instructions()),
            c.n,
            c.s,
            c.grid,
            c.threads,
        )

    groups = defaultdict(list)
    for i, c in enumerate(calls):
        if c.name in natives():
            groups[signature(c)].append(i)
    costs = {
        str(c.first): mean(r["cost"].get(str(c.first), 0.0) for r in profile["rows"].values()) for c in calls
    }
    placements = {str(c.first): i for i, c in enumerate(calls)}
    existing = options.get("flow", {})

    def occupied(pc, conf):
        start = placements[pc]
        return {str(c.first) for c in calls[start : start + conf.get("length", 1)]}

    domains = {pc: occupied(pc, cfg) for pc, cfg in existing.items()}

    def change(kind, assignments, patch=None):
        pcs = set()
        for pc, cfg in assignments.items():
            pcs.update(occupied(pc, cfg))
        pcs.update(pc for pc, d in domains.items() if pcs & d)
        return Move(kind, sum(costs[p] for p in pcs), patch or {}, assignments, pcs)

    def field(kind, patch, weight):
        return Move(kind, weight, patch, {}, set())

    sms = profile["sms"]
    for ids in groups.values():
        start = ids[0]
        c = calls[start]

        def make(kind, conf, at=ids):
            return change(kind, {str(calls[i].first): conf for i in at})

        if str(c.first) in existing:
            yield Move(
                "restore",
                sum(costs[str(calls[i].first)] for i in ids),
                {},
                {},
                {str(calls[i].first) for i in ids},
            )
        if c.name in ("dispatch", "route"):
            yield make("reduction", dict(redux=["0"]))
        # Candidate boundaries follow intersections of producer and reader
        # ranges. Reject a mismatched tail rather than extrapolating shapes.
        subset = [i for i in ids if accesses(calls[i : i + 2])]
        if subset:
            for width in (32, 128) if calls[subset[0] + 1].name == "combine" else (32,):
                yield make("arrival", dict(link="tile", length=2, width=width), subset)
            for q, stripes in ((1, 1), (4, 8)):
                yield make(
                    "ticket+arrival",
                    dict(link="tile", length=2, queues={"0": q}, blocks=3 * sms, stripes=stripes),
                    subset,
                )
        if c.name == "combine" and c.s:
            direct = [i for i in ids if calls[i + 1].name in ("rms", "rms_stage")]
            if direct:
                yield make("register", dict(link="register", length=2), direct)
        if not c.operands or c.threads % 32:
            continue
        form = packet(m, c, 1)
        if form:
            res = profile["resources"].get(f"{c.name}/{c.threads}")
            if not res:
                res = m.lib.resources[f"{c.name}/{c.threads}"]
            (cols, _, parts), jobs = form
            live = c.operands[0].nbytes
            if cols == 2048 and c.n % 16 == 0 and live >= 1 << 28:
                for w in (4, 8, 2):
                    yield make("lossless", dict(packet=True, warps=w))
            if parts and jobs % parts == 0:
                compute = max(4, parts)
                for load, offset, depth in (
                    (compute, compute, 1),
                    (1, compute, 1),
                    (compute, 0, 1),
                    (2, compute // 2, 2),
                ):
                    if jobs % (compute * depth) or cols * compute * depth * 2 > 47104:
                        continue
                    move = make(
                        "staging",
                        dict(
                            link="stage", compute=compute, load=load, offset=offset, slots=depth, rounds=depth
                        ),
                    )
                    # Staging gains headroom when a short grid has spare
                    # warp slots. Large grids pay in lost occupancy.
                    available = sms * res["active"]
                    move.cost *= min(1, available / c.grid) * (2 if offset == compute else 1)
                    yield move
            if not parts:
                for streams in (1, 2, 4):
                    yield make("warp", dict(fragments={"0": dict(warps=8, streams=streams)}))
            # An independent packet may cross any number of program cuts.
            for distance, route in ((1, "cta"), (2, "sm"), (5, "cta"), (9, "cta")):
                pending = {}
                for i in ids:
                    source = calls[i - distance]
                    if source.name in natives() and source.threads >= 32 and source.operands:
                        pending[str(source.first)] = dict(
                            hint=dict(
                                pc=calls[i].first, issuers=sms, packet=16384, bytes=8388608, route=route
                            )
                        )
                if pending:
                    yield change("movement", pending)
            if jobs % 32 == 0 and c.operands[0].shape[1] == 2048:
                key = f"{c.n}x2048"
                for width in widths(c.n, res["registers"], res["shared"], sms):
                    yield field(
                        "width",
                        dict(tile_warps={**options.get("tile_warps", {}), key: width}),
                        sum(costs[str(calls[i].first)] for i in ids),
                    )
        # Adjacent ranges are only an input window. A member can be
        # subdivided, move to a different launch and share another warp team.
        if form and form[0][2] == 1:
            for n in (2, 3, 4):
                try:
                    _, pieces = split(m, calls[start : start + n])
                except ValueError:
                    break
                if len(pieces) <= n:
                    continue
                compatible = [
                    i
                    for i in ids
                    if all(
                        signature(x) == signature(y)
                        for x, y in zip(calls[start : start + n], calls[i : i + n], strict=True)
                    )
                ]
                for slack, w in ((1, 2), (0, 2), (1, 8)):
                    yield make(
                        "partition",
                        dict(link="ready", length=n, slack=slack, warps=w, integer=True),
                        compatible,
                    )
        if 64 <= c.grid <= 4096 and c.threads >= 32:
            for q, stripes in ((1, 1), (4, 8)):
                yield make("ticket", dict(queues={"0": q}, stripes=stripes, blocks=sms * 2))
        # Extend backwards over a low-parallelism reduction if the two
        # consumers support independent packet loads.
        if form and form[0][2] > 1 and 0 < start < len(calls) - 1:
            spans = [
                i - 1
                for i in ids
                if i
                and calls[i - 1].grid <= 8
                and calls[i - 1].threads == 256
                and calls[i - 1].name in natives()
                and i + 1 < len(calls)
                and packet(m, calls[i + 1], 4)
                and not packet(m, calls[i + 1], 4)[0][2]
            ]
            if spans:
                for link in ("grid", "atomic"):
                    for depth in (0, 2):
                        yield make(
                            link,
                            dict(
                                length=3,
                                link=link,
                                blocks=c.grid,
                                fragments={
                                    "1": dict(issue=max(0, 1 - depth), warps=8),
                                    "2": dict(issue=2 - depth, warps=8, streams=4),
                                },
                            ),
                            spans,
                        )
                    yield make(
                        link + "+ticket",
                        dict(length=3, link=link, blocks=c.grid, queues={"1": 1, "2": 2}, stripes=4),
                        spans,
                    )
    # Only the tile adapter changes above. These global choices change
    # live ranges and placement resources while keeping the SSA ports.
    if m.capacity > 2051:
        score = sum(costs[str(c.first)] for c in calls if c.name.startswith(("index", "select", "histogram")))
        for lanes, workers, hist in (
            (4, 32, 132),
            (4, 8, 64),
            (4, 2, 0),
            (8, 2, 0),
            (8, 8, 132),
            (16, 4, 32),
            (32, 1, 0),
        ):
            for limit in (0, 8192):
                yield field(
                    "split",
                    dict(index_lanes=lanes, index_tiles=workers * 132, hist_tiles=hist, direct_groups=limit),
                    score,
                )
    for key, alternatives in dict(
        gu=(4, 8, 16),
        dn=(1, 2, 4),
        pv_window=(32, 64, 128),
        score_ctas=(16, 32, 64),
        state=(2, 4, 8, 16),
        out_warps=(4, 8, 16),
        up_warps=(4, 8, 16),
    ).items():
        for v in alternatives:
            yield field("geometry", {key: v}, 80)
    for toggle in (
        "gamma_from_out",
        "gamma_from_mix",
        "pv_pdl",
        "stage_out",
        "preload_state",
        "early_gate",
        "preload_dn",
        "stage_in",
    ):
        yield field("pdl", {toggle: not options.get(toggle)}, 60)


def propose(m, state, profile, width, seed):
    rng = Random(seed)
    choices_by_kind = defaultdict(list)
    best = state["best"]
    seen = set(state["seen"])
    for move in choices(m, best, profile):
        candidate = move.apply(best)
        key = digest(candidate)[:16]
        if key in seen:
            continue
        seen.add(key)
        choices_by_kind[move.kind].append((move, candidate))
    # Retain per-family signed timings across restarts. Reduce priority
    # for a costly runtime choice, without eliminating that family.
    observations = defaultdict(list)
    for record in state["rounds"]:
        for key, (kind, _) in record["candidates"].items():
            sample = [
                row["median_ms"][key] / row["median_ms"]["incumbent"]
                for row in record.get("screen", {}).values()
                if key in row["median_ms"]
            ]
            if sample:
                observations[kind].append(mean(sample))

    def priority(kind):
        history = observations[kind]
        visits = state["visits"].get(kind, 0)
        # Add one extra turn to the revisit interval after a >1% loss.
        penalty = min(3, round(100 * max(0, mean(history) - 1))) if history else 0
        return visits + penalty

    kinds = sorted(choices_by_kind, key=lambda k: (priority(k), -max(c.cost for c, _ in choices_by_kind[k])))
    batch = {}
    for kind in kinds:
        candidates = choices_by_kind[kind]
        candidates.sort(key=lambda pair: -pair[0].cost)
        move, options = candidates[0] if rng.random() < 0.65 else rng.choice(candidates)
        batch[digest(options)[:16]] = (kind, options)
        if len(batch) >= width:
            break
    return batch


def join(best, parents):
    """Combine independent wins. Later conflicting genes are discarded."""
    child = dict(best)
    flow = dict(best.get("flow", {}))
    used = set()
    for arm in parents:
        for k, v in arm.items():
            if k != "flow" and best.get(k) != v and k not in used:
                child[k] = v
                used.add(k)
        delta = {
            k
            for k in set(best.get("flow", {})) | set(arm["flow"])
            if best.get("flow", {}).get(k) != arm["flow"].get(k)
        }
        if delta & used:
            continue
        for pc in delta:
            if pc in arm["flow"]:
                flow[pc] = arm["flow"][pc]
            else:
                flow.pop(pc, None)
        used |= delta
    child["flow"] = flow
    return child


def prepare(m, batch, state):
    from .cuda import InfeasiblePlacement
    from .flow import build, compose

    generation = set()
    valid = {}
    for key, (kind, options) in batch.items():
        state["seen"].append(key)
        state["visits"][kind] = state["visits"].get(kind, 0) + 1
        try:
            compose(m, {k: v for k, v in options.items() if k != "flow"}, options["flow"], generation)
        except (ValueError, KeyError) as e:
            state["rejected"][key] = str(e)
            continue
        valid[key] = options
    build(generation)
    for key, opt in list(valid.items()):
        try:
            compile_graph(m, opt)
        except InfeasiblePlacement as e:
            state["rejected"][key] = str(e)
            del valid[key]
    return valid


def round_trip(m, state, points, args):
    from .converge import confirmed, ratio
    from .observe import observe
    from .tune import evaluate

    i = len(state["rounds"])
    seed = args.seed + 1009 * i
    old = state["best"]
    if not state["profiles"] or state["profiles"][-1]["policy"] != old:
        # Store costs by SSA program counter, independent of launch names.
        trace = observe(m, old, points=points, repeats=3, snapshots=points)
        state["profiles"].append(trace)
    batch = propose(m, state, state["profiles"][-1], args.width, seed)
    pool = prepare(m, batch, state)
    if not pool:
        state["stale"] += 1
        state["rounds"].append(dict(candidates={}))
        return
    screen = evaluate(m, pool, points, args.steps, args.repeats, seed, True, control=old)
    ranked = sorted(pool, key=lambda k: ratio(screen, k))
    finalists = {k: pool[k] for k in ranked[:2]}
    # Include a combination of small improvements and a non-greedy
    # crossover even when neither parent individually won confirmation.
    winners = [pool[k] for k in ranked if ratio(screen, k) < 1]
    extra = {}
    rng = Random(seed + 1)
    for parents in (winners[:5], rng.sample(list(pool.values()), min(len(pool), 3))):
        if len(parents) < 2:
            continue
        options = join(old, parents)
        key = digest(options)[:16]
        if key not in state["seen"]:
            batch[key] = extra[key] = ("crossover", options)
    finalists.update(prepare(m, extra, state))
    check = evaluate(m, finalists, points, args.steps * 2, args.confirm, seed + 2807, True, control=old)
    winner = min(
        (k for k in finalists if confirmed(check, k, args.gain)), key=lambda k: ratio(check, k), default=None
    )
    state["rounds"].append(
        dict(
            profile=len(state["profiles"]) - 1,
            candidates=batch,
            screen=screen,
            confirmation=check,
            promotion=winner,
        )
    )
    if winner:
        state["stale"] = 0
        state["best"] = finalists[winner]
    else:
        state["stale"] += 1
    print("decision", i, batch[winner][0] if winner else "hold", winner, "stale", state["stale"], flush=True)
