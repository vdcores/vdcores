"""Propose interacting edits from paired observations on the same instruction graph."""

from dataclasses import dataclass, field
from math import isfinite, log2
from statistics import median

from inst_evolve import digest

from .exchange import components

ABSENT = object()


def validate(trials, backend, checkpoint):
    """Reject incompatible or incomplete replays before allocating a decoder."""
    if trials["backend"] != backend or trials["checkpoint"] != checkpoint:
        raise ValueError("Incompatible paired trials")
    pairs = trials["paired"]
    if not pairs or pairs.keys() != trials["arms"].keys() or not trials["rows"]:
        raise ValueError("Incomplete paired trials")
    labels = pairs.keys() | {"incumbent"}
    for key, record in pairs.items():
        if record["parent"] not in labels - {key}:
            raise ValueError("Missing independent control")
    for row in trials["rows"].values():
        for k in labels:
            samples = row["samples"][k]
            if (
                not row["exact_logits"][k]
                or row["matching_tokens"][k] != trials["steps"]
                or not samples
                or len(samples) != trials["repeats"]
                or not all(isfinite(x) and x > 0 for x in samples)
                or median(samples) != row["median_ms"][k]
            ):
                raise ValueError(f"Invalid measurement for {k}")


def pairs(trials, points):
    """Rank by paired gain after discounting scatter. Never add timings to predict a win."""
    source = {"incumbent": trials["parent"], **trials["arms"]}
    # Weight evidence from similar lengths. Give each requested length a vote.
    rows = trials["rows"]
    near = [rows[min(rows, key=lambda n: abs(log2(int(n) / max(p, 1))))] for p in points]
    for key, report in sorted(trials["paired"].items()):
        ref = report["parent"]
        ratios = []
        for row in near:
            if not all(row["exact_logits"][item] for item in (key, ref)):
                raise ValueError("Unqualified trial")
            ratios.append([x / y for x, y in zip(row["samples"][key], row["samples"][ref], strict=True)])
        samples = [median(column) for column in zip(*ratios, strict=True)]
        center = median(samples)
        scatter = median(abs(x - center) for x in samples)
        gain = abs(1 - center) - scatter
        if gain > 0:
            left, right = (ref, key) if center < 1 else (key, ref)
            # A fast fix for an expensive configuration need not be
            # competitive with the starting point as a whole.
            baseline = median(r["median_ms"][right] / r["median_ms"]["incumbent"] for r in near)
            yield gain, source[left], source[right], baseline < 1


def changes(a, b):
    return {
        key: b.get(key, ABSENT) for key in a.keys() | b.keys() if a.get(key, ABSENT) != b.get(key, ABSENT)
    }


def coordinates(config):
    """Different launches can share an owner but need incompatible register limits."""
    if "registers" not in config:
        return config
    result = config.copy()
    limits = result.pop("registers")
    result.update({("registers", p): v for p, v in limits.items()})
    return result


def patch_config(config, diff):
    revised = revise(coordinates(config), diff)
    limits = {k[1]: revised.pop(k) for k in list(revised) if isinstance(k, tuple)}
    if limits:
        revised["registers"] = limits
    return revised


def revise(old, diff):
    new = old.copy()
    for k, v in diff.items():
        if v is ABSENT:
            new.pop(k, None)
        else:
            new[k] = v
    return new


@dataclass
class Edit:
    weight: float
    fields: dict
    replace: dict
    scope: frozenset
    options: dict = field(default_factory=dict)

    def apply(self, plan):
        new = revise(plan["flow"], self.replace)
        for pc, delta in self.fields.items():
            new[pc] = patch_config(new[pc], delta)
        return dict(revise(plan, self.options), flow=new)

    def compatible(self, other):
        # Recutting an extent conflicts with any edit of its members.
        # Within unchanged ownership, independent fields may be combined.
        if not self.options.keys().isdisjoint(other.options):
            return False
        if self.scope.isdisjoint(other.scope):
            return True
        if self.replace or other.replace:
            return False
        return all(
            self.fields[k].keys().isdisjoint(other.fields[k])
            for k in self.fields.keys() & other.fields.keys()
        )


def edits(calls, plan, source, trials, points):
    """Close assignment changes on either side of a cut; smaller edits retain unrelated fields."""
    current = plan["flow"]
    live = components(calls, current)
    if live.keys() != components(source, {}).keys():
        return
    for gain, before, after, better in pairs(trials, points):
        # Retarget private score/reduction placements as a single edit.
        # Keep the measured CTA width, grid and scratch scope together.
        delta = changes(before, after)
        if delta and plan.get("index_lanes"):
            limit = max(512, plan.get("direct_groups", 0))
            local = {"rank_prefix", "rank_warp"}
            counts = {"mask_columns", "mask_pairs", "mask_tiles", "mask_vote", "rank_reuse"}
            layout = {"index_lanes", "index_rows", "index_threads", "index_tiles", "hist_tiles", "index_read"}
            for keys, first, last in (
                (counts, limit, None),
                (layout, 512, None),
                (local | {"mask_tiles", "index_tiles"}, 512, limit),
            ):
                # A direct selection transfer needs live local work. Mere
                # grid changes keep their original publication constraint.
                if last is not None and not delta.keys() & local:
                    continue
                if delta.keys() <= keys and any(
                    n // 4 > first and (last is None or n // 4 <= last) for n in points
                ):
                    patch = {k: v for k, v in delta.items() if plan.get(k, ABSENT) != v}
                    if patch and all(plan.get(k, ABSENT) == before.get(k, ABSENT) for k in patch):
                        yield Edit(gain, {}, {}, frozenset(), patch)
        if delta.keys() - {"flow"}:
            continue
        a, b = before["flow"], after["flow"]
        roots = changes(a, b)
        if not roots:
            continue
        # Different prefixes can bind unrelated ranges differently. Require
        # matching operand ranges only at this edit, not on the entire graph.
        target = components(source, b)
        initial = components(source, a)
        touched = set()
        pending = list(map(int, roots))
        while pending:
            pc = pending.pop()
            if pc in touched:
                continue
            touched.add(pc)
            for owner in (live, initial, target):
                for part in owner[pc]:
                    pending.extend(part)
        if {part for pc in touched for part in live[pc]} != {part for pc in touched for part in target[pc]}:
            continue
        edits = {}
        for k in sorted(roots):
            src, dst, here = a.get(k, {}), b.get(k, {}), current.get(k, {})

            def ownership(conf):
                return conf.get("link"), conf.get("length", 1), conf.get("packet", False)

            if not src or not here or ownership(src) != ownership(dst) or ownership(src) != ownership(here):
                break
            src, dst, here = map(coordinates, (src, dst, here))
            delta = changes(src, dst)
            # Transfer a field only when its measured starting value
            # still applies. A third value is a different experiment.
            if all(here.get(f, ABSENT) == src.get(f, ABSENT) for f in delta):
                edits[k] = delta
        else:
            if edits:
                yield Edit(gain, edits, {}, frozenset(edits))
        # The complete measured layout is an alternative even when a
        # field-level transfer would cross an incompatible collective.
        if not better:
            continue
        all_keys = frozenset(str(pc) for pc in touched)
        replacement = {k: b.get(k, ABSENT) for k in all_keys if current.get(k) != b.get(k)}
        if replacement:
            yield Edit(gain, {}, replacement, all_keys)


def focus(calls, old, proposal, profile):
    """Untie repeated occurrences on a restart. Keep each ownership change atomic."""
    a, b = old["flow"], proposal["flow"]
    maps = (components(calls, a), components(calls, b))
    costs = [row["cost"] for row in profile["rows"].values()]
    pending = set(map(int, changes(a, b)))
    groups = []
    while pending:
        extent = set()
        todo = [min(pending)]
        while todo:
            pc = todo.pop()
            if pc in extent:
                continue
            extent.add(pc)
            for owner in maps:
                for part in owner[pc]:
                    todo.extend(part)
        pending -= extent
        # CUPTI charges compound calls to their first PC. Durations guide
        # exploration only, since overlapping calls can double-count time.
        weight = median(sum(row.get(str(pc), 0) for pc in extent) for row in costs)
        groups.append((weight, extent))
    if len(groups) < 2:
        return proposal
    groups.sort(key=lambda pair: -pair[0])
    chosen = {str(pc) for _, extent in groups[: len(groups) // 2] for pc in extent}
    return dict(proposal, flow=revise(a, {k: b.get(k, ABSENT) for k in chosen}))


def focus_loads(calls, old, proposal, profile):
    """On restart, untie identical issuers that feed different physical load shapes."""
    original, trial = old["flow"], proposal["flow"]
    targets = {c.first: c for c in calls}
    groups = {}
    for pc, new in changes(original, trial).items():
        prev = original.get(pc, {})
        if new is ABSENT or prev.get("link") != new.get("link"):
            continue
        hint = new.get("hint") or prev.get("hint")
        if not hint or hint["pc"] not in targets:
            continue
        dst = targets[hint["pc"]]
        if not dst.operands:
            continue
        target = str(dst.first)
        signature = (tuple(dst.operands[0].shape), bool(original.get(target, {}).get("packet")))
        groups.setdefault(signature, []).append((pc, target))
    if len(groups) < 2:
        return

    def weight(sites):
        return median(
            sum(row["cost"].get(src, 0) + row["cost"].get(dst, 0) for src, dst in sites)
            for row in profile["rows"].values()
        )

    for sites in sorted(groups.values(), key=weight, reverse=True):
        yield dict(old, flow={**original, **{k: trial[k] for k, _ in sites}})


def propose(calls, state, sources, points, budget):
    """Keep standalone and jointly compatible edits. Rescore real replays in round_trip."""
    if budget <= 0:
        return {}
    old = state["best"]
    unique = {}
    for source, trials in sources:
        for move in edits(calls, old, source, trials, points):
            key = digest(move.apply(old))[:16]
            if key not in unique or unique[key].weight < move.weight:
                unique[key] = move
    ranked = sorted(unique.values(), key=lambda m: -m.weight)
    seen = set(state["seen"])
    batch = {}
    for start in ranked:
        selected = [start]
        plan = start.apply(old)
        for candidate in ranked:
            if candidate is not start and all(candidate.compatible(used) for used in selected):
                selected.append(candidate)
                plan = candidate.apply(plan)
        moves = [("paired-join", plan), ("paired", start.apply(old))]
        if "isolate_from" in state:
            profile = state["profiles"][-1]
            moves.insert(0, ("paired-focus", focus(calls, old, plan, profile)))
            # Leave capacity for the full measured layout and other search operators.
            for item in focus_loads(calls, old, plan, profile):
                if digest(item)[:16] not in seen:
                    moves.insert(0, ("paired-shape", item))
                    break
        for kind, x in moves:
            key = digest(x)[:16]
            if key not in seen:
                batch[key] = (kind, x)
                seen.add(key)
                if len(batch) >= budget:
                    return batch
    return batch
