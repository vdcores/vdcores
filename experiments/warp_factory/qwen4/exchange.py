"""Repartition anonymous warp ranges, and exchange connected placements across inputs."""

from collections import defaultdict
from statistics import mean

from inst_evolve import digest

from .ready import layers, split


def components(calls, flow):
    """Index a placement by the actions it owns, including noncontiguous writes."""
    owner = {}
    i = 0
    while i < len(calls):
        desc = flow.get(str(calls[i].first), {})
        end = i + desc.get("length", 1)
        if not i < end <= len(calls):
            raise ValueError("Invalid placement length")
        span = tuple(tuple(c.instructions()) for c in calls[i:end])
        for part in span:
            for pc in part:
                if pc in owner:
                    raise ValueError("Overlapping instruction assignments")
                owner[pc] = span
        i = end
    return owner


def exchanges(calls, old, other, new):
    """Find common cuts without using operation labels or original kernel IDs.

    Close the changed range over both sets of assignments. A consumer folded
    by one plan but split off by the other must move with its entire region.
    The destination still has to expose the operand interfaces the donor uses.
    """
    a, b = components(calls, old), components(other, new)
    if a.keys() != b.keys():
        raise ValueError("Need identical warp instruction sets")
    indices = {c.first: c for c in calls}
    pending = set(a)
    groups = defaultdict(set)
    while pending:
        todo = [min(pending)]
        pcs = set()
        while todo:
            pc = todo.pop()
            if pc in pcs:
                continue
            pcs.add(pc)
            for mapping in (a, b):
                for part in mapping[pc]:
                    todo.extend(part)
        pending.difference_update(pcs)
        left = {part for pc in pcs for part in a[pc]}
        right = {part for pc in pcs for part in b[pc]}
        if left != right:
            continue
        roots = sorted(part[0] for part in left)
        if all(old.get(str(k)) == new.get(str(k)) for k in roots):
            continue

        # Share a choice over repeated shapes. Normalize absolute hint targets.
        def shape(flow, k):
            layout = flow.get(str(k), {})
            if "hint" in layout:
                h = layout["hint"]
                layout = dict(layout, hint=dict(h, pc=h["pc"] - k))
            return layout

        signature = [
            (indices[k].n, indices[k].grid, indices[k].threads, shape(old, k), shape(new, k)) for k in roots
        ]
        groups[digest(signature)].update(map(str, roots))
    return list(groups.values())


def transplant(old, new, groups):
    flow = old["flow"].copy()
    for group in groups:
        for pc in sorted(group):
            if pc in new["flow"]:
                flow[pc] = new["flow"][pc]
            else:
                flow.pop(pc, None)
    return dict(old, flow=flow)


def isolate(old, donors):
    """Borrow one global placement decision while fixing every local assignment."""
    for new in donors:
        for key in sorted((old.keys() | new.keys()) - {"flow"}):
            if old.get(key) == new.get(key):
                continue
            edited = old.copy()
            if key in new:
                edited[key] = new[key]
            else:
                edited.pop(key)
            yield key, edited


def frontiers(model, calls, flow, sms, rng):
    """Expand each admissible interval and recut its jobs on storage hazards.

    A single compound instruction can expose several independent ranges.
    Within a candidate, launch widths vary independently by ready set.
    """
    owners = components(calls, flow)
    shapes = defaultdict(list)
    for i, c in enumerate(calls):
        if c.first not in model.regions_by_pc:
            continue
        for j in range(i + 1, len(calls) + 1):
            window = calls[i:j]
            if window[-1].first not in model.regions_by_pc:
                break
            try:
                _, pieces = split(model, window)
            except ValueError:
                break
            if len(pieces) <= 1:
                continue
            groups = layers(pieces)
            if not any(len(g) > 1 for g in groups) and len(groups) == len(window):
                continue
            # Keep only non-overlapping occurrences of each range pattern.
            signature = (len(window), tuple(tuple((t.cost, t.begin, t.end) for t in g) for g in groups))
            spans = shapes[signature]
            if not spans or spans[-1][1] <= i:
                spans.append((i, j, pieces))
    for spans in shapes.values():
        slack = rng.choice((0, 0.5, 1))
        groups = layers(spans[0][2], slack)
        widths = {}
        for l, g in enumerate(groups):
            jobs = sum(t.end - t.begin for t in g)
            # Target one to four concurrent CTAs per SM at the first wave.
            target = sms * rng.choice((1, 2, 3, 4))
            widths[str(l)] = min(16, max(1, round(jobs / target)))
        replaced = set()
        changes = {}
        reverse = bool(rng.getrandbits(1))
        for i, j, _ in spans:
            for c in calls[i:j]:
                replaced.update(str(part[0]) for part in owners[c.first])
            changes[str(calls[i].first)] = dict(
                link="ready", length=j - i, widths=widths, slack=slack, reverse=reverse, integer=True
            )
        yield replaced, {**{pc: v for pc, v in flow.items() if pc not in replaced}, **changes}


def propose(model, state, profile, donors, budget, rng):
    from .explore import skeleton

    old = state["best"]
    calls = skeleton(model, old)
    costs = {
        str(c.first): mean(r["cost"].get(str(c.first), 0) for r in profile["rows"].values()) for c in calls
    }
    pools = defaultdict(list)
    seen = set(state["seen"])
    batch = {}
    if state.get("isolate_from") is not None:
        # After a plateau, undo confounding between global edge switches
        # and the many local layout changes carried by a whole-region move.
        # A missing key restores the compiler default.
        for name, edited in isolate(old, donors):
            key = digest(edited)[:16]
            if key not in seen:
                seen.add(key)
                batch[key] = ("isolate/" + name, edited)
                if len(batch) == budget:
                    return batch

    def add(kind, plan, ids):
        key = digest(plan)[:16]
        if key not in seen:
            seen.add(key)
            pools[kind].append((sum(costs[pc] for pc in sorted(ids)), key, plan))

    for other in donors:
        if old == other:
            continue
        groups = exchanges(calls, old["flow"], skeleton(model, other), other["flow"])
        add("region", other, costs)
        if not groups:
            continue
        for subset in (groups, rng.sample(groups, (len(groups) + 1) // 2)):
            add("exchange_many", transplant(old, other, subset), set.union(*subset))
        for g in groups:
            add("exchange", transplant(old, other, [g]), g)
    for roots, flow in frontiers(model, calls, old["flow"], profile["sms"], rng):
        add("frontier", dict(old, flow=flow), roots)
    for items in pools.values():
        items.sort(key=lambda item: item[0])
    while len(batch) < budget and any(pools.values()):
        for kind, items in pools.items():
            if items and len(batch) < budget:
                _, key, value = items.pop()
                batch[key] = (kind, value)
    return batch
