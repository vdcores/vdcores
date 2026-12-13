"""Build alternative owners of the warp-instruction DAG, independently of the incumbent."""

from collections import defaultdict
from dataclasses import dataclass
from math import ceil

from inst_evolve import digest

from . import exchange, flow, replica, retime, tiles
from .explore import skeleton
from .runtime import index_stage


@dataclass(frozen=True)
class Cut:
    kind: str
    assignments: dict
    score: float


def footprint(c):
    return c.grid, c.threads, c.n, c.flags, len(c.operands)


def sites(model, raw, sms):
    """Enumerate adjacent intervals over the split ABI. Include partial owner overlaps.

    Geometry and fan-in determine the cost order. Named adapters prove
    legality before the scheduler sees a candidate. A raw range need not
    have been a macro, or even have been contiguous in the incumbent.
    """
    edges = {(e["producer"], e["consumer"]) for e in model.actions["edges"]}
    groups = defaultdict(list)

    def add(kind, i, group, conf, score):
        key = kind, tuple(map(footprint, group)), digest(conf)
        rows = groups[key]
        if not rows or rows[-1][1] <= i:
            rows.append((i, i + len(group), conf, score))

    for i, a in enumerate(raw):
        if not a.operands or not a.threads or index_stage(a):
            continue
        # Rebuild small multi-owner reductions under the same SSA.
        tri = raw[i : i + 3]
        if replica.continuation(model, tri):
            for scope, n in (("cta", 1), ("cluster", 4), ("arrival", 4)):
                cfg = retime.finish(
                    dict(link="replica", offset=0, advance=True, early=False),
                    16,
                    n,
                    scope,
                    15,
                    True,
                )
                add(scope, i, tri, cfg, 1)
        pair = raw[i : i + 2]
        if len(pair) == 2 and tiles.accesses(pair):
            if all(c.name in flow.natives() for c in pair):
                for q in (0, 1):
                    cfg = dict(link="tile", length=2)
                    if q:
                        cfg.update(blocks=sms * 2, queues={"0": q}, stripes=4)
                    add(
                        "ticket+tile" if q else "tile",
                        i,
                        pair,
                        cfg,
                        min(1, sms / pair[1].grid),
                    )
        # The physical grid can have fewer CTAs than the work. Each
        # phase is joined before dependent work. The cooperative launch
        # limits a spinning barrier to the actual resident grid.
        if a.name not in flow.natives():
            continue
        pcs = set(a.instructions())
        for j in range(i + 1, min(i + 16, len(raw))):
            b = raw[j]
            if (
                not b.operands
                or b.name not in flow.natives()
                or index_stage(b)
                or b.threads % 32
            ):
                break
            uses = tuple(b.instructions())
            linked = any((u, v) in edges for u in pcs for v in uses)
            pcs.update(uses)
            if not linked:
                continue
            group = raw[i : j + 1]
            width = max(c.threads for c in group)
            jobs = max(c.grid for c in group)
            # Prefer underfilled waves and avoid paying a grid barrier
            # repeatedly when all individual launches already saturate.
            slack = sum(max(0, 1 - c.grid / sms) for c in group)
            score = (1 + slack) / (len(group) * width / 256 + jobs / sms)
            base = dict(length=len(group), blocks=min(jobs, 4 * sms))
            for link in ("grid", "atomic"):
                add(link, i, group, dict(base, link=link), score)
            if len(group) == 2:
                add(
                    "last",
                    i,
                    group,
                    dict(link="last", length=2),
                    score * min(1, 4 / b.grid),
                )
            queues = {str(k): 1 for k, c in enumerate(group) if c.grid > sms}
            if queues:
                add(
                    "striped",
                    i,
                    group,
                    dict(base, link="atomic", queues=queues, stripes=4, waves=1),
                    score,
                )
            # Combine multiple loads in a warp with a later compute,
            # without moving any activation across the acquire.
            variant = flow.packet(model, b, 1)
            if variant and variant[0][2] and not variant[1] % 8:
                parts = variant[0][2]
                if parts <= 8:
                    conf = dict(
                        base,
                        link="grid",
                        fragments={str(j - i): dict(warps=8, issue=0)},
                    )
                    add("register", i, group, conf, score)
    for (kind, _, _), rows in groups.items():
        yield Cut(
            kind,
            {str(raw[i].first): cfg for i, _, cfg, _ in rows},
            sum(s for *_, s in rows),
        )


def recut(calls, old, changes):
    """Invalidate every intersecting owner. Unclaimed jobs lower separately."""
    owners = exchange.components(calls, old)
    at = {str(c.first): i for i, c in enumerate(calls)}
    new = dict(old)
    claimed = set()
    for pc, cfg in changes.items():
        start = at[pc]
        n = cfg.get("length", 1)
        if start + n > len(calls) or n < 1:
            raise ValueError("Incomplete interval")
        for c in calls[start : start + n]:
            if c.first in claimed:
                raise ValueError("Overlapping edits")
            claimed.add(c.first)
            for part in owners[c.first]:
                new.pop(str(part[0]), None)
    new.update(changes)
    # PDL requires the packet consumer/issuer at the adjacent cut.
    for pc, cfg in list(new.items()):
        link = cfg.get("link")
        if (
            link == "carry"
            and cfg.get("signal")
            and not new.get(str(calls[at[pc] + 1].first), {}).get("packet")
        ):
            new[pc] = dict(cfg, signal=False)
        if (
            link in ("history", "replica")
            and cfg.get("early")
            and not new.get(str(calls[at[pc] - 1].first), {}).get("packet")
        ):
            new[pc] = dict(cfg, early=False, advance=False)
    return new


def edits(model, options, sms, rng):
    """Score repeated compatible ranges, also sampling individual occurrences."""
    # The private score/argmax/advance subgraph has its own split and
    # last-arrival alternatives. Keep its operands available for either.
    raw = skeleton(model, options)[:-3]
    old = options["flow"]
    pools = defaultdict(list)
    for cut in sites(model, raw, sms):
        pools[cut.kind].append(cut)
    for kind, cuts in pools.items():
        # Retain exploration outside the highest scoring footprint.
        cuts.sort(key=lambda c: -c.score)
        subset = cuts[:1] + rng.sample(cuts[1:], min(4, len(cuts) - 1))
        for j, cut in enumerate(subset):
            changes = cut.assignments
            if j % 2 and len(changes) > 1:
                changes = {
                    k: changes[k]
                    for k in rng.sample(list(changes), ceil(len(changes) / 4))
                }
            yield kind, dict(options, flow=recut(raw, old, changes))
    # Move disjoint slices of a single producer independently of its
    # other outputs. Dependency layers can assign different CTA widths.
    for _, layout in exchange.frontiers(model, raw, old, sms, rng):
        changes = {
            k: v
            for k, v in layout.items()
            if v.get("link") == "ready" and v != old.get(k)
        }
        if changes:
            yield "ready", dict(options, flow=recut(raw, old, changes))
    # Also allow complete separation at any formerly shared boundary.
    spans = defaultdict(list)
    for c in raw:
        cfg = old.get(str(c.first), {})
        if cfg.get("length", 1) > 1:
            spans[footprint(c), cfg["length"]].append(c)
    for group in spans.values():
        cfg = {
            str(c.first): dict(link="none")
            for c in rng.sample(group, min(4, len(group)))
        }
        layout = recut(raw, old, cfg)
        for pc in cfg:
            del layout[pc]
        yield "split", dict(options, flow=layout)
