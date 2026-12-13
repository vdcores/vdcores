"""Profile-guided alternatives for partition, warp assignment and edge lowering.

The CUDA adapters provide legality and operand footprints. The ranking and
search use the tile DAG, observed critical work, resource limits and replay
times. Every alternative is a delta on an incumbent, never a frozen deck.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain, product
from random import Random
from statistics import mean

from inst_evolve import digest

from . import (
    axes,
    movement,
    registers,
    replica,
    retime,
    span,
    stripe,
    teams,
    tiling,
    traffic,
)
from .flow import natives, packet
from .packets import choose_band
from .placement import widths
from .ready import split
from .runtime import DOMAIN, compile_graph, index_stage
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


def rebind(m, options, calls, costs, sms):
    """Expose noncontiguous operands even from a completely split import.

    The native ABI carries the extra branch as a secondary instruction
    range and the final injection as extra ports. Request those bindings
    before selecting the actual warp assignments. Retain an old placement
    only if its entire ordered footprint survives the new bindings.
    """
    from .exchange import components

    ports = dict(
        dispatch=True,
        interleave=True,
        shared_first=False,
        gu=max(4, options.get("gu", 4)),
        fold_combine=True,
    )
    patch = {k: v for k, v in ports.items() if options.get(k, False) != v}
    if not patch:
        return
    rebound = skeleton(m, {**options, **patch})
    indices = {c.first: i for i, c in enumerate(rebound)}
    old = options.get("flow", {})
    owners = components(calls, old)
    removed = set()
    for root in old:
        before = owners[int(root)]
        i = indices.get(int(root))
        if i is None or tuple(tuple(c.instructions()) for c in rebound[i : i + len(before)]) != before:
            removed.add(root)
    sites = defaultdict(list)
    for i in range(len(rebound) - 1):
        pair = rebound[i : i + 2]
        link = span.form(m, pair)
        if link:
            sites[link].append(pair)
        if stripe.cut(m, rebound[i : i + 4]):
            sites["stripe"].append(rebound[i : i + 4])
    for link, pairs in sites.items():
        touched = {pc for pair in pairs for c in pair for pc in c.instructions()}
        erase = removed | {str(owners[pc][0][0]) for pc in touched}
        weight = sum(costs.get(str(c.first), 0) for c in calls if touched.intersection(c.instructions()))
        layouts = stripe.layouts if link == "stripe" else span.layouts
        for layout in layouts(link, sms):
            yield Move(link, weight, patch, {str(group[0].first): layout for group in pairs}, erase)


def memory_moves(flow, info, costs):
    """Retune a read and its live register budget at emitted grid granularity.

    Two uses of the same read port at the same CTA width may have very
    different grids. Split those decisions using the compiled launch
    groups. A multi-launch owner keeps its other register limits.
    """

    def price(group):
        return sum(costs.get(pc, 0) for _, pc in group["sites"])

    for group in sorted(info.values(), key=price, reverse=True):
        active = group.get("active")
        if not active:
            continue
        subset = {owner: flow[owner] for owner, _ in group["sites"]}
        # Price both sides of the current allocation boundary. The compiler
        # can select fewer registers than requested. Recheck actual residency.
        full = 65536 // (group["threads"] * active) // 8 * 8
        caps = [v for v in (full, full + 8) if 24 <= v <= registers.ceiling(group)]
        for field, _, _, changed in traffic.proposals(subset):
            if field == "all":
                continue
            yield changed
            sites = [pair for pair in group["sites"] if pair[0] in changed]
            for cap in caps:
                yield registers.bind(changed, [(dict(group, sites=sites), cap)])


def trip_grids(options, live, sms):
    """Cross grid width with the lifetime of a read shared by consecutive tiles.

    Halving either axis doubles the reuse opportunity per worker. Price
    both decompositions of that worker count and a fixed-grid control.
    """
    lanes = options["index_lanes"]
    rows = options.get("index_rows", 1)
    threads, blocks = options.get("index_threads", 128), options.get("index_tiles", 4224)
    if live * lanes <= rows * sms * min(DOMAIN["index_threads"]):
        return
    widths = DOMAIN["index_threads"]
    grids = DOMAIN["index_tiles"]
    aim = threads * blocks / 2
    sizes = sorted(
        product(widths, grids),
        key=lambda p: (abs(p[0] * p[1] - aim), abs(p[0] - threads) / threads + abs(p[1] - blocks) / blocks),
    )
    base = (threads, blocks)
    preferred = [p for p in sizes if p[0] == threads or p[1] == blocks][:2]
    order = list(dict.fromkeys([*preferred, base, *sizes]))
    # Keep the total issue width and packet shape separate. The query
    # must have a second use to pay for extending its live range.
    for mode in ("stream_hold", "hold", "stream", "default"):
        for t, b in order:
            if live * lanes <= rows * t * b and mode.endswith("hold"):
                continue
            yield dict(index_read=mode, index_threads=t, index_tiles=b)


def private_grids(sms, resident):
    """Explore CTA-private accumulation around one wave at the observed occupancy."""
    widths = DOMAIN["index_threads"]
    # Shared bins add barriers and consume SM storage. Allow smaller
    # grids to amortize publication and larger grids to expose more work.
    for threads, blocks in sorted(
        product(widths, DOMAIN["index_tiles"]),
        key=lambda p: (abs(p[0] * p[1] / sms - resident), abs(p[0] - 256)),
    ):
        yield dict(index_threads=threads, index_tiles=blocks, hist_tiles="cta")


def rank_moves(options, lower, upper, sms):
    """Retile the ordered scan and the preceding producers on the same score range."""
    limit = options.get("direct_groups", 0)
    # Local counting, including the identity of the final writer, is
    # independent of the number of CTAs needed above the dispatch limit.
    batches = [n for n in DOMAIN["mask_tiles"] if n]
    if lower <= limit:
        # At most two live stripes can be scanned by a single warp.
        warps = (False, True) if lower <= 1024 else (False,)
        grids = sorted(DOMAIN["index_tiles"], key=lambda n: abs(n - sms))
        for prefix, warp in product((True, False), warps):
            patch = dict(rank_prefix=prefix, rank_warp=warp)
            yield patch
            for batch in sorted(batches, key=lambda n: abs(512 / n - sms)):
                yield dict(patch, mask_tiles=batch)
                yield dict(patch, mask_tiles=batch, index_tiles=grids[0])
    if upper > limit:
        for reuse, vote in product((True, False), repeat=2):
            yield dict(rank_reuse=reuse, mask_vote=vote)
            for batch in sorted(batches, key=lambda n: abs(upper / (512 * n) - sms)):
                yield dict(rank_reuse=reuse, mask_vote=vote, mask_tiles=batch)


def binding_groups(calls, flow):
    """Group by the actual packets of an owner. Preserve its layout and connections."""
    groups = defaultdict(dict)
    i = 0
    while i < len(calls):
        c = calls[i]
        root = str(c.first)
        spec = flow.get(root, {})
        extent = spec.get("length", 1)
        if not 0 < extent <= len(calls) - i:
            raise ValueError("Invalid binding extent")
        packets = calls[i : i + extent]
        i += extent
        if spec.get("link") == "ready":
            # A ready set creates independent packets after partitioning.
            continue
        if not spec:
            if index_stage(c):
                spec = {"link": "indexed"}
            elif c.name not in natives() or not c.operands or c.threads % 32:
                continue
        shape = tuple((len(p.operands), p.n, p.s, p.flags, p.threads, p.grid) for p in packets)
        groups[index_stage(c), shape][root] = spec
    return groups


def binding_moves(calls, flow, costs):
    """Test joint placement, single launch families and return to runtime dispatch."""
    groups = binding_groups(calls, flow)
    active = [g for g in groups.values() if any(costs[k] for k in g)]
    if not active:
        return
    active.sort(key=lambda g: -sum(costs[k] for k in g))
    if len(active) > 1:
        active.insert(0, {pc: cfg for g in active for pc, cfg in g.items()})
    scalar = ["flags", "n", "s"]
    for fields in (scalar, ["s"], ["flags"], ["flags", "s"], ["n"], ["n", "s"], ["flags", "n"]):
        for group in active:
            delta = {k: dict(v, bind=fields) for k, v in group.items() if v.get("bind") != fields}
            if delta:
                yield delta
    for group in active:
        unbind = {k: {f: x for f, x in v.items() if f != "bind"} for k, v in group.items() if "bind" in v}
        if unbind:
            yield unbind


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
    for edits in binding_moves(calls, existing, costs):
        yield change("bind", edits)
    yield from rebind(m, options, calls, costs, sms)
    for _, _, _, layout in traffic.proposals(existing):
        yield change("cache", layout)
    for layout in movement.proposals(m, calls, existing, costs):
        kind = "write-team" if "writers" in next(iter(layout.values())) else "movement"
        yield change(kind, layout)
    for layout in tiling.issuer_plans(m, calls, sms):
        yield change("issue", layout)
    for kind, changes, patch in tiling.proposals(m, calls, sms, max(map(int, profile["rows"]))):
        yield change(kind, changes, patch)
    for kind, changes in axes.proposals(m, calls, existing, sms):
        yield change(kind, changes)
    # New assignments are built from the split ports even when the incumbent
    # owns a non-contiguous branch or has already fused several launches.
    replicas = defaultdict(list)
    for i, c in enumerate(calls):
        if stripe.rank_cut(m, calls[i : i + 6]):
            replicas["ranks"].append(i)
        if replica.private(m, calls[i : i + 2]):
            replicas["replica"].append(i)
        if replica.contract(m, c):
            replicas["contract"].append(i)
    # A private or already shared layout can be retiled in place. From
    # split ports, build the entire reader range and its internal teams
    # together instead of requiring a prior promotion of that partition.
    columns = next(tiling.columns(sms))
    readers = {}
    for i in replicas.get("ranks", ()):
        pc = str(calls[i].first)
        cfg = existing.get(pc, {})
        readers[pc] = cfg if cfg.get("link") == "ranks" and cfg.get("columns") else columns
    for layout in teams.proposals(readers, costs):
        yield change("teams", layout)
    for kind, indices in replicas.items():
        configs = stripe.placements(True, sms) if kind == "ranks" else replica.layouts(kind, sms)
        for cfg in configs:
            yield change(kind, {str(calls[i].first): cfg for i in indices})
    fields = defaultdict(list)
    for first, end, plan in replica.frontiers(m, calls):
        geometry = tuple(tuple(replica.ports(m, calls[first + j])[3:] for j in layer) for layer in plan)
        fields[geometry].append((first, end))
    for sites in fields.values():
        for warps in (1, 2, 4, 8, 16, 32):
            for reverse in (False, True):
                for early in (True, False):
                    layout = {}
                    for i, end in sites:
                        cfg = existing.get(str(calls[i].first), {})
                        layout[str(calls[i].first)] = dict(
                            link="frontier",
                            length=end - i,
                            warps=warps,
                            reverse=reverse,
                            early=early,
                            band=cfg.get("band", 108),
                        )
                    yield change("parallel", layout)
    # A register axis is independent of the source grid and CTA shape.
    starts = defaultdict(list)
    for i, c in enumerate(calls):
        axis = "stripe" if stripe.cut(m, calls[i : i + 4]) else stripe.form(m, c)
        if axis:
            starts[axis].append(i)
    active = {}
    for edge, plan in retime.continuations(m, calls, existing, sms):
        yield change("finish-" + edge, plan)
    if options.get("flow"):
        compiled = compile_graph(m, options)
        slots = registers.groups(m, calls, existing, compiled)
        for edits in retime.issues(existing, slots, compiled, costs):
            yield change("announce", edits)
        for layout in memory_moves(existing, slots, costs):
            yield change("memory", layout)
        for layout in registers.proposals(existing, slots, sms, costs):
            yield change("registers", layout)
        for call in compiled:
            active[call.first] = (
                profile.get("resources", {}).get(f"{call.name}/{call.threads}", {}).get("active", 0)
            )
    # Carry a work set across dispatch policies. A joint move can
    # replace an existing two-stage cut without a slower split parent.
    for axis, eligible in starts.items():
        c = calls[eligible[0]]
        configs = list(stripe.layouts(axis, sms, active.get(c.first, 0), c.threads // 32))
        for conf in configs:
            yield change(axis, {str(calls[i].first): conf for i in eligible})
        if axis == "stripe":
            for cfg in stripe.placements(False, sms):
                yield change("rebuild", {str(calls[i].first): cfg for i in eligible})
        chosen = existing.get(str(c.first), {})
        base = chosen if chosen.get("link") == axis else configs[0]
        if axis in ("stripe", "reuse"):
            for conf in stripe.dispatch(base, sms):
                kind = axis + ("-queue" if conf.get("lanes") else "-cyclic")
                yield change(kind, {str(calls[i].first): conf for i in eligible})
        if axis == "reuse":
            pairs = [i for i in eligible if stripe.form(m, calls[i + 1]) == "retain"]
            if pairs:
                for cfg in configs[:16]:
                    for fold in stripe.layouts("retain", sms):
                        yield change(
                            "reuse-retain",
                            {str(calls[i + k].first): v for i in pairs for k, v in enumerate((cfg, fold))},
                        )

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
        # Ordered scalar folds have a serial accumulator and an independent
        # stream of operand issues. Width controls register lifetime. Use the
        # same group and width with both kinds of accumulator edge.
        if c.name in ("window32", "window64", "window128"):
            for warps in (4, 2, 8, 6, 3, 5, 12, 16):
                for terms in (64, 32, 128):
                    if warps * terms > 1024:
                        continue
                    for convert, broadcast in (
                        (True, False),
                        (False, False),
                        (True, True),
                    ):
                        if convert and not broadcast and terms == 128:
                            continue
                        for atomic in (False, True):
                            yield make(
                                "carry_signal" if atomic else "carry",
                                dict(
                                    link="carry",
                                    warps=warps,
                                    terms=terms,
                                    convert=convert,
                                    broadcast=broadcast,
                                    atomic=atomic,
                                ),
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
                    dict(
                        link="tile",
                        length=2,
                        queues={"0": q},
                        blocks=3 * sms,
                        stripes=stripes,
                    ),
                    subset,
                )
        # Match SSA/port footprints independently of the source thread
        # map. Each legal fold owns a full nested reduction or uses the
        # arrival and queue alternatives above.
        for extent in (1, 2):
            link = span.form(m, calls[start : start + extent])
            if not link or (link == "history") != (extent == 1):
                continue
            valid = [i for i in ids if span.form(m, calls[i : i + extent]) == link]
            for conf in span.layouts(link, sms):
                if link == "history" and conf["early"]:
                    eligible = [
                        i for i in valid if i and existing.get(str(calls[i - 1].first), {}).get("packet")
                    ]
                    if eligible:
                        yield make("issue", conf, eligible)
                else:
                    yield make(link, conf, valid)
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
            if cols == 2048 and not c.n % 16:
                # Account for any copies that are already live. A single
                # cached format per operand limits auxiliary storage.
                key = str(c.first)
                if not hasattr(m, "bands"):
                    m.bands = {}
                if key not in m.bands:
                    m.bands[key] = choose_band([calls[i].operands[0] for i in ids])
                info = m.bands[key]
                profile.setdefault("bands", {})[key] = info
                band = (
                    existing.get(key, {}).get("band", 108)
                    if existing.get(key, {}).get("packet")
                    else info["band"]
                )
                fraction = info["escaped"] / info["words"]
                # Predicted bytes include the side stream. Each independent
                # raw record occupies 16 bytes and its compressed payload 12.
                if fraction < 0.25 and parts == 2 and c.s == 2 and len(c.operands) >= 5:
                    for early in (True, False):
                        for w in (8, 4, 2, 16):
                            for mask in (1, 3, 2):
                                yield make(
                                    "operand",
                                    dict(packet=True, warps=w, band=band, early=early, residual=mask),
                                )
                if fraction < 0.25:
                    for w in (2, 4, 8, 16, 1, 6, 12):
                        if w % parts or jobs % w:
                            continue
                        for early in (True, False) if c.flags & 1 else (False,):
                            conf = dict(packet=True, warps=w)
                            if band != 108:
                                conf["band"] = band
                            if early:
                                conf["early"] = True
                            move = make("lossless", conf)
                            # Rank unscheduled compressed traffic ahead of
                            # retiling a packet stream that already exists.
                            move.cost *= (0.25 - fraction) * (
                                0.02 if existing.get(key, {}).get("packet") else 1
                            )
                            yield move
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
                            link="stage",
                            compute=compute,
                            load=load,
                            offset=offset,
                            slots=depth,
                            rounds=depth,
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
                                pc=calls[i].first,
                                issuers=sms,
                                packet=16384,
                                bytes=8388608,
                                route=route,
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
                for waves in (1, 2, 4):
                    if c.grid > waves * sms * 2:
                        yield make(
                            "tail_ticket",
                            dict(
                                queues={"0": q},
                                stripes=stripes,
                                blocks=sms * 2,
                                waves=waves,
                            ),
                        )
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
                        dict(
                            length=3,
                            link=link,
                            blocks=c.grid,
                            queues={"1": 1, "2": 2},
                            stripes=4,
                        ),
                        spans,
                    )
    # Only the tile adapter changes above. These global choices change
    # live ranges and placement resources while keeping the SSA ports.
    if m.capacity > 2051:
        score = sum(
            costs[str(c.first)] for c in calls if c.name.startswith(("index", "select", "histogram"))
        )
        # Derive arrival pressure from the number of live tiles. A single
        # CTA owns the direct case, while the longer path bids for enough
        # workers to cover the device before adding a second wave.
        live = max(int(n) for n in profile["rows"]) // 4
        if live > 512 and options.get("index_lanes"):
            tiles = (live + 511) // 512
            low = max(513, min(map(int, profile["rows"])) // 4)
            for edit in rank_moves(options, low, live, sms):
                if any(options.get(k, False) != v for k, v in edit.items()):
                    yield field("refine", edit, score)
            for edit in trip_grids(options, live, sms):
                yield field("trips", edit, score)
            for read in DOMAIN["index_read"]:
                if read != options.get("index_read", "default"):
                    yield field("read", dict(index_read=read), score)
            # Score ownership is independent of publication and scan shape.
            # Start with enough live warps for one device wave. Keep the
            # other shapes available after a stall or a changed partition.
            if getattr(m, "reverse_index", False):
                for rows, lanes, threads in product((2, 4, 1), (8, 16, 4, 32), DOMAIN["index_threads"]):
                    yield field(
                        "reuse-query", dict(index_rows=rows, index_lanes=lanes, index_threads=threads), score
                    )
            if live > options.get("direct_groups", 0):
                resident = max(
                    (c.threads * active.get(c.first, 0) for c in calls if c.name.startswith("index")),
                    default=0,
                )
                for placement in private_grids(sms, resident or 1024):
                    yield field("privatize", placement, score)
                for batch in sorted((1, 2, 4, 8, 16), key=lambda n: abs(tiles / n - sms)):
                    yield field(
                        "publish-pairs",
                        dict(mask_pairs=not options.get("mask_pairs"), mask_tiles=batch),
                        score,
                    )
                    yield field(
                        "vote", dict(mask_vote=not options.get("mask_vote"), mask_tiles=batch), score
                    )
            for n in () if options.get("mask_pairs") else DOMAIN["mask_columns"]:
                if n != options.get("mask_columns", 0):
                    yield field("scan-columns", dict(mask_columns=n), score)
            for batch in sorted(
                DOMAIN["mask_tiles"], key=lambda n: abs(tiles / max(1, n) - sms) if n else float("inf")
            ):
                if (batch or not options.get("mask_pairs")) and batch != options.get("mask_tiles", 0):
                    yield field("mask", dict(mask_tiles=batch), score)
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
                    dict(
                        index_lanes=lanes,
                        index_tiles=workers * 132,
                        hist_tiles=hist,
                        direct_groups=limit,
                    ),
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


def edit_distance(move, parent):
    """Count independent placement fields, not occurrences of a repeated tile."""

    def diff(x, y):
        return sum(x.get(k) != y.get(k) for k in x.keys() | y.keys())

    keys = move.pcs | move.flow.keys()
    fields = max((diff(parent["flow"].get(k, {}), move.flow.get(k, {})) for k in keys), default=0)
    return fields + sum(parent.get(k) != v for k, v in move.patch.items())


def neighbors(state, pools, width, rng):
    """Revisit small edits around promising screens, including unconfirmed ones.

    On restart only. Use the complete screen for direction, then remeasure
    against the live incumbent. Keep at least half the slots for other moves.
    """
    anchors = {}
    for record in state["rounds"]:
        for key, (kind, options) in record["candidates"].items():
            family = kind.removeprefix("near/")
            if family not in pools:
                continue
            samples = [
                row["median_ms"][key] / row["median_ms"]["incumbent"]
                for row in record.get("screen", {}).values()
                if key in row["median_ms"]
            ]
            if not samples:
                continue
            ratio = mean(samples)
            if ratio < anchors.get(family, (1.003,))[0]:
                anchors[family] = ratio, options

    ranking = []
    for kind, (ratio, parent) in anchors.items():
        # A candidate can change one coordinate of a losing combination
        # even if that combination was never eligible to become a parent.
        for move, plan in pools[kind]:
            distance = min(edit_distance(move, ref) for ref in (parent, state["best"]))
            if 0 < distance <= 2:
                ranking.append((distance, ratio, -move.cost, rng.random(), kind, plan))
    ranking.sort(key=lambda row: row[:4])
    # Avoid spending the whole restart on the most successful family.
    result = {}
    for limit in (1, 2):
        used = defaultdict(int)
        for *_, kind, plan in ranking:
            if len(result) >= width:
                return result
            if used[kind] < limit:
                result[digest(plan)[:16]] = ("near/" + kind, plan)
                used[kind] += 1
    return result


def restart_axes(state, profile, rng):
    """Untie launch-grid sizes after jointly rescheduling the instruction stream."""
    best = state["best"]
    if "isolate_from" not in state or max(map(int, profile["rows"])) <= 2051:
        return
    for axis in ("index_tiles", "hist_tiles", "direct_groups"):
        values = list(DOMAIN[axis])
        rng.shuffle(values)
        for value in values:
            if value != best.get(axis):
                yield Move("axis/" + axis, 0, {axis: value}, {}, set())


def propose(m, state, profile, width, seed, probe=None):
    rng = Random(seed)
    choices_by_kind = defaultdict(list)
    best = state["best"]
    seen = set(state["seen"])
    for move in chain(restart_axes(state, profile, rng), choices(m, best, profile)):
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

    kinds = sorted(
        choices_by_kind,
        key=lambda k: (priority(k), -max(c.cost for c, _ in choices_by_kind[k])),
    )
    batch = {}
    # After introducing a transform, spend at most half of the first
    # screen on coverage. The other slots still explore competing moves.
    renewed = state.get("probes", {}).get(str(len(state["rounds"])))
    if renewed:
        probe = renewed
    if probe and (renewed or not state["rounds"]):
        for move, plan in choices_by_kind.get(probe, [])[: width // 2]:
            batch[digest(plan)[:16]] = (move.kind, plan)
    if "isolate_from" in state:
        batch.update(neighbors(state, choices_by_kind, width // 4, rng))
    for kind in kinds:
        candidates = choices_by_kind[kind]
        candidates.sort(key=lambda pair: -pair[0].cost)
        first = not state["visits"].get(kind)
        move, options = candidates[0] if first or rng.random() < 0.65 else rng.choice(candidates)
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
    import torch

    from .cuda import InfeasiblePlacement
    from .flow import build, compose

    generation = set()
    valid = {}
    for key, (kind, options) in batch.items():
        state["seen"].append(key)
        state["visits"][kind] = state["visits"].get(kind, 0) + 1
        try:
            compose(
                m,
                {k: v for k, v in options.items() if k != "flow"},
                options["flow"],
                generation,
            )
        except (ValueError, KeyError) as e:
            state["rejected"][key] = str(e)
            continue
        valid[key] = options
    build(generation)
    for key, opt in list(valid.items()):
        start = set(getattr(m, "packets", {}))
        try:
            compile_graph(m, opt)
        except (InfeasiblePlacement, torch.OutOfMemoryError) as e:
            # A rejected placement has no live graph. Release only its new
            # encodings, preserving pointers held by previously captured arms.
            for address in set(getattr(m, "packets", {})) - start:
                del m.packets[address]
            state["rejected"][key] = str(e)
            del valid[key]
    return valid


def round_trip(m, state, points, args, *, donors=(), trials=None):
    from .converge import confirmed, ratio
    from .observe import observe
    from .tune import evaluate

    i = len(state["rounds"])
    seed = args.seed + 1009 * i
    old = state["best"]
    dense = bool(donors) and max(points) + max(3, 2 * args.steps) <= 2051
    if not state["profiles"] or state["profiles"][-1]["policy"] != old:
        # Store costs by SSA program counter, independent of launch names.
        trace = observe(m, old, points=points, repeats=3, snapshots=points, dense=dense)
        state["profiles"].append(trace)
    profile = state["profiles"][-1]
    batch = {}
    if trials and args.width >= 3:
        from . import evidence

        # A change to the operand bindings can invalidate an otherwise
        # transferable edit. Bind both layouts before matching the ranges.
        calls = skeleton(m, old)
        # Prefer direct evidence when present. Cross-region donors still
        # enter independently through exchange and the restart.
        matched = [r for r in trials if set(map(int, r["rows"])).issuperset(points)]
        sources = [(skeleton(m, report["parent"]), report) for report in matched or trials]
        batch = evidence.propose(calls, state, sources, points, args.width // 3)
    if donors:
        from . import exchange

        # Leave room for at least one ordinary move alongside the probe.
        renewed = state.get("probes", {}).get(str(i))
        reserved = args.width // 3 if renewed else int(bool(args.probe and not state["rounds"]))
        count = (args.width + 1) // 2 - reserved
        if batch:
            count = min(count, args.width - len(batch) - 1)
        if count:
            batch.update(exchange.propose(m, state, profile, donors, count, Random(seed)))
    if len(batch) < args.width:
        for key, trial in propose(m, state, profile, args.width, seed, args.probe).items():
            batch.setdefault(key, trial)
            if len(batch) == args.width:
                break
    pool = prepare(m, batch, state)
    if not pool:
        state["stale"] += 1
        state["rounds"].append(dict(candidates={}))
        return
    screen = evaluate(m, pool, points, args.steps, args.repeats, seed, True, control=old, dense=dense)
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
    check = evaluate(
        m,
        finalists,
        points,
        args.steps * 2,
        args.confirm,
        seed + 2807,
        True,
        control=old,
        dense=dense,
    )
    winner = min(
        (k for k in finalists if confirmed(check, k, args.gain)),
        key=lambda k: ratio(check, k),
        default=None,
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
    print(
        "decision",
        i,
        batch[winner][0] if winner else "hold",
        winner,
        "stale",
        state["stale"],
        flush=True,
    )
