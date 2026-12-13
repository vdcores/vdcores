"""Check cut legality, unblocked warp jobs, counter reuse and exact live top-k."""

import argparse
import sys
from dataclasses import replace
from random import Random

import torch
from warp_qwen4_check import FACTORY, shapes
from warp_qwen4_connections import (
    ablations,
    binding_controls,
    binding_sites,
    coupled,
    factor_first,
    factor_restart,
    interactions,
    issuer_controls,
    marginals,
    movement_controls,
    paired,
    queue_controls,
    rank_controls,
    read_controls,
    register_controls,
    team_controls,
    tile_controls,
    timing_controls,
    wave_controls,
)
from warp_qwen4_connections import isolate as isolate_fields
from warp_qwen4_exposure import costs as exposure_costs
from warp_qwen4_signals import deltas

sys.path.insert(0, str(FACTORY))
from inst_evolve import digest
from qwen4 import (
    axes,
    evidence,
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
from qwen4.compare import compare
from qwen4.converge import confirmed
from qwen4.cuda import InfeasiblePlacement, Library, flow_version, index_entries
from qwen4.exchange import components, exchanges, frontiers, isolate, transplant
from qwen4.explore import (
    Move,
    binding_groups,
    binding_moves,
    choices,
    edit_distance,
    memory_moves,
    neighbors,
    private_grids,
    rank_moves,
    rebind,
    restart_axes,
    trip_grids,
)
from qwen4.flow import Phase, build, constants, early_inputs, emit, lower, resolve
from qwen4.flow_report import interaction, resource_changes, timeline
from qwen4.observe import exposed
from qwen4.packets import choose_band, constant
from qwen4.prefix import Rewind, columns
from qwen4.ready import Slice, Work, layers, split
from qwen4.ready import plan as plan_ranges
from qwen4.runtime import Call, compile_graph, index_stage
from qwen4.tune import read
from qwen4.window import (
    Lookup,
    accept,
    code,
    fit_projection,
    options_for_window,
    placements,
)


def span_cases():
    model = shapes(2052)
    model.buf.default_factory = lambda: torch.empty(1)
    calls = compile_graph(model, dict(interleave=True, gu=8, dispatch=True, fold_combine=True))
    result = {}
    for i in range(len(calls)):
        for n in (1, 2):
            grp = calls[i : i + n]
            link = span.form(model, grp)
            if link and link not in result:
                result[link] = (calls[i - 1], grp)
    assert set(result) == {"history", "local", "interleave"}
    return model, result


def check_spans():
    model, groups = span_cases()
    assert set(span.fold_layouts(4, 8, 128, 132)) == {(1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (4, 1)}
    for link, (_, group) in groups.items():
        for config in span.layouts(link, 132):
            if link == "history":
                group = [replace(group[0], flags=(group[0].flags & ~1) | int(config["early"]))]
            _, threads, blocks = span.emit(model, group, config, "")
            assert 32 <= threads <= 1024 and blocks > 0
    calls = groups["interleave"][1] + groups["local"][1]
    assert stripe.cut(model, calls)
    a, q, d, out = calls
    assert not stripe.cut(
        model, [a, q, d, replace(out, operands=out.operands[:2] + (q.operands[1],) + out.operands[3:])]
    )
    # An input read before the PDL acquire must precede the first launch.
    hazard = replace(a, operands=a.operands[:7] + (q.operands[1], a.operands[8]))
    assert not stripe.cut(model, [hazard, q, d, out])
    writer = a.extra[0][1] - 1
    model.readers[writer].add(d.first)
    assert not stripe.cut(model, calls)
    model.readers[writer].remove(d.first)
    assert next(stripe.layouts("stripe", 132, 5))["rows"] == 8
    for g in (4, 8, 16):
        for n in range(17):
            side = 128 * n // g
            total = 512 + side
            early, main = [], []
            for job in range(total):
                before = (job * side + total - 1) // total
                if (job + 1) * side > before * total:
                    early.extend(16 * (r // n) + r % n for r in range(before * g, (before + 1) * g))
                else:
                    main.append(job - before)
            assert main == list(range(512))
            assert early == [i for i in range(2048) if i % 16 < n]
    # A fully split import, with an old assignment crossing the new cut.
    old = compile_graph(model, {})
    start = next(c.first for c in old if c.name == "combine")
    imported = dict(flow={str(start): dict(length=2)})
    bindings = {}
    for move in rebind(model, imported, old, {}, 132):
        bindings.setdefault(move.kind, move.apply(imported))
    assert bindings.keys() == {"local", "interleave", "stripe"}
    for link, plan in bindings.items():
        assert str(start) not in plan["flow"] and len(plan["flow"]) == 40
        mapped = compile_graph(model, {k: v for k, v in plan.items() if k != "flow"})
        for i, c in enumerate(mapped):
            if str(c.first) in plan["flow"]:
                if link == "stripe":
                    group = [
                        replace(z, name=f"anon{j}", threads=32, grid=7)
                        for j, z in enumerate(mapped[i : i + 4])
                    ]
                    assert stripe.cut(model, group)
                else:
                    assert span.form(model, mapped[i : i + 2]) == link
    a, b = groups["local"][1]
    assert span.form(model, [replace(a, name="first", threads=32), replace(b, name="second")]) == "local"
    assert not span.form(model, [a, replace(b, operands=(torch.empty(1), *b.operands[1:]))])
    model.readers[a.end - 1].add(99999)
    assert not span.form(model, [a, b])
    prev, [c] = groups["history"]
    pair = [prev, c]
    config = {str(c.first): dict(link="history", early=True)}
    try:
        span.connect(model, pair, config)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing programmatic trigger")
    span.connect(model, pair, {**config, str(prev.first): dict(packet=True)})
    assert pair[0].flags & 2 and pair[1].flags & 1
    assert early_inputs(a, dict(packet=True, residual=3)) == (0, 3, 4)


def check_replication():
    m, _ = span_cases()
    m.regions_by_pc = {r.first: r for r in m.regions}
    m.weights = {r.reads[0]: m.buf[r.reads[0]] for r in m.regions if r.kind == "mv"}
    calls = compile_graph(m, dict(dispatch=True, interleave=True, gu=8, fold_combine=True, mix_local=True))
    # Erase all source geometries. The planner must see only operand
    # intervals, private values, and shapes of supported instructions.
    anon = [replace(c, name="anon", grid=7, threads=32) for c in calls]
    groups = list(replica.frontiers(m, anon))
    assert len(groups) == 11
    start, end, plan = next(t for t in groups if t[1] - t[0] == 4)
    assert plan == [[0, 2], [1, 3]]
    pair = anon[start:end]
    alias = torch.empty(128)
    pair[0] = replace(pair[0], operands=(*pair[0].operands[:2], alias[8:]))
    pair[2] = replace(pair[2], operands=(*pair[2].operands[:2], alias[:16]))
    assert replica.frontier(m, pair) != plan
    assert not replica.disjoint([alias[:9]], [alias[8:]])
    assert replica.disjoint([alias[:8]], [alias[8:]])
    spots = [i for i in range(len(anon)) if replica.private(m, anon[i : i + 2])]
    assert len(spots) == 30
    x, y, gate = anon[spots[0] : spots[0] + 3]
    src, dst = torch.empty(4096), torch.empty(4096)
    weights, record = torch.empty(128), torch.empty(12352)
    x = replace(x, operands=(record, *x.operands[1:]))
    y = replace(y, operands=(*y.operands[:-1], src))
    gate = replace(gate, operands=(src, weights, record, dst))
    triple = [x, y, gate]
    assert replica.continuation(m, triple)
    plans = list(retime.continuations(m, triple, {}, 132))
    assert {scope for scope, _ in plans} == {"cluster", "arrival", "cta"}
    for edge, patch in plans:
        v = patch[str(x.first)]
        assert v["finish"] == edge
        replica.emit(m, triple, v)

    assert not replica.continuation(m, [x, y, replace(gate, operands=(src, weights, record, src))])
    plan3 = dict(link="replica", warps=16, rows=2, offset=0, early=False,
                 length=3, advance=True, finish="cluster", owner=15, eager=False)
    program, threads, blocks = replica.emit(m, triple, plan3)
    assert "__cluster_dims__(4,1,1)" in program and (threads, blocks) == (512, 128)
    for bad in (dict(owner=16), dict(finish="cta"), dict(rows=8), dict(offset=13)):
        try:
            replica.emit(m, triple, dict(plan3, **bad))
        except ValueError:
            continue
        raise AssertionError(bad)
    value = m.actions["instructions"][y.end - 1]["outputs"][0]
    m.uses[value].add(-1)
    assert not replica.continuation(m, triple)
    m.uses[value].remove(-1)
    # Discover across an intervening launch from addresses alone, then rebind
    # to the emitted packet, with the cut inside the grouped producer.
    windows = list(movement.gaps(m, anon, {}))
    assert any(len(slots) > 2 and distance > 0 for _, _, slots, distance, _ in windows)
    k, cfg, _, _, target = next(row for row in windows if 3 in row[2])
    packet = movement.issue([(k, cfg, target.first)], amount=65536, chunk=8192, warp=2, streams=2)[k]["hint"]
    entry = "__global__ void ENTRY(Args a0){use(move);}"
    src = movement.insert(entry, packet, 65536, 128, "replica")
    assert "at==3" in src and "j<8" in src and "warp>=2" in src
    for bad in (dict(at=5), dict(warp=3), dict(streams=0), dict(packet=127), dict(packet=131072)):
        try:
            movement.insert(entry, dict(packet, **bad), 65536, 128, "replica")
        except ValueError:
            continue
        raise AssertionError(bad)
    a, d = anon[spots[0] : spots[0] + 2]
    value = m.actions["instructions"][a.first + 2]["outputs"][0]
    m.uses[value].add(99999)
    assert not replica.private(m, [a, d])
    assert sum(replica.contract(m, c) for c in anon) == 81
    sites = list(tiling.followers(m, anon))
    assert len(sites) == 81
    plan = tiling.issue(sites, 132)
    where = next(i for i, c in enumerate(calls) if str(c.first) in plan)
    cfg = plan[str(calls[where].first)]
    assert cfg["hint"]["pc"] == calls[where + 1].first
    assert cfg["hint"]["physical"]
    changed = tiling.issue(sites, 132, route="even")
    hot = next(pc for pc, target in sites if m.actions["instructions"][target]["inputs"][0] == "0.in")
    profile = dict(rows={"16": dict(cost={hot: 10})})
    options = list(evidence.focus_loads(calls, dict(flow=plan), dict(flow=changed), profile))
    # Isolate the hot shape first, without moving its siblings.
    assert len(options) > 1 and options[0]["flow"][hot]["hint"]["route"] == "even"
    assert any(x["hint"]["route"] == "odd" for x in options[0]["flow"].values())
    assert all(sum(opt["flow"][pc] != plan[pc] for opt in options) == 1 for pc, _ in sites)
    # Distinguish two identical input shapes that use different codecs.
    raw = dict(plan)
    raw[str(plan[hot]["hint"]["pc"])] = dict(packet=True)
    options = list(evidence.focus_loads(calls, dict(flow=raw), dict(flow={**raw, **changed}), profile))
    assert set(evidence.changes(raw, options[0]["flow"])) == {hot}
    for patch in (dict(scope=1), dict(scope=6), dict(scope=32), dict(fold=4), dict(scope=-1)):
        try:
            replica.emit(m, [calls[where]], dict(cfg, **patch))
        except ValueError:
            continue
        raise AssertionError("Invalid team placement accepted")
    weight = m.actions["instructions"][calls[where + 1].first]["inputs"][0]
    m.weights.pop(weight)
    assert (str(calls[where].first), calls[where + 1].first) not in tiling.followers(m, anon)
    assignments = list(replica.layouts("replica", 132))
    assert any(0 < p["offset"] < p["warps"] for p in assignments)
    for p in assignments:
        rows = p["warps"] * p["rows"]
        assert 128 % rows == 0 and p["offset"] + 4 <= 32
        assert sum(i % (256 // rows) == 0 for i in range(4096 // rows)) == 16
    ranks = [i for i in range(len(anon)) if stripe.rank_cut(m, anon[i : i + 6])]
    assert len(ranks) == 40
    group = calls[ranks[0] : ranks[0] + 6]
    r = group[1]
    cfg = next(stripe.placements(True, 132))
    programs = set()
    stripe.rank_partition(m, group, cfg, programs)
    assert len(programs) == 3
    for update in (dict(ahead=7), dict(moment=1), dict(rows=1)):
        try:
            stripe.check_reuse(m, group[2:], dict(cfg, **update), r)
        except ValueError:
            continue
        raise AssertionError("Racing side input")
    joint = dict(cfg, **next(axes.layouts("pair")))
    for update in (dict(width=1), dict(width=3), dict(publish=True), dict(rank=0), dict(ahead=7)):
        try:
            stripe.rank_partition(m, group, dict(joint, **update), set())
        except ValueError:
            continue
        raise AssertionError("Invalid pair or missing publication")
    packet = dict(next(tiling.columns(132)), prefetch=0, encoding=0)
    stripe.rank_partition(m, group, packet, set())
    for patch in (
        dict(columns=3),
        dict(gated=True),
        dict(columns=2, consecutive=True, gated=True),
        dict(encoding=2),
        dict(prefetch=4096),
        dict(front=4),
        dict(columns=0),
    ):
        try:
            stripe.rank_partition(m, group, dict(packet, **patch), set())
        except ValueError:
            continue
        raise AssertionError("Invalid packet or private slot accepted")
    m.readers[group[0].end - 1].add(99999)
    try:
        stripe.rank_partition(m, group, joint, set())
    except ValueError:
        pass
    else:
        raise AssertionError("Elided a live output")
    m.readers[group[0].end - 1].remove(99999)
    m.readers[group[3].end - 1].add(99999)
    try:
        stripe.check_reuse(m, group[2:], cfg, r)
    except ValueError:
        pass
    else:
        raise AssertionError("Lost an outside reader")


def check_fp8(lib, stream):
    m, groups = span_cases()
    m.lib = lib

    def rand(n, dtype=torch.bfloat16):
        return (torch.randn(n, device="cuda") / 4).to(dtype)

    def fp8(n):
        return rand(n, torch.float8_e4m3fn).view(torch.uint8)

    def launch(c):
        lib.bind(c.name, c.grid, c.threads, *c.operands, n=c.n, s=c.s, flags=c.flags)(stream)

    # Reorder and repeat experts to expose any accidental dependence on
    # dispatch order or uniqueness. Run several rounds on the same counters.
    ids = torch.tensor([6, 3, 5, 2, 7, 4, 2, 1], device="cuda", dtype=torch.int)
    for link in ("interleave", "local"):
        a, b = groups[link][1]
        if link == "interleave":
            raw = rand(8192)
            args = (
                fp8(8 * 1024 * 2048),
                rand(1024, torch.float),
                fp8(2048),
                rand(16, torch.float),
                ids,
                raw,
                rand(2048 * 512),
                rand(512),
                rand(2048),
            )
            outputs = (fp8(4096), rand(32, torch.float))
            results = (*outputs, args[-1], raw)
            extra = outputs
            configs = [
                p
                for p in span.layouts(link, 132)
                if (p["warps"] == 8 and p["order"] == 2 and not p["early"])
                or (p["warps"] == 16 and p["order"] == 1 and p["side"] == -1 and p["early"])
            ]
        else:
            raw = rand(8 * 2048)
            args = (fp8(8 * 2048 * 512), rand(512, torch.float), fp8(4096), rand(32, torch.float), ids, raw)
            extra = (rand(9), rand(2048), rand(2048), rand(8192), rand(260))
            results = (extra[3],)
            configs = [
                p
                for p in span.layouts(link, 132)
                if p["tiles"] * p["warps"] <= 2 and (p["stage"] == 2 or (p["warps"] == 2 and p["direct"]))
            ]
        a = replace(a, operands=args)
        b = replace(b, operands=(raw, *extra))
        if link == "interleave":
            front = [a, b]
        saved = [v.clone() for v in results]
        launch(a)
        launch(b)
        expected = [v.clone() for v in results]
        programs = set()
        for conf in configs:
            lower(m, [a, b], conf, programs)
        build(programs)
        for conf in configs:
            op = lower(m, [a, b], conf, None)
            for _ in range(3):
                for dst, src in zip(results, saved, strict=True):
                    dst.copy_(src)
                if link == "local":
                    raw.fill_(torch.nan)
                op.invoke(stream)
                assert all(torch.equal(t, want) for t, want in zip(results, expected, strict=True)), conf
                if link == "local":
                    assert raw.isnan().all()
                assert not m.flow_workspace.any()

    a, q = front
    d = replace(groups["local"][1][0], operands=(args[0], args[1], *outputs, ids, raw))
    out = replace(b, operands=(raw, extra[0], a.operands[8], *extra[2:]))
    calls = [a, q, d, out]
    residual = out.operands[4]
    initial = residual.clone()
    for op in calls:
        launch(op)
    expected = residual.clone()
    shared = a.operands[8].clone().view(-1, 16)
    policy = next(stripe.layouts("stripe", 132))
    configs = [
        dict(policy, rows=n, front=g, warps=w, moment=t)
        for n, g, w, t in (
            (0, 8, 2, 0),
            (1, 4, 1, 1),
            (7, 8, 2, 2),
            (8, 8, 2, 0),
            (15, 16, 2, 1),
            (16, 8, 2, 0),
        )
    ]
    configs += [dict(policy, workers=137, lanes=k, chunk=2, prefix=int(k > 1)) for k in (1, 8)]
    # Read-only packets are re-created in registers. Their former
    # destinations should still hold the poison after every invocation.
    copy = next(stripe.placements(False, 132))
    configs += [
        dict(copy, front=g, warps=w, rows=n, cache=k, order=order, direct=direct)
        for g, w, n, k, order, direct in (
            (16, 4, 0, 0, 0, True),
            (8, 2, 5, 1, 2, False),
            (16, 4, 8, 2, 1, True),
            (8, 1, 16, 1, 1, True),
        )
    ]
    configs += [dict(copy, workers=137, lanes=k, chunk=2, prefix=int(k > 1)) for k in (1, 8)]
    programs = set()
    for cfg in configs:
        stripe.partition(m, calls, cfg, programs)
    build(programs)
    for cfg in configs:
        parts = stripe.partition(m, calls, cfg, None)
        assert sorted(pc for c in parts for pc in c.instructions()) == sorted(
            pc for c in calls for pc in c.instructions()
        )
        n = cfg["rows"]
        for _ in range(3):
            residual.copy_(initial)
            a.operands[8].fill_(torch.nan)
            raw.fill_(torch.nan)
            if cfg.get("repeat"):
                outputs[0].fill_(255)
                outputs[1].fill_(torch.nan)
            for op in parts:
                op.invoke(stream)
            if cfg.get("repeat"):
                assert (outputs[0] == 255).all() and outputs[1].isnan().all()
            got = a.operands[8].view(-1, 16)
            assert got[:, n:].isnan().all() and torch.equal(got[:, :n], shared[:, :n]), cfg
            assert raw.isnan().all() and torch.equal(residual, expected), cfg
            assert not m.flow_workspace.any()

    # Compute a rank locally or share it inside a CTA. Provoke a full
    # boundary tie so that rank selects the first eight physical IDs.
    m.regions_by_pc = {r.first: r for r in m.regions}
    skeleton = compile_graph(
        span_cases()[0], dict(dispatch=True, interleave=True, gu=8, fold_combine=True, stage_in=True)
    )
    j = next(i for i, c in enumerate(skeleton) if stripe.rank_cut(m, skeleton[i : i + 6]))
    p, r = skeleton[j : j + 2]
    weights = rand(1281 * 2048).view(1281, 2048)
    weights[:256].zero_()
    source = rand(2048)
    scores = rand(1281)
    r = replace(r, operands=(scores, ids, extra[0], source, *a.operands[2:4], a.operands[7]))
    p = replace(p, operands=(weights, source, scores), flags=0)
    group = [p, r, *calls]
    # The range splitter binds the independent quantization ports from the model.
    m.buf.update(
        x=source, input8=a.operands[2], input_scale=a.operands[3], scores=scores, shared_x=a.operands[7]
    )
    residual.copy_(initial)
    for c in group:
        launch(c)
    reference = residual.clone()
    assert ids.tolist() == list(range(8))
    configs = [
        dict(next(stripe.placements(True, 132)), rank=k, workers=count, lanes=lanes)
        for k, count, lanes in ((1, 514, 0), (2, 514, 0), (2, 264, 8))
    ]
    for width in (2, 4, 8, 16, 32):
        for publish in (True, False):
            cfg = dict(next(stripe.placements(True, 132)), **next(axes.layouts("pair")))
            configs.append(
                dict(
                    cfg,
                    width=width,
                    publish=publish,
                    rank=0 if publish else 2,
                    flip=width > 4,
                    late=width <= 8,
                    ahead=7 if publish else 5,
                )
            )
    m.weights = {m.actions["instructions"][a.extra[0][0]]["inputs"][0]: a.operands[6]}
    packet = next(tiling.columns(132))
    for edit in (
        {},
        dict(front_read="stream", back_read="no_allocate"),
        dict(front_read="no_allocate", back_read="stream"),
        dict(columns=2, gated=True),
        dict(columns=4, consecutive=True, shuffle=False),
        dict(rank=0, publish=True, ahead=7),
        dict(rank=1, encoding=1, handoff=False),
        dict(workers=137, lanes=8, prefix=1, chunk=2),
        dict(encoding=0, distribution=2),
        dict(sharing=dict(teams=4, leader=6, side=1, folders=4, gather=True)),
        dict(encoding=1, sharing=dict(teams=1, leader=0, side=2, folders=2, whole=True)),
        dict(sharing=dict(teams=2, leader=15, side=1, folders=1), workers=264, lanes=8, prefix=1),
        dict(sharing=dict(teams=8, leader=2, side=2), encoding=0, announce=1),
        dict(rank=0, publish=True, sharing=dict(folders=4, gather=True)),
    ):
        configs.append(dict(packet, **edit))
    programs = set()
    for cfg in configs:
        stripe.rank_partition(m, group, cfg, programs)
    build(programs)
    for cfg in configs:
        try:
            parts = stripe.rank_partition(m, group, cfg, None)
        except InfeasiblePlacement as exc:
            # Full 32-warp CTAs can exceed the SM register file.
            assert cfg["width"] == 32 and not m.lib.resources[str(exc)]["active"]
            continue
        assert sorted(pc for c in parts for pc in c.instructions()) == sorted(
            pc for c in group for pc in c.instructions()
        )
        for _ in range(2):
            ids.zero_()
            scores.fill_(torch.nan)
            a.operands[7].fill_(torch.nan)
            residual.copy_(initial)
            for c in parts:
                c.invoke(stream)
            assert ids.tolist() == list(range(8)) and torch.equal(residual, reference), cfg
            assert not m.flow_workspace.any()


def check_axes(lib, stream):
    m, _ = span_cases()
    calls = compile_graph(m, dict(fold_low=True, down_split=8, mix_local=True))
    m.lib = lib
    for kind in ("vector", "tree"):
        c = next(t for t in calls if axes.collective(m, t) == kind)
        sizes = (8192, 8192, 8192) if kind == "vector" else ((c.n, 8192), 8192, c.n)
        ports = tuple(torch.randn(n, device="cuda", dtype=torch.bfloat16) for n in sizes)
        c = replace(c, operands=ports, flags=0)
        lib.bind(c.name, c.grid, c.threads, *ports, n=c.n, s=c.s)(stream)
        reference = ports[-1].clone()
        programs = set()
        for cfg in axes.layouts(kind):
            lower(m, [c], cfg, programs)
        build(programs)
        for cfg in axes.layouts(kind):
            ports[-1].fill_(torch.nan)
            try:
                op = lower(m, [c], cfg, None)
            except InfeasiblePlacement as exc:
                assert cfg["warps"] == 32 and not m.lib.resources[str(exc)]["active"]
                continue
            op.invoke(stream)
            assert torch.equal(ports[-1], reference), cfg

    # Keep a visible copy of the first result even for the private edge.
    a, d = calls[1:3]
    x, g, n, w, y = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        for shape in (8192, 8192, 8192, (d.n, 8192), d.n)
    )
    a = replace(a, operands=(x, g, n), flags=0)
    d = replace(d, operands=(w, n, y), flags=0)
    m.weights = {m.actions["instructions"][d.first]["inputs"][0]: w}
    for c in (a, d):
        lib.bind(c.name, c.grid, c.threads, *c.operands, n=c.n, s=c.s)(stream)
    want = (n.clone(), y.clone())
    seed = next(tiling.teams())
    configs = [dict(seed, sync=sync, fold=fold) for sync in range(4) for fold in range(3)]
    configs.extend(
        dict(seed, **patch)
        for patch in (
            dict(parts=2),
            dict(pack=4),
            dict(pack=1),
            dict(parts=2, pack=1, order=2),
            dict(interleave=False, sync=1, advance=False),
        )
    )
    configs.extend(dict(seed, announce=k) for k in range(1, 5))
    programs = set()
    for cfg in configs:
        lower(m, [a, d], cfg, programs)
    build(programs)
    for cfg in configs:
        n.fill_(torch.nan)
        y.fill_(torch.nan)
        try:
            op = lower(m, [a, d], cfg, None)
        except InfeasiblePlacement:
            assert cfg["pack"] == 1
            continue
        op.invoke(stream)
        assert torch.equal(n, want[0]) and torch.equal(y, want[1]), cfg

    mix = next(c for c in calls if replica.contract(m, c))
    ports = tuple(
        torch.randn(shape, device="cuda", dtype=torch.bfloat16) for shape in ((8192, 256), 260, 8192, 2048)
    )
    mix = replace(mix, operands=ports, flags=0)
    lib.bind(mix.name, mix.grid, mix.threads, *ports, n=mix.n, s=mix.s)(stream)
    reference = ports[-1].clone()
    configs = [
        dict(link="contract", warps=w, scope=t, fold=2, transpose=flip, stage=t != 0)
        for w in (8, 16, 32)
        for t in (0, 2, 4, 8)
        for flip in (True, False)
    ]
    programs = set()
    for cfg in configs:
        lower(m, [mix], cfg, programs)
    build(programs)
    for cfg in configs:
        ports[-1].fill_(torch.nan)
        lower(m, [mix], cfg, None).invoke(stream)
        assert torch.equal(ports[-1], reference), cfg


def check_history(lib, stream):
    m, _ = span_cases()

    def rand(n, dtype=torch.bfloat16):
        return (torch.randn(n, device="cuda") * 0.1).to(dtype)

    calls = compile_graph(m, {})
    m.lib = lib
    i = next(i for i, c in enumerate(calls) if replica.private(m, calls[i : i + 2]))
    a, d = calls[i : i + 2]
    pos = torch.zeros(1, device="cuda", dtype=torch.int)
    qkv = rand(8192, torch.float)
    ab = rand(64, torch.float)
    state = rand(4096 * 128, torch.float)
    ring = rand(4 * 8192)
    dst = rand(4096)
    a = replace(a, operands=(rand(12352), rand(4 * 8192), ring, pos, qkv, ab, rand(32), rand(32)))
    d = replace(d, operands=(state, qkv, ab, dst))
    configs = [
        dict(link="replica", length=2, early=False, advance=advance, warps=w, rows=n, offset=k)
        for w, n, k, advance in [(4, 2, 0, False), (8, 2, 8, True), (16, 1, 14, False), (8, 4, 3, True)]
    ]
    ctx = rand(4096)
    gate = replace(calls[i + 2], operands=(dst, rand(128), a.operands[0], ctx))
    joined = []
    for finish, n in (("cta", 8), ("arrival", 2), ("cluster", 2), ("cluster", 4), ("cluster", 1)):
        for eager in (False, True):
            joined.append(dict(link="replica", length=3, early=False, advance=True, warps=16, rows=n,
                               offset=4, finish=finish, owner=15 if eager else 0, eager=eager,
                               registers={str(a.first): 80}))
    programs = set()
    for cfg in joined:
        lower(m, [a, d, gate], cfg, programs)
    for cfg in configs:
        lower(m, [a, d], cfg, programs)
    build(programs)
    for slot in range(4):
        pos.fill_(slot)
        old_ring, old_state = ring.clone(), state.clone()
        for c in [a, d]:
            lib.bind(c.name, c.grid, c.threads, *c.operands)(stream)
        expected = ring.clone(), state.clone(), dst.clone()
        lib.bind(gate.name, gate.grid, gate.threads, *gate.operands)(stream)
        result = ctx.clone()
        for cfg in joined:
            ring.copy_(old_ring)
            state.copy_(old_state)
            for t in (qkv, ab, dst, ctx):
                t.fill_(torch.nan)
            lower(m, [a, d, gate], cfg, None).invoke(stream)
            assert torch.equal(ctx, result) and torch.equal(state, expected[1]), cfg
            assert torch.equal(ring, expected[0]) and not m.flow_workspace.any(), cfg
            if cfg["finish"] == "arrival":
                assert torch.equal(dst, expected[2])
            else:
                assert dst.isnan().all()
        for cfg in configs:
            ring.copy_(old_ring)
            state.copy_(old_state)
            for t in [qkv, ab, dst]:
                t.fill_(torch.nan)
            lower(m, [a, d], cfg, None).invoke(stream)
            assert qkv.isnan().all() and ab.isnan().all()
            assert all(torch.equal(x, y) for x, y in zip((ring, state, dst), expected, strict=True)), cfg


def check_strided_scan(lib, stream):
    m = shapes(8192)
    m.buf.default_factory = lambda: torch.empty(1)
    graph = compile_graph(m, dict(score_ctas=64, pack_values=True, pv_window=128))
    m.lib = lib

    def bf(n):
        return torch.randn(n, dtype=torch.bfloat16, device="cuda")

    p = torch.zeros(1, device="cuda", dtype=torch.int)
    ids = torch.randperm(513, device="cuda", dtype=torch.int)[:512]
    scores = torch.empty(16 * 2052 + 16 * 2176 // 2, device="cuda")
    packed = bf(257 * 8 * 512)
    args = (bf(4096), bf(8192 * 1024), bf(8192), p, bf(4096), scores, ids, packed)
    a, b = [
        replace(next(c for c in graph if stripe.form(m, c) == k), operands=args, flags=0)
        for k in ("reuse", "retain")
    ]
    tile = next(stripe.layouts("reuse", 132))
    tiles = [
        tile,
        dict(tile, heads=8, rows=1, warps=7, reverse=False),
        dict(tile, heads=1, rows=8, workers=137),
        dict(tile, workers=269, lanes=7, chunk=4, prefix=1),
    ]
    norms = list(stripe.layouts("retain", 132))
    configs = [(a, c) for c in tiles] + [(replace(b, s=w), c) for c in norms for w in (32, 64, 128)]
    programs = set()
    for op, cfg in configs:
        lower(m, [op], cfg, programs)
    build(programs)
    ops = [(op, cfg, lower(m, [op], cfg, None)) for op, cfg in configs]
    for length in (1, 16, 255, 257, 2048, 2051, 2052, 8191):
        p.fill_(length - 1)
        packed.fill_(-1.0)
        scores.fill_(-1.0)
        lib.bind(a.name, a.grid, a.threads, *args, n=a.n)(stream)
        original = scores.clone()
        expected = packed.clone()
        for op, cfg, call in ops:
            if op is a:
                packed.fill_(-1.0)
                scores.fill_(-1.0)
                call.invoke(stream)
                assert torch.equal(scores, original) and torch.equal(packed, expected), cfg
            else:
                scores.copy_(original)
                lib.bind(b.name, b.grid, b.threads, *args, s=op.s)(stream)
                reference = scores[16 * 2052 :].clone()
                scores.copy_(original)
                call.invoke(stream)
                assert torch.equal(scores[: 16 * 2052], original[: 16 * 2052]), cfg
                assert torch.equal(scores[16 * 2052 :], reference), (length, cfg)
        assert not m.flow_workspace.any()


def check_evidence(calls):
    subset, _ = interactions(dict(flow={"1": dict(link="replica", warps=4)}), 264)
    assert set(subset) == {"team-2", "team-2-early", "team-4", "team-4-early"}
    # Two independent field changes and a cut across an older join. A
    # measurement for a short prefix need not transfer at the long one.
    base = {"0": {"length": 2}, "7": {"warps": 2, "late": 1}}
    arms = {
        "a": dict(flow={**base, "7": {"warps": 1, "late": 1}}),
        "b": dict(flow={**base, "7": {"warps": 2}}),
        "c": dict(flow={"2": {"length": 2}, "7": base["7"]}),
    }

    def row(costs):
        return dict(
            median_ms=costs,
            exact_logits=dict.fromkeys(costs, True),
            matching_tokens=dict.fromkeys(costs, 8),
            samples={k: [t, t, t] for k, t in costs.items()},
        )

    trials = dict(
        parent=dict(flow=base),
        backend="test",
        checkpoint="test",
        steps=8,
        repeats=3,
        arms=arms,
        paired={k: dict(parent="incumbent") for k in arms},
        rows={
            "16": row(dict(incumbent=10, a=9, b=7, c=8)),
            "512": row(dict(incumbent=10, a=11, b=12, c=13)),
        },
    )
    evidence.validate(trials, "test", "test")
    for corrupted in (dict(trials, steps=9), dict(trials, backend="changed"), dict(trials, repeats=2)):
        try:
            evidence.validate(corrupted, "test", "test")
        except ValueError:
            continue
        raise AssertionError("Invalid observations accepted")
    state = dict(best=dict(flow=base), seen=[])
    proposed = evidence.propose(calls, state, [(calls, trials)], [32], 5)
    joined = dict(flow={"2": {"length": 2}, "7": {"warps": 1}})
    assert next(iter(proposed.values())) == ("paired-join", joined)
    profile = {"rows": {"16": {"cost": {"0": 3, "6": 5, "7": 7}}}}
    partial = evidence.focus(calls, state["best"], joined, profile)
    assert partial == dict(flow={"2": {"length": 2}, "7": base["7"]})
    assert not evidence.propose(calls, state, [(calls, trials)], [400], 5)
    assert not evidence.propose(calls, state, [(calls, trials)], [16], 0)
    state["seen"] = list(proposed)
    assert not set(proposed) & evidence.propose(calls, state, [(calls, trials)], [16], 4).keys()
    assert base["7"] == {"warps": 2, "late": 1}
    indexed = dict(best=dict(flow=base, index_lanes=4, direct_groups=8192), seen=[])
    layout = dict(trials, arms={k: dict(flow=base, mask_columns=2**i) for i, k in enumerate(arms)})
    assert not evidence.propose(calls, indexed, [(calls, layout)], [16], 5)
    layout["rows"] = {"131072": trials["rows"]["16"]}
    proposals = evidence.propose(calls, indexed, [(calls, layout)], [131072], 5)
    assert {p["mask_columns"] for _, p in proposals.values()} == {1, 2, 4}
    local = dict(layout, arms={k: dict(flow=base, rank_prefix=True) for k in arms})
    assert evidence.propose(calls, indexed, [(calls, local)], [4096], 5)
    assert not evidence.propose(calls, indexed, [(calls, local)], [131072], 5)
    # Split a separately bound operand, leaving only the last action compatible.
    split = [Call("anon", None, 1, 32, i, i + 1) for i in range(8)]
    state = dict(best=dict(flow={"7": base["7"]}), seen=[])
    moves = evidence.propose(split, state, [(calls, trials)], [16], 8)
    assert moves and all(set(plan["flow"]) == {"7"} for _, plan in moves.values())


def check_retiming():
    # The first two grids have the same owner. Only the outgoing trigger
    # may move. Identical producers with different consumers remain separate.
    flow = {"0": dict(link="ranks"), "4": dict(packet=True), "6": dict(link="joint")}
    calls = [
        Call("head", None, 10, 256, 0, 1, flags=2),
        Call("tail", None, 40, 512, 1, 2, flags=3),
        Call("next", None, 4, 32, 2, 3, flags=1),
        Call("tail", None, 40, 512, 4, 5, flags=2),
        Call("next", None, 8, 32, 5, 6, flags=1),
        Call("unused", None, 2, 32, 6, 7, flags=2),
        Call("next", None, 8, 32, 7, 8),
    ]
    groups = {
        "head/256/10": dict(threads=256, registers=32, sites=[["0", "0"]]),
        "tail/512/40": dict(threads=512, registers=64, sites=[["0", "1"], ["4", "4"]]),
        "unused/32/2": dict(threads=32, registers=64, sites=[["6", "6"]]),
    }
    moves = list(retime.issues(flow, groups, calls, {"0": 2, "4": 3}))
    assert [list(move) for move in moves] == [["4"]] * 4 + [["0"]] * 4
    assert {m["4"]["announce"] for m in moves[:4]} == {1, 2, 3, 4}
    assert "announce" not in flow["4"]
    changed = {**flow, **moves[1]}
    assert {"4": flow["4"]} in list(retime.issues(changed, groups, calls, {}))


def check_limits():
    check_retiming()
    direct = list(rank_moves({"direct_groups": 8192}, 513, 8192, 132))
    assert any(a.get("rank_prefix") and a.get("rank_warp") for a in direct)
    assert all("rank_reuse" not in a for a in direct)
    distant = list(rank_moves({"direct_groups": 8192}, 16384, 65536, 132))
    assert any(a.get("rank_reuse") and a.get("mask_vote") for a in distant)
    assert all("rank_prefix" not in a for a in distant)
    mixed = list(rank_moves({"direct_groups": 8192}, 4096, 16384, 132))
    assert any(a.get("rank_prefix") for a in mixed) and any(a.get("rank_reuse") for a in mixed)
    assert all(not a.get("rank_warp") for a in mixed)
    entries = list(index_entries())
    assert len(set(entries)) == 4 * 3 * 2 * len(traffic.INDEX)
    source = code(2, [("index4x2stream", False, True, 1)])
    assert all(entry in source for entry in entries) and "run_index4x2stream(a)" in source
    combo = {"7": dict(link="ranks", columns=1, front=16, warps=4)}
    options = {k: changes for k, _, m, changes in traffic.proposals(combo) if m == "stream"}
    assert options.keys() == {"front_read", "back_read", "all"}
    assert options["all"]["7"] == dict(combo["7"], front_read="stream", back_read="stream")
    assert "front_read" not in combo["7"] and "back_read" not in options["front_read"]["7"]
    assert list(traffic.proposals(options["all"]))[-1][-1] == combo
    grids = list(private_grids(132, 768))
    assert grids[0] == dict(index_threads=256, index_tiles=396, hist_tiles="cta")
    assert {(g["index_threads"], g["index_tiles"]) for g in grids} >= {(64, 132), (448, 924), (512, 8448)}
    original = dict(index_lanes=8, index_rows=2, index_threads=256, index_tiles=528)
    assert not list(trip_grids(original, 256, 132))
    grids = list(trip_grids(original, 65536, 132))
    assert {(g["index_threads"], g["index_tiles"]) for g in grids[:2]} == {(128, 528), (256, 264)}
    assert all(g["index_read"] == "stream_hold" for g in grids[:3])
    assert grids[2] == dict(index_read="stream_hold", index_threads=256, index_tiles=528)
    assert len(grids) == len({tuple(sorted(g.items())) for g in grids})
    for g in trip_grids(original, 8192, 132):
        if g["index_read"].endswith("hold"):
            assert g["index_threads"] * g["index_tiles"] * 2 < 8192 * 8
    launch = "__global__ void ENTRY(Args a0){}"
    a = dict(threads=512, blocks=82, sites=[["30", "30"]], registers=52, local=0)
    b = dict(a, blocks=513, sites=[["30", "40"]])
    # Equal read encodings and CTA widths can have different grids.
    flow = {key: dict(packet=True, warps=16) for key in ("30", "40")}
    hot = dict(b, sites=[["40", "40"]], active=2)
    cold = dict(a, active=1)
    opts = list(memory_moves(flow, dict(a=cold, b=hot), {"30": 1, "40": 3}))
    assert list(opts[0]) == ["40"] and opts[0]["40"]["weight_read"] == "stream"
    assert [item["40"]["registers"]["40"] for item in opts[1:3]] == [64, 72]
    assert any("30" in item for item in opts) and all(len(item) == 1 for item in opts)
    assert all("registers" not in conf for conf in flow.values())
    root = {"30": dict(length=6)}
    limits = registers.bind(root, [(a, 80), (b, 64)])
    caps = limits["30"]["registers"]
    assert caps == {"30": 80, "40": 64} and root == {"30": dict(length=6)}
    assert registers.annotate(launch, 512, 50, caps) == launch
    assert "__maxnreg__(64)" in registers.annotate(launch, 512, 40, caps)
    assert 72 in registers.frontier(a) and max(registers.frontier(a)) == 128
    assert registers.bind(limits, [(b, 0)])["30"]["registers"] == {"30": 80}
    assert list(registers.proposals(root, dict(a=a, b=b), 132, {"40": 8}))[0] == limits
    g = dict(a, registers=32, active=4, blocks=256)
    assert list(registers.slack([a, g], 132)) == [(g, 64)]
    assert registers.wave_budget(dict(g, blocks=528), 132) == 32
    for cap in (0, 128, 1.0, True, "64"):
        try:
            registers.annotate(launch, 1024, 3, {"3": cap})
        except ValueError:
            continue
        raise AssertionError(cap)
    # Recombine two successful edits in different launches of a common owner.
    source = evidence.coordinates(root["30"])

    def placement(group, n):
        new = registers.bind(root, [(group, n)])["30"]
        diff = evidence.changes(source, evidence.coordinates(new))
        return evidence.Edit(1, {"30": diff}, {}, frozenset({"30"}))

    x, y = placement(a, 80), placement(b, 64)
    assert x.compatible(y) and not x.compatible(placement(a, 64))
    assert x.apply(y.apply(dict(flow=root)))["flow"] == limits


def check_binding():
    scalar = Call("advance", None, 1, 1, 0, 1, operands=(1,))
    a = Call("first", None, 2, 128, 1, 3, 2, operands=(1,), n=4, s=128)
    b = replace(a, name="second", first=3, end=4, n=6, flags=1)
    src = "__global__ void ENTRY(Args a0,Args side,unsigned *sync){work();}"
    folded = constants(src, [a, b], ["flags", "n"])
    assert "a0.flags=2;a0.n=4;side.flags=1;side.n=6;work();" in folded
    assert constants(src, [a, b], []) == src
    for fields in (["p"], ["k"], ["position"], ["n"]):
        try:
            constants(src, [a] if fields == ["n"] else [a, b], fields)
        except ValueError:
            continue
        raise AssertionError("Accepted a dynamic operand or mismatched packet count")
    calls = [scalar, a, b, replace(a, name="other", first=4, end=5)]
    flow = {"1": dict(length=2, link="atomic"), "4": dict(link="none")}
    assert list(binding_groups(calls, flow).values()) == [{"1": flow["1"]}, {"4": flow["4"]}]
    moves = list(binding_moves(calls, flow, {"1": 9, "4": 0}))
    assert len(moves) == 7 and all(m["1"]["link"] == "atomic" and "4" not in m for m in moves)
    assert index_stage(replace(a, name="flow_generated", sparse=True))


def check_teams():
    samples = dict(incumbent=[2, 2, 2], a=[2, 3, 2], b=[3, 2, 2], both=[2, 2, 2])
    report = dict(paired=dict(a={}, b={}, both={}), rows={"16": dict(samples=samples)}, repeats=3)
    assert list(interaction(report, "a", "b", "both")) == [(16, 0, 0, 0, -1000)]
    samples["both"].pop()
    try:
        list(interaction(report, "a", "b", "both"))
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted unequal repeat counts")

    packet = next(tiling.columns(132))
    for width in (1, 2, 4):
        leaders = {}
        for cfg in teams.layouts(width):
            opts = dict(packet, warps=width, sharing=cfg, link="stripe_back")
            _, body, threads, grid = stripe.emit_grid(opts)
            assert teams.options(opts) in body and threads == 256 * width and grid == 128
            if n := cfg.get("teams"):
                leaders.setdefault(n, set()).add(cfg["leader"])
                span = width * 8 // n
                assert all(w // span == (w // width) // (8 // n) for w in range(width * 8))
                if cfg.get("side"):
                    step = 1 if cfg["side"] == 1 else width // 2
                    assert step and step * (16 // n) <= span
        assert leaders == {n: set(range(width * 8 // n)) for n in (1, 2, 4, 8)}
    for bad in (
        dict(teams=4, leader=8),
        dict(teams=3),
        dict(teams=8, leader=-1),
        dict(teams=2, side=3),
        dict(teams=1, whole=1),
        dict(teams=0, side=1),
        dict(folders=3),
        dict(gather=1),
        dict(read=True),
    ):
        try:
            teams.options(dict(packet, sharing=bad))
        except ValueError:
            continue
        raise AssertionError(bad)
    plan = dict(packet, width=16, moment=1)
    arms, parents = team_controls({"flow": {"3": plan}}, 132)
    assert "sharing" not in plan
    for name, trial in arms.items():
        spec = trial["flow"]["3"]
        stripe.emit_grid(dict(spec, link="stripe_back"))
        stripe.emit_grid(dict(spec, link="stripe_front"))
        assert parents[name] == "incumbent" or parents[name] in arms
    published = arms["link-published"]["flow"]["3"]
    assert published["publish"] and published["sharing"] == dict(folders=4, gather=True)


def cpu():
    check_teams()
    check_binding()
    # A later-issued kernel can start first and an earlier interval can
    # sit inside it. Attribute the union exactly once, independent of file order.
    intervals = [(2, "c", 0, 12), (1, "b", 2, 6), (0, "a", 4, 7), (3, "d", 14, 16)]
    assert exposed(intervals) == exposed(reversed(intervals)) == {"a": 3, "b": 2, "c": 7, "d": 2}

    check_limits()
    check_spans()
    check_replication()
    m, _ = span_cases()
    m.buf.default_factory = lambda: torch.empty(8192, dtype=torch.bfloat16)
    for key in ("normed", "h", "0.attn.gamma"):
        m.buf.pop(key, None)
    a, d = compile_graph(m, dict(fold_low=True, down_split=8, mix_local=True))[1:3]
    name = m.actions["instructions"][d.first]["inputs"][0]
    m.weights = {name: d.operands[0]}
    assert axes.joint(m, [replace(c, name="anon", grid=13, threads=32) for c in (a, d)])
    assert axes.joint(m, [a, d])
    assert not axes.joint(m, [a, replace(d, operands=(d.operands[0], torch.empty(8192), d.operands[2]))])
    for cfg in tiling.teams():
        _, threads, blocks = axes.emit_axes(m, [a, d], cfg)
        assert threads * blocks == d.n * 256 * cfg["parts"]
    for patch in (dict(interleave=False), dict(parts=2, order=1), dict(pack=4, parts=2)):
        try:
            axes.emit_axes(m, [a, d], dict(next(tiling.teams()), **patch))
        except ValueError:
            continue
        raise AssertionError("Read across an unsynchronized team")

    # 111 registers per thread on the four-position shared projection
    # leave no slot at 21 warps. Keep every lane of a collective together.
    def active(w):
        return 65536 // (112 * 32 * w)

    assert fit_projection(248320, 1, 21, active, 132) == 18
    assert fit_projection(248320, 1, 4, active, 132) == 4
    assert fit_projection(2048, 8, 32, active, 132) % 8 == 0
    try:
        fit_projection(2048, 8, 32, lambda w: 0, 132)
        raise AssertionError("No legal width")
    except ValueError:
        pass
    best = {"flow": {str(i): {"warps": 2} for i in range(4)}}
    move = Move("test", 1.0, {}, {k: {"warps": 4} for k in best["flow"]}, set(best["flow"]))
    assert edit_distance(move, best) == 1
    record = {
        "candidates": {"k": ("test", best)},
        "screen": {"1": {"median_ms": {"k": 0.99, "incumbent": 1.0}}},
    }
    state = dict(best=best, rounds=[record], isolate_from=1)
    plans = neighbors(state, {"test": [(move, move.apply(best))]}, 3, Random(1))
    assert list(plans.values()) == [("near/test", move.apply(best))]
    assert not list(restart_axes(state, dict(rows={"2048": {}}), Random(1)))
    assert {m.kind for m in restart_axes(state, dict(rows={"4096": {}}), Random(1))} == {
        "axis/index_tiles",
        "axis/hist_tiles",
        "axis/direct_groups",
    }

    # Two noncontiguous readers, a free job, and a reused input storage.
    x, y, z = Slice("x", 0, 4), Slice("x", 4, 8), Slice("z")
    work = [
        Work(0, 0, 4, (), (x,), 1),
        Work(1, 0, 4, (), (y,), 1),
        Work(2, 0, 4, (x,), (z,), 1),
        Work(3, 0, 4, (z,), (x,), 1),
    ]
    assert [[v.data for v in g] for g in layers(work)] == [[0, 1], [2], [3]]
    assert [[v.data for v in g] for g in layers(work, 1)] == [[0], [2], [1, 3]]
    m = shapes(2048)
    m.regions_by_pc = {r.first: r for r in m.regions}
    p = read(FACTORY / "results/inst-qwen4-converged-h100.json.gz")["validation"]["policy"][0][1]
    calls = compile_graph(m, p)
    i = next(i for i, c in enumerate(calls) if c.n == 12352)
    ops, pieces = split(m, calls[i : i + 2])
    assert len(ops) == 2
    assert [(v.begin, v.end) for v in pieces if not v.data] == [
        (0, 8192),
        (8192, 12288),
        (12288, 12352),
    ]
    assert [v.begin for v in layers(pieces, 1)[1]] == [8192, 0]
    recuts = list(frontiers(m, calls[i : i + 2], {}, 132, Random(7)))
    assert any(len(conf["widths"]) == 2 for _, flow in recuts for conf in flow.values())
    # The source and destination fuse different pairs. All three placements
    # must move together, even when part of the first writer is noncontiguous.
    chain = [Call("op", None, 1, 32, a, b) for a, b in ((0, 2), (2, 4), (6, 7), (7, 8))]
    chain[0].extra = ((4, 6),)
    check_evidence(chain)
    old = {"0": {"length": 2}, "7": {"warps": 2}}
    new = {"2": {"length": 2}, "7": {"warps": 4}}
    groups = exchanges(chain, old, chain, new)
    assert groups == [{"0", "2", "6"}, {"7"}]
    changed = transplant(dict(flow=old), dict(flow=new), groups[:1])
    assert changed["flow"] == {"2": new["2"], "7": old["7"]} and "0" in old
    alternatives = dict(isolate(dict(flow=old, a=True), [dict(flow=new, b=5)]))
    assert alternatives == {"a": dict(flow=old), "b": dict(flow=old, a=True, b=5)}
    i = next(i for i, c in enumerate(calls) if c.n == 1281)
    stages = list(plan_ranges(m, calls[i : i + 2], dict(warps=3, slack=0)))
    assert len(stages) == 2 and all(c.threads == 96 for g, _ in stages for c in g)
    assert {c.name for c in stages[0][0]} == {"mv2048_stage", "quant"}
    assert {c.name for c in stages[1][0]} == {"route", "shared_act"}
    assert sum(b - a for _, d in stages for a, b in d["spans"]) == 1281 + 16 + 1 + 16
    for invalid in [
        dict(queues={"0": 3}),
        dict(queues={"0": 2}, stripes=3),
        dict(queues={"0": 2}, waves=-1),
    ]:
        try:
            resolve(m, calls[i : i + 1], invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted invalid ticket layout")
    f = Phase("dot", 40, 128, 0, quantum=2, stripes=4)
    assert "claim(" in emit((f,), "none")
    assert "int prefix=min(jobs,workers*4)" in emit((replace(f, waves=4),), "none")
    assert "rendezvous(" in emit((f, f), "atomic")
    assert "this_grid" in emit((f, f), "grid")
    assert accept([0, 1, 2], [1, 3, 4]) == [1, 3]
    assert accept([0, 1, 2], [4, 3, 2]) == [4]
    assert accept([0, 1, 2], [1, 2, 7]) == [1, 2, 7]
    assert Lookup([5, 9, 1] * 4).propose(4) == [1, 5, 9, 1]
    assert Lookup([1, 2, 1, 3, 1]).propose(4, 0.9) == [1]
    assert Lookup([5, 9, 1, 5], unigram=2).propose(3, 0.7) == [5]
    assert Lookup([5, 9, 1, 5, 9], unigram=2).propose(2, 0.7) == [9, 1]
    sample = torch.arange(110, 126).repeat_interleave(8).to(torch.int16) << 7
    assert choose_band([sample.view(torch.bfloat16)]) == dict(band=110, words=16, escaped=0, default=2)
    for band in (-2, 109, 242):
        try:
            constant(band)
        except ValueError:
            continue
        raise AssertionError("Invalid packet exponent")


def partition_coverage(model, runs):
    """Count distinct logical owners, including ranges with noncontiguous outputs."""
    skeletons = {}

    def partition(policy):
        options = {k: v for k, v in policy.items() if k != "flow"}
        key = digest(options)
        if key not in skeletons:
            skeletons[key] = compile_graph(model, options)
        owners = components(skeletons[key], policy["flow"])
        return frozenset(tuple(sorted(pc for part in group for pc in part)) for group in set(owners.values()))

    distinct = set()
    measured = changed = 0
    for run in runs:
        for state in run["states"]:
            for step in state["rounds"]:
                original = partition(state["profiles"][step["profile"]]["policy"])
                trials = {
                    key
                    for stage in ("screen", "confirmation")
                    for row in step.get(stage, {}).values()
                    for key in row["median_ms"]
                    if key != "incumbent"
                }
                for key in trials:
                    current = partition(step["candidates"][key][1])
                    distinct.add(current)
                    measured += 1
                    changed += current != original
    return measured, changed, len(distinct)


def audit_archive():
    path = FACTORY / "results"
    search = read(path / "inst-qwen4-flow-h100.json.gz")
    assert search["config"]["backend"] == flow_version()
    binding = read(path / "inst-qwen4-binding-h100.json.gz")
    cutoff = read(path / "inst-qwen4-cutoff-h100.json.gz")
    trigger = read(path / "inst-qwen4-trigger-h100.json.gz")
    memory = read(path / "inst-qwen4-memory-h100.json.gz")
    exchange = read(path / "inst-qwen4-exchange-h100.json.gz")
    ownership = read(path / "inst-qwen4-ownership-h100.json.gz")
    stripes = read(path / "inst-qwen4-stripes-h100.json.gz")
    masks = read(path / "inst-qwen4-mask-search-h100.json.gz")
    radix = read(path / "inst-qwen4-radix-h100.json.gz")
    replicas = read(path / "inst-qwen4-replicas-h100.json.gz")
    wave = read(path / "inst-qwen4-wave-h100.json.gz")
    fuse = read(path / "inst-qwen4-fuse-h100.json.gz")
    tiles = read(path / "inst-qwen4-tile-search-h100.json.gz")
    prefetch = read(path / "inst-qwen4-prefetch-h100.json.gz")
    cache = read(path / "inst-qwen4-read-search-h100.json.gz")
    grids = read(path / "inst-qwen4-grid-search-h100.json.gz")
    budget = read(path / "inst-qwen4-budget-h100.json.gz")
    transfers = read(path / "inst-qwen4-movement-search-h100.json.gz")
    # Exercise the full generator from unassigned ports. A prior partition
    # must not be needed to rediscover a combination or its competitors.
    model = shapes(2052)
    model.buf.default_factory = lambda: torch.empty(8192, dtype=torch.bfloat16)
    model.regions_by_pc = {r.first: r for r in model.regions}
    model.weights = {r.reads[0]: model.buf[r.reads[0]] for r in model.regions if r.kind == "mv"}
    model.index_lib = model.lib
    model.reverse_index = True
    profile = replicas["states"][0]["profiles"][0]
    model.bands = profile["bands"].copy()
    fresh = dict(replicas["initial"][0], flow={})
    families = {move.kind for move in choices(model, fresh, profile)}
    assert {"replica", "contract", "parallel", "rebuild", "ranks", "partition"} <= families
    assert {"ticket", "atomic", "grid", "pdl", "stripe-queue", "carry_signal"} <= families
    assert {"joint", "columns", "teams", "tile-search", "issue", "movement"} <= families
    assert replicas["config"]["probe"] == "ranks"
    assert replicas["config"]["backend"] == wave["config"]["backend"]
    costs = read(path / "inst-qwen4-interactions-h100.json.gz")
    arms, refs = interactions(costs["parent"], 264)
    assert costs["arms"] == arms and all(costs["paired"][k]["parent"] == ref for k, ref in refs.items())
    assert wave["config"]["trials"] == [
        digest(read(path / "inst-qwen4-replica-controls-h100.json.gz")),
        digest(costs),
    ]
    costs = read(path / "inst-qwen4-axes-h100.json.gz")
    arms, refs = ablations(model, costs["parent"], 264)
    assert costs["arms"] == arms and all(costs["paired"][k]["parent"] == ref for k, ref in refs.items())
    assert fuse["config"]["trials"] == [digest(costs)]
    assert fuse["config"]["probe"] == "axes"
    costs = read(path / "inst-qwen4-coupled-h100.json.gz")
    arms, refs = coupled(costs["parent"], 264)
    assert costs["arms"] == arms and all(costs["paired"][k]["parent"] == ref for k, ref in refs.items())
    costs = read(path / "inst-qwen4-tiles-h100.json.gz")
    arms, refs = tile_controls(model, costs["parent"], 264)
    assert costs["arms"] == arms and all(costs["paired"][k]["parent"] == ref for k, ref in refs.items())
    assert tiles["config"]["trials"] == [digest(costs)]
    assert tiles["config"]["probe"] == "tile-search"
    costs = read(path / "inst-qwen4-issuers-h100.json.gz")
    arms, refs = issuer_controls(model, costs["parent"], 264)
    assert costs["arms"] == arms and all(costs["paired"][k]["parent"] == ref for k, ref in refs.items())
    assert prefetch["config"]["trials"] == [digest(costs)] and prefetch["config"]["probe"] == "issue"
    costs = read(path / "inst-qwen4-movement-h100.json.gz")
    arms, refs = movement_controls(model, costs["parent"], 264)
    assert costs["arms"] == arms and all(costs["paired"][k]["parent"] == ref for k, ref in refs.items())
    assert transfers["config"]["trials"] == [digest(costs)] and transfers["config"]["probe"] == "movement"
    costs = read(path / "inst-qwen4-registers-h100.json.gz")
    resources = costs["resources"]
    arms, refs = register_controls(costs["parent"], resources["incumbent"], costs["sms"])
    assert costs["arms"] == arms and all(costs["paired"][k]["parent"] == ref for k, ref in refs.items())
    assert set(resources) == arms.keys() | {"incumbent"}
    assert budget["config"]["trials"] == [digest(costs)] and budget["config"]["probe"] == "registers"

    def by_pc(info):
        return {pc: (root, group) for group in info.values() for root, pc in group["sites"]}

    before = by_pc(resources["incumbent"])
    for key, policy in arms.items():
        after = by_pc(resources[key])
        assert after.keys() == before.keys()
        for pc, (root, values) in after.items():
            owner, prev = before[pc]
            assert owner == root and all(values[k] == prev[k] for k in ("threads", "blocks"))
            limit = policy["flow"][owner].get("registers", {}).get(pc)
            assert values["active"] > 0 and (limit is None or values["registers"] <= limit)

    waves = read(path / "inst-qwen4-waves-h100.json.gz")
    usage = waves["resources"]
    arms, refs = wave_controls(waves["parent"], usage["incumbent"], waves["sms"])
    assert waves["arms"] == arms and all(waves["paired"][k]["parent"] == v for k, v in refs.items())
    assert set(usage) == arms.keys() | {"incumbent"}
    assert grids["config"]["trials"] == [digest(waves)] and grids["config"]["probe"] == "privatize"
    reads = read(path / "inst-qwen4-reads-h100.json.gz")
    assert cache["config"]["trials"] == [digest(reads)] and cache["config"]["probe"] == "cache"
    assert memory["config"]["probe"] == "memory"
    timing = read(path / "inst-qwen4-timing-h100.json.gz")
    assert trigger["config"]["probe"] == "announce"
    assert trigger["config"]["trials"] == [digest(timing)]
    assert search["config"]["probe"] == "teams"
    for points, state in zip(search["config"]["groups"], search["states"], strict=True):
        first = state["isolate_from"]
        restart = int(next(iter(state["probes"])))
        assert state["probes"] == {str(restart): "trips"}
        for begin, end in ((0, first), (first, restart), (restart, len(state["rounds"]))):
            assert end - begin >= 3
            assert not any(r.get("promotion") for r in state["rounds"][end - 3 : end])
        screen = state["rounds"][restart]
        families = {
            screen["candidates"][key][0]
            for row in screen["screen"].values()
            for key in row["median_ms"]
            if key != "incumbent"
        }
        assert ("trips" in families) == (max(points) > 2048)
        assert families - {"trips"}
    controls = [f"teams-{i}" for i in range(4)]
    assert search["config"]["trials"] == [
        digest(read(path / f"inst-qwen4-{name}-h100.json.gz")) for name in controls
    ]
    assert binding["config"]["probe"] == "bind"
    reports = ["bind-0", "bind-1", "bind-2", "bind-3", "place-0", "place-3"]
    assert binding["config"]["trials"] == [
        digest(read(path / f"inst-qwen4-{name}-h100.json.gz")) for name in reports
    ]
    assert cutoff["config"]["probe"] == "refine"
    assert cutoff["config"]["trials"] == [
        digest(read(path / f"inst-qwen4-{name}-h100.json.gz")) for name in ("direct", "published")
    ]
    timing_arms, refs = timing_controls(timing["parent"], timing["sms"])
    assert timing["arms"] == timing_arms and all(timing["paired"][k]["parent"] == v for k, v in refs.items())
    probes, parents = read_controls(reads["parent"], grids["states"][-1]["profiles"][-1]["sms"])
    assert probes == reads["arms"] and all(reads["paired"][k]["parent"] == v for k, v in parents.items())
    for key, policy in arms.items():
        for pc, (owner, values) in by_pc(usage[key]).items():
            limit = policy["flow"][owner].get("registers", {}).get(pc)
            assert values["active"] > 0 and (limit is None or values["registers"] <= limit)
    changed = [c for c in resource_changes(waves) if c[0] == "pc48-fit"]
    assert len(changed) == 1 and changed[0][2:4] == (48, 40)
    assert changed[0][-2][-2:] == (4, 1) and changed[0][-1][-2:] == (3, 1)
    before = by_pc(usage["incumbent"])["48"][1]
    after = by_pc(usage["pc48-fit"])["48"][1]
    assert before["registers"] < after["registers"] and before["active"] > after["active"]
    assert after["blocks"] == before["blocks"] <= waves["sms"] * after["active"]
    probe = dict(waves["parent"], flow={})
    families = {m.kind for m in choices(model, probe, search["states"][-1]["profiles"][0])}
    assert {"privatize", "vote", "publish-pairs", "reuse-query", "read", "bind"} <= families
    assert partition_coverage(model, (search,)) == (467, 104, 19)
    assert partition_coverage(model, (trigger, cutoff, binding)) == (953, 254, 25)
    for label, run in (
        ("fuse-", fuse),
        ("prefetch-", prefetch),
        ("budget-", budget),
        ("memory-", memory),
        ("trigger-", trigger),
        ("cutoff-", cutoff),
        ("binding-", binding),
        ("", search),
    ):
        report = read(path / f"inst-qwen4-{label}exposure-h100.json.gz")
        assert report["policy"] == digest(run["validation"]["policy"])
        assert report["checkpoint"] == run["checkpoint"] and report["backend"] == run["config"]["backend"]
        for n, row in report["profiles"].items():
            j = next(j for j, g in enumerate(run["config"]["groups"]) if int(n) in g)
            for key, policy in [("parent", run["initial"][j]), ("chosen", run["states"][j]["best"])]:
                assert row[key]["cost"] == exposure_costs(row[key]["samples"], policy)
    study = read(path / "inst-qwen4-isolate-h100.json.gz")
    evidence.validate(study, fuse["config"]["backend"], fuse["checkpoint"])
    assert study["parent"] == fuse["peers"][-1]
    arms, refs = isolate_fields(study["parent"], fuse["states"][-1]["best"])
    assert study["arms"] == arms and len(arms) == 7
    for key, parent in refs.items():
        assert study["paired"][key] == dict(parent=parent, rows=paired(study["rows"], key, parent))
    study = read(path / "inst-qwen4-site-costs-h100.json.gz")
    evidence.validate(study, prefetch["config"]["backend"], prefetch["checkpoint"])
    old, arms, refs = factor_restart(prefetch, 0)
    assert study["dense"] and study["parent"] == old and study["arms"] == arms
    assert set(study["rows"]) == {"16", "256", "1024"} and len(arms) == 15
    for k, ref in refs.items():
        assert study["paired"][k] == dict(parent=ref, rows=paired(study["rows"], k, ref))
    for region in (0, 2, 3):
        study = read(path / f"inst-qwen4-marginals-{region}-h100.json.gz")
        evidence.validate(study, cutoff["config"]["backend"], cutoff["checkpoint"])
        source, options, refs = marginals(cutoff, region)
        assert source == study["parent"] and options == study["arms"]
        assert list(map(int, study["rows"])) == cutoff["config"]["groups"][region]
        assert study["dense"] == (region == 0)
        for k, ref in refs.items():
            assert study["paired"][k] == dict(parent=ref, rows=paired(study["rows"], k, ref))
        against_full = {
            n: {field: dict(row[field], incumbent=row[field]["full"]) for field in ("samples", "median_ms")}
            for n, row in study["rows"].items()
        }
        assert not any(confirmed(against_full, k, cutoff["config"]["gain"]) for k in options)
    study = read(path / "inst-qwen4-joint-costs-h100.json.gz")
    evidence.validate(study, memory["config"]["backend"], memory["checkpoint"])
    old, arms, refs = factor_first(memory, 3)
    assert not study["dense"] and study["parent"] == old and study["arms"] == arms
    assert set(study["rows"]) == {"524288", "786432", "1048511"} and len(arms) == 63
    for k, ref in refs.items():
        assert study["paired"][k] == dict(parent=ref, rows=paired(study["rows"], k, ref))
    full = max(arms, key=lambda k: len(k.split("+")))
    versus_full = {
        n: {field: dict(row[field], incumbent=row[field][full]) for field in ("samples", "median_ms")}
        for n, row in study["rows"].items()
    }
    assert not any(confirmed(versus_full, key, memory["config"]["gain"]) for key in arms)
    layout = read(path / "inst-qwen4-columns-h100.json.gz")
    assert layout["backend"] == fuse["config"]["backend"] and layout["checkpoint"] == fuse["checkpoint"]
    assert layout["policy"] == digest(wave["validation"]["policy"])
    assert layout["rows"].keys() == wave["validation"]["rows"].keys()
    for v in layout["rows"].values():
        assert v["exact_logits"] and all(
            len(t) == layout["repeats"] and min(t) > 0 for t in v["samples"].values()
        )
    assert layout["paired"] == paired(layout["rows"], "reversed", "original")
    archive_version = exchange["config"]["backend"]
    connections = read(path / "inst-qwen4-connections-h100.json.gz")
    assert connections["backend"] == archive_version and connections["checkpoint"] == search["checkpoint"]
    assert set(connections["arms"]) == set(connections["paired"])
    assert len(connections["arms"]) == 15
    for key, effect in connections["paired"].items():
        if key.startswith("queues"):
            assert effect["parent"] == "static"
        elif key == "atomic":
            assert effect["parent"] == "named"
        else:
            assert effect["parent"] == "incumbent"
        assert paired(connections["rows"], key, effect["parent"]) == effect["rows"]
        for r in connections["rows"].values():
            assert len(r["samples"][key]) == connections["repeats"]
            assert r["exact_logits"][key] and r["matching_tokens"][key] == connections["steps"]
    for name, count, source, emitter in (
        ("spans", 33, exchange, ownership),
        ("cuts", 36, ownership, stripes),
        ("masks", 12, ownership, masks),
        ("replica-controls", 39, radix, replicas),
        ("interactions", 41, replicas, replicas),
        ("axes", 37, wave, fuse),
        ("coupled", 47, fuse, fuse),
        ("tiles", 42, fuse, tiles),
        ("issuers", 30, tiles, prefetch),
        ("movement", 42, prefetch, transfers),
        ("registers", len(resources) - 1, transfers, budget),
        ("queue-costs", 42, budget, budget),
        ("waves", 96, budget, grids),
        ("reads", 47, grids, cache),
        ("timing", 45, memory, trigger),
        ("direct", 22, trigger, cutoff),
        ("published", 21, trigger, cutoff),
        *((label, None, cutoff, binding) for label in reports),
        *((label, None, binding, search) for label in controls),
        *((f"trips-{i}", 3, search, search) for i in (2, 3)),
    ):
        trials = read(path / f"inst-qwen4-{name}-h100.json.gz")
        assert (
            trials["checkpoint"] == search["checkpoint"]
            and trials["backend"] == emitter["config"]["backend"]
        )
        if any(
            emitter is run
            for run in (replicas, fuse, tiles, prefetch, transfers, budget, grids, cache, trigger, cutoff)
        ) or name in ("bind-1", "bind-3", "teams-1", "teams-3"):
            evidence.validate(trials, emitter["config"]["backend"], search["checkpoint"])
            trace = read(path / f"inst-qwen4-{name}-signals-h100.json.gz")
            assert trace["trials"] == digest(trials) and trace["uuid"] == trials["uuid"]
            assert trace["deltas"] == list(deltas(trials, trace["profiles"]))
            for profile in trace["profiles"].values():
                assert profile["rows"].keys() == trials["rows"].keys()
                for samples in profile["rows"].values():
                    assert len(samples) == trace["repeats"]
                    for sample in samples:
                        assert 0 <= sample["active_edges"] <= profile["pdl"]
                        assert sample["pdl_us"] >= 0 and 0 <= sample["idle"] <= sample["span"]
        reference = (
            source["peers"][-1]
            if name in ("interactions", "coupled", "issuers", "registers", "queue-costs", "reads")
            else source["validation"]["policy"][-1][1]
        )
        if name.startswith("trips-"):
            region = int(name[-1])
            evidence.validate(trials, emitter["config"]["backend"], search["checkpoint"])
            assert list(map(int, trials["rows"])) == search["config"]["groups"][region]
            reference = search["peers"][region]
            opts, refs = isolate_fields(reference, search["validation"]["policy"][region][1])
            assert trials["arms"] == opts
            assert all(trials["paired"][k]["parent"] == v for k, v in refs.items())
        if name in reports or name in controls:
            region = int(name[-1])
            reference = source["validation"]["policy"][region][1]
            calls = compile_graph(model, {k: v for k, v in reference.items() if k != "flow"})
            dense = region == 0
            if name in controls:
                opts, refs = team_controls(reference, trials["sms"])
            elif name.startswith("bind-"):
                opts, refs = binding_controls(calls, reference, trials["sms"], dense)
            else:
                opts, refs = binding_sites(calls, reference)
            evidence.validate(trials, emitter["config"]["backend"], search["checkpoint"])
            assert list(map(int, trials["rows"])) == search["config"]["groups"][region]
            assert trials["dense"] == dense and trials["arms"] == opts
            assert trials["resources"].keys() == opts.keys() | {"incumbent"}
            assert all(trials["paired"][k]["parent"] == v for k, v in refs.items())
            if name == "bind-3":
                changes = resource_changes(trials, reference="pc308-runtime")
                [(old, new)] = [(a, b) for arm, _, pc, _, a, b in changes if arm == "pc308-s" and pc == 308]
                assert old[2:] == (72, 0, 33380, 1, 1) and new[2:] == (40, 0, 16932, 3, 1)
            count = len(opts)
        if name in ("direct", "published"):
            reference = source["validation"]["policy"][1 if name == "direct" else -1][1]
            opts, refs = rank_controls(reference, source["states"][-1]["profiles"][-1]["sms"], name == "direct")
            assert trials["arms"] == opts
            assert all(trials["paired"][k]["parent"] == v for k, v in refs.items())
        assert trials["parent"] == reference
        if name == "queue-costs":
            arms, refs = queue_controls(reference, source["states"][-1]["profiles"][-1]["sms"])
            assert trials["arms"] == arms
            assert all(trials["paired"][k]["parent"] == v for k, v in refs.items())
        assert len(trials["arms"]) == count and set(trials["arms"]) == set(trials["paired"])
        for key, effect in trials["paired"].items():
            assert paired(trials["rows"], key, effect["parent"]) == effect["rows"]
            for row in trials["rows"].values():
                assert len(row["samples"][key]) == trials["repeats"]
                assert row["exact_logits"][key] and row["matching_tokens"][key] == trials["steps"]
    lift = read(path / "inst-qwen4-lift-h100.json.gz")
    previous = read(path / "inst-qwen4-previous-h100.json.gz")
    assert search["config"]["exchange"]
    assert masks["config"]["probe"] == "mask"
    for run, source in (
        (lift, previous),
        (exchange, lift),
        (ownership, exchange),
        (stripes, ownership),
        (masks, stripes),
        (radix, masks),
        (replicas, radix),
        (wave, replicas),
        (fuse, wave),
        (tiles, fuse),
        (prefetch, tiles),
        (transfers, prefetch),
        (budget, transfers),
        (grids, budget),
        (cache, grids),
        (memory, cache),
        (trigger, memory),
        (cutoff, trigger),
        (binding, cutoff),
        (search, binding),
    ):
        baseline = previous if run is exchange else source
        if run is lift or run is exchange:
            assert run["config"]["backend"] == archive_version
        assert run["checkpoint"] == source["checkpoint"]
        assert run["config"]["parent"] == digest(baseline["validation"]["policy"])
        assert run["config"]["initial"] == digest(run["initial"])
        assert run["initial"] == [s["best"] for s in source["states"]]
        assert [n for n, *_ in timeline(run)] == list(map(int, run["validation"]["rows"]))
        for region, (start, state) in enumerate(zip(run["initial"], run["states"], strict=True)):
            assert state["stop"] == "plateau" and state["stale"] >= 3
            if run is memory or run is trigger or run is binding or run is search or (run is cutoff and region > 0):
                first = state["rounds"][0]
                tested = next(iter(first["screen"].values()))["median_ms"]
                assert any(
                    kind == run["config"]["probe"] and key in tested
                    for key, (kind, _) in first["candidates"].items()
                )
            if run is masks:
                first = state["rounds"][0]
                screened = next(iter(first["screen"].values()))["median_ms"]
                widths = {
                    cfg["mask_tiles"]
                    for key, (kind, cfg) in first["candidates"].items()
                    if kind == "mask" and key in screened
                }
                assert widths == ({1, 2, 4, 8, 16} if region else set())
            if run is not lift:
                pivot = state["isolate_from"]
                assert 3 <= pivot <= len(state["rounds"]) - 3
                assert not any(r.get("promotion") for r in state["rounds"][pivot - 3 : pivot])
            assert not any(r.get("promotion") for r in state["rounds"][-3:])
            expected = start
            for i, r in enumerate(state["rounds"]):
                if "peers" in run and i == state["isolate_from"]:
                    assert expected == run["peers"][region]
                for label in ("screen", "confirmation"):
                    for row in r.get(label, {}).values():
                        assert all(row["exact_logits"].values())
                winner = r.get("promotion")
                if winner:
                    assert confirmed(r["confirmation"], winner, run["config"]["gain"])
                    expected = r["candidates"][winner][1]
            assert state["best"] == expected
        assert [p for _, p in run["validation"]["policy"]] == [s["best"] for s in run["states"]]
        for row in run["validation"]["rows"].values():
            assert row["exact_logits"]["chosen"] and row["matching_tokens"]["chosen"] == 16
    result = search["validation"]
    layouts = read(path / "inst-qwen4-layout-h100.json.gz")
    assert layouts["backend"] == flow_version() and layouts["tile_widths"]
    assert layouts["policy"] == options_for_window(result["policy"])
    prior_layout = read(path / "inst-qwen4-binding-layout-h100.json.gz")
    assert prior_layout["backend"] == binding["config"]["backend"]
    assert prior_layout["policy"] == options_for_window(binding["validation"]["policy"])
    prior_layout = read(path / "inst-qwen4-cutoff-layout-h100.json.gz")
    assert prior_layout["backend"] == cutoff["config"]["backend"]
    assert prior_layout["policy"] == options_for_window(cutoff["validation"]["policy"])
    prior_layout = read(path / "inst-qwen4-trigger-layout-h100.json.gz")
    assert prior_layout["backend"] == trigger["config"]["backend"]
    assert prior_layout["policy"] == options_for_window(trigger["validation"]["policy"])
    prior_layout = read(path / "inst-qwen4-memory-layout-h100.json.gz")
    assert prior_layout["backend"] == memory["config"]["backend"]
    assert prior_layout["policy"] == options_for_window(memory["validation"]["policy"])
    prior_layout = read(path / "inst-qwen4-budget-layout-h100.json.gz")
    assert prior_layout["backend"] == budget["config"]["backend"]
    assert prior_layout["policy"] == options_for_window(budget["validation"]["policy"])
    prior_layout = read(path / "inst-qwen4-prefetch-layout-h100.json.gz")
    assert prior_layout["backend"] == prefetch["config"]["backend"]
    assert prior_layout["policy"] == options_for_window(prefetch["validation"]["policy"])
    prior_layout = read(path / "inst-qwen4-fuse-layout-h100.json.gz")
    assert prior_layout["backend"] == fuse["config"]["backend"]
    assert prior_layout["policy"] == options_for_window(fuse["validation"]["policy"])
    sizing = prior_layout["widths"]["8"]["resized"]["incumbent"]
    assert any(c["before"] == 21 and c["after"] < 21 and c["rows"] == 248320 for c in sizing)
    assert set(placements()) == {2, 3, 4, 6, 8}
    for item in layouts["widths"].values():
        assert item["stop"] in ("exhausted", "plateau")
        parent = {}
        for step in item["rounds"]:
            assert not set(step["configs"]).intersection(item.get("infeasible", {}))
            if winner := step["promotion"]:
                assert confirmed(step["confirmation"], winner, layouts["gain"])
                parent = step["configs"][winner]
        win = confirmed(item["validation"], "chosen", layouts["gain"])
        assert item["chosen"] == (parent if win else {})
    for name in ("full-window", "holdout"):
        r = read(path / f"inst-qwen4-{name}-h100.json.gz")
        assert r["warp"]["policy"] == r["warp_window"]["policy"] == result["policy"]
        assert r["warp"]["backend"] == r["warp_window"]["backend"] == flow_version()
        assert r["warp_window"]["placements"] == {str(k): v for k, v in placements().items()}
        for width, changes in r["warp_window"]["resized"].items():
            assert int(width) in placements()
            assert all(c["before"] != c["after"] and 0 < c["after"] <= 32 for c in changes)
        assert r["summary"]["vllm"] == compare(r["warp"], r["vllm"])
        assert r["summary"]["verified"] == compare(r["warp_window"], r["vllm_window"], mode="verified")
        assert r["summary"]["verified_vs_direct"] == compare(r["warp_window"], r["vllm"], mode="mixed")
        for a, b in zip(r["warp"]["results"], r["warp_window"]["results"], strict=True):
            assert a["sequences"] == b["sequences"] and a["consistent"] and b["consistent"]
            for trial in b["samples"]:
                assert sum(k for _, k in trial["commits"]) == r["warp"]["steps"]
                assert all(0 < k <= w for w, k in trial["commits"])
        for label, source in (
            ("exchange", exchange),
            ("ownership", ownership),
            ("radix", radix),
            ("wave", wave),
            ("fuse", fuse),
            ("prefetch", prefetch),
            ("budget", budget),
            ("memory", memory),
            ("trigger", trigger),
            ("cutoff", cutoff),
            ("binding", binding),
        ):
            prior = read(path / f"inst-qwen4-{label}-{name}-h100.json.gz")
            assert prior["warp"]["policy"] == source["validation"]["policy"]
            assert prior["vllm"] == r["vllm"] and prior["vllm_window"] == r["vllm_window"]
            for old, current in zip(prior["warp"]["results"], r["warp"]["results"], strict=True):
                assert old["prompt_sha256"] == current["prompt_sha256"]
                assert old["sequences"] == current["sequences"]
        if name == "full-window":
            before = read(path / "inst-qwen4-previous-window-h100.json.gz")
            assert before["vllm"] == r["vllm"]
            assert before["warp"]["policy"] == previous["validation"]["policy"]
            for old, current in zip(before["warp"]["results"], r["warp"]["results"], strict=True):
                assert old["prompt_sha256"] == current["prompt_sha256"]
                assert old["sequences"] == current["sequences"]
            assert [a["prompt"] for a in r["warp"]["results"]] == list(map(int, result["rows"]))
            assert r["warp"]["results"][-1]["prompt"] + r["warp"]["steps"] + 1 == 1 << 20
    print("Verified full-window archives")


def check_lowering(lib, stream):
    model = shapes(2052)
    pc = next(c.first for c in compile_graph(model, {}) if c.n == 12352)
    model.lib = lib

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    pos = torch.zeros(2, device="cuda", dtype=torch.int)
    model.state = dict(position=pos, history=torch.arange(4, device="cuda", dtype=torch.int))
    model.pos = 0
    snap = Rewind(model)
    snap.resident(False)
    pos.fill_(7)
    snap.resident(True)
    snap.rewind(model)
    assert not pos.any()
    values = rand(257, 512, 8)
    prob = rand(16, 2176)
    partial = torch.empty(2 * 16 * 2052 + prob.numel(), dtype=prob.dtype, device="cuda")
    active = partial[-prob.numel() :].view_as(prob)
    output = rand(4096)
    ops = (pos, pos, rand(16, 512), pos, output, partial, pos, values)
    fold = Call("window128", None, 128, 32, 0, 1, operands=ops)
    folds = [
        dict(link="carry", warps=w, terms=k, atomic=a, convert=c, broadcast=b)
        for w, k, a, c, b in (
            (2, 32, False, False, False),
            (4, 64, True, True, False),
            (4, 64, False, True, False),
            (3, 128, False, False, True),
            (8, 32, True, True, True),
            (16, 32, False, False, False),
        )
    ]
    weight = rand(16, 2048) / 256
    weight[::2, ::31] = 0
    weight[::3, ::29] = -1
    dot = Call("mv2048", None, 16, 32, pc, pc + 4, operands=(weight, rand(2048), rand(16)), n=16)
    dots = [dict(packet=True, band=b, early=e, warps=2) for b in (108, 110) for e in (True, False)]
    dots.extend(dict(dots[0], weight_read=mode) for mode in traffic.POLICIES[1:])
    dots.extend(
        dict(packet=True, band=108, early=True, warps=2, registers={str(pc): n}) for n in (40, 64, 80)
    )
    programs = set()
    for call, plans in ((dot, dots), (fold, folds)):
        for plan in plans:
            lower(model, [call], plan, programs)
    build(programs)
    expected = torch.empty_like(dot.operands[2])
    lib.bind("mv2048", 16, 32, weight, dot.operands[1], expected, n=16)(stream)
    for plan in dots:
        dot.operands[2].fill_(torch.nan)
        lower(model, [dot], plan, None).invoke(stream)
        assert torch.equal(dot.operands[2], expected), plan
    expected = torch.empty_like(output)
    ref = lib.bind("window128", 128, 32, *ops[:4], expected, *ops[5:])
    kernels = [lower(model, [fold], plan, None) for plan in folds]
    for p in (1, 31, 64, 65, 255, 256, 257, 1024, 2047, 2048, 2049, 2050, 2051, 2052, 1048575, 1048576):
        pos.fill_(p - 1)
        active.copy_(prob)
        active[:, 2048 + p % 4 if p > 2051 else p :].zero_()
        ref(stream)
        for plan, kernel in zip(folds, kernels, strict=True):
            output.fill_(torch.nan)
            kernel.invoke(stream)
            assert torch.equal(output, expected), (p, plan)


def check_bound_selection(lib, stream, scores, pos, ids, scratch):
    model = shapes(2052)
    model.lib = lib
    # The same physical launches must support the direct path, the last
    # arriving CTA, ties and reuse of the counters across the crossover.
    hist = Call("histogram", None, 64, 512, 0, 1, s=8192, operands=(scores, pos, scratch))
    scan = Call(
        "select_live1pairs", None, 512, 512, 1, 2, s=8192, n=4, flags=4, operands=(scores, pos, ids, scratch)
    )
    trial = dict(link="indexed", bind=["n", "s", "flags"])
    source = set()
    for c in (hist, scan):
        lower(model, [c], trial, source)
    build(source)
    compiled = [lower(model, [c], trial, None) for c in (hist, scan)]
    assert all(index_stage(c) for c in compiled)
    for n in (513, 8192, 8193, 262144, 8192, 1024):
        pos[0] = 4 * n - 1
        scores[:n].zero_()
        scores[:n:3] = 1.0
        scores[:n:7] = 2.0
        ids.fill_(-1)
        for launch in compiled:
            launch.invoke(stream)
        assert torch.equal(ids, scores[:n].topk(512, sorted=False).indices), n
        assert not scratch[:513].any() and not model.flow_workspace.any()


def gpu():
    torch.manual_seed(9024)
    original = Library()
    lib = Library(index=True)
    stream = torch.cuda.current_stream().cuda_stream
    check_lowering(original, stream)
    check_fp8(original, stream)
    check_axes(original, stream)
    check_history(original, stream)
    check_strided_scan(original, stream)
    scratch = torch.zeros(1536 + 2 * 262144, device="cuda", dtype=torch.int)
    cache = torch.randn((4 + 262144, 128), device="cuda", dtype=torch.bfloat16)
    q = torch.randn((4, 128), device="cuda", dtype=torch.bfloat16)
    pos = torch.zeros(2, device="cuda", dtype=torch.int)
    scores = torch.empty(262144, device="cuda")
    reference = torch.empty_like(scores)
    ids = torch.empty(512, device="cuda", dtype=torch.int)
    check_bound_selection(lib, stream, scores, pos, ids, scratch)
    qq, kk = columns(q), columns(cache)
    for n in (513, 1024, 2049, 8192, 8193, 65535, 262144):
        pos[0] = n * 4 - 1
        original.bind("group_scores", (n + 3) // 4, 128, q, cache, pos, reference, n=n)(stream)
        wanted = reference[:n].topk(512, sorted=False).indices
        original.bind("group_scores", (n + 3) // 4, 128, qq, kk, pos, scores, n=n, s=1)(stream)
        assert torch.equal(scores[:n], reference[:n])
        for lanes in (4, 8, 16, 32):
            scores.fill_(float("nan"))
            lib.bind(f"index{lanes}", 1056, 128, qq, kk, pos, scores, scratch, n=1)(stream)
            assert torch.equal(scores[:n], reference[:n]), (n, lanes)
            lib.bind("select_live", 512, 512, scores, pos, ids, scratch)(stream)
            assert torch.equal(ids, wanted) and not scratch[:513].any()
            for rows in (2, 4):
                scores.fill_(float("nan"))
                lib.bind(f"index{lanes}x{rows}", 132, 64 * rows, qq, kk, pos, scores, scratch, n=1)(stream)
                assert torch.equal(scores[:n], reference[:n]), (n, lanes, rows)
                if n < scores.numel():
                    assert scores[n].isnan()
                lib.bind("select_live4pairs", 128, 512, scores, pos, ids, scratch)(stream)
                assert torch.equal(ids, wanted) and not scratch[:513].any()
            for rows in (1, 2, 4):
                for suffix in ("", *traffic.INDEX[1:]):
                    scores.fill_(float("nan"))
                    name = f"index{lanes}" + (f"x{rows}" if rows > 1 else "") + "local"
                    lib.bind(name + suffix, 396, 192, qq, kk, pos, scores, scratch, n=1, flags=4)(stream)
                    assert torch.equal(scores[:n], reference[:n])
                    if n < scores.numel():
                        assert scores[n].isnan()
                    lib.bind("select_live4votes", 128, 512, scores, pos, ids, scratch)(stream)
                    assert torch.equal(ids, wanted) and not scratch[:513].any()
            for direct, hist in ((0, 0), (0, 132), (8192, 64)):
                lib.bind(
                    f"index{lanes}",
                    1056,
                    128,
                    q,
                    cache,
                    pos,
                    scores,
                    scratch,
                    s=direct,
                    flags=4 if hist else 0,
                )(stream)
                if hist:
                    lib.bind("histogram", hist, 512, scores, pos, scratch, s=direct)(stream)
                lib.bind("select_live", 512, 512, scores, pos, ids, scratch, s=direct)(stream)
                assert torch.equal(scores[:n], reference[:n]), (n, lanes)
                assert torch.equal(ids, wanted), (n, lanes, hist)
                assert not scratch[:513].any()
        # Unpermuted input and the direct bypass, including a final
        # partial CTA. No counts may survive to the next repetition.
        lib.bind("index8local", 264, 320, q, cache, pos, scores, scratch, s=8192)(stream)
        lib.bind("select_livescan", 512, 512, scores, pos, ids, scratch, s=8192)(stream)
        assert torch.equal(scores[:n], reference[:n]) and torch.equal(ids, wanted)
        assert not scratch[:513].any()
    # Reuse the exact buffers across arrivals. Exercise clamped bins,
    # zero cutoffs, partial masks and the direct/long crossover.
    for n in (513, 1024, 1025, 2049, 4097, 8192, 8193, 65535, 262143, 262144):
        pos[0] = 4 * n - 1
        for level in (0, 1, 2, 3):
            if level == 0:
                scores.zero_()
            elif level == 1:
                scores.random_(0, 64)
            else:
                scores.uniform_(0, 1)
                scores.mul_(1.0e-9 if level == 2 else 10000.0)
            wanted = scores[:n].topk(512, sorted=False).indices
            for batch in (1, 2, 4, 8, 16):
                for limit in {0, 8192} if n <= 8192 else (8192,):
                    for columns_, suffix in (
                        (0, ""),
                        (batch, ""),
                        (16, ""),
                        (0, "pairs"),
                        (batch, "scan"),
                        (0, "votes"),
                    ):
                        ids.fill_(-1)
                        lib.bind("histogram", 64, 512, scores, pos, scratch, s=limit)(stream)
                        lib.bind(
                            f"select_live{batch}{suffix}",
                            512 // batch,
                            512,
                            scores,
                            pos,
                            ids,
                            scratch,
                            s=limit,
                            n=columns_ or 0,
                        )(stream)
                        assert torch.equal(ids, wanted), (n, level, batch, limit, columns_)
                        assert not scratch[:513].any()
            # The local and last-writer paths use the same digit fold.
            # Exercise the saturated bins, a zero cutoff and partial tiles.
            for flags in (4, 8, 12, 16, 28):
                for limit in (0, 8192) if n <= 8192 else (8192,):
                    ids.fill_(-1)
                    lib.bind("histogram", 64, 512, scores, pos, scratch, s=limit)(stream)
                    lib.bind(
                        "select_live4votes", 128, 512, scores, pos, ids, scratch, s=limit, flags=flags
                    )(stream)
                    assert torch.equal(ids, wanted), (n, level, flags, limit)
                    assert not scratch[:513].any()
    # When some positive scores and only part of the tied zeroes fit,
    # padding at the end of a stripe can never own a result.
    for n in (513, 1529, 8192):
        pos[0] = n * 4 - 1
        for positives in (1, 511, 512, 513):
            scores.zero_()
            scores[:positives] = 1.0
            wanted = scores[:n].topk(512, sorted=False).indices
            ids.fill_(-1)
            lib.bind("select_live", 512, 512, scores, pos, ids, scratch, s=8192, flags=12)(stream)
            assert torch.equal(ids, wanted), (n, positives)
    # One whole output tile in a single block plus boundary ties at
    # scattered group IDs. No small per-block shortlist may truncate it.
    pos[0] = 1048575
    for population in (511, 512, 513, 1024):
        scores.zero_()
        scores[512 : 512 + population] = 1.0
        scores[7::65536] = 1.0
        lib.bind("histogram", 32, 512, scores, pos, scratch)(stream)
        lib.bind("select_live4pairs", 128, 512, scores, pos, ids, scratch)(stream)
        assert torch.equal(ids, scores.topk(512, sorted=False).indices)
        assert not scratch[:513].any()
    # Force an overflow bin with exact boundary ties in multiple blocks.
    for n in (1025, 1537, 262144):
        pos[0] = n * 4 - 1
        scores.zero_()
        scores[:n:4096] = 1
        lib.bind("histogram", 32, 512, scores, pos, scratch)(stream)
        lib.bind("select_live", 512, 512, scores, pos, ids, scratch)(stream)
        assert torch.equal(ids, scores[:n].topk(512, sorted=False).indices)
        assert not scratch[:513].any()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    cpu()
    if args.archive:
        audit_archive()
    if args.gpu:
        gpu()
    print("Qwen4 full-flow checks passed")
