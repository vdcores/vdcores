"""Check cut legality, unblocked warp jobs, counter reuse and exact live top-k."""

import argparse
import sys
from dataclasses import replace
from random import Random

import torch
from warp_qwen4_check import FACTORY, shapes
from warp_qwen4_connections import paired

sys.path.insert(0, str(FACTORY))
from inst_evolve import digest
from qwen4 import span
from qwen4.compare import compare
from qwen4.converge import confirmed
from qwen4.cuda import Library, flow_version
from qwen4.exchange import exchanges, frontiers, isolate, transplant
from qwen4.explore import Move, edit_distance, neighbors, rebind, restart_axes
from qwen4.flow import Phase, build, early_inputs, emit, lower, resolve
from qwen4.flow_report import timeline
from qwen4.packets import choose_band, constant
from qwen4.prefix import Rewind
from qwen4.ready import Slice, Work, layers, split
from qwen4.ready import plan as plan_ranges
from qwen4.runtime import Call, compile_graph
from qwen4.tune import read
from qwen4.window import Lookup, accept, placements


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
    # A fully split import, with an old assignment crossing the new cut.
    old = compile_graph(model, {})
    start = next(c.first for c in old if c.name == "combine")
    imported = dict(flow={str(start): dict(length=2)})
    bindings = {}
    for move in rebind(model, imported, old, {}, 132):
        bindings.setdefault(move.kind, move.apply(imported))
    assert bindings.keys() == {"local", "interleave"}
    for link, plan in bindings.items():
        assert str(start) not in plan["flow"] and len(plan["flow"]) == 40
        mapped = compile_graph(model, {k: v for k, v in plan.items() if k != "flow"})
        for i, c in enumerate(mapped):
            if str(c.first) in plan["flow"]:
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


def cpu():
    check_spans()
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


def audit_archive():
    path = FACTORY / "results"
    search = read(path / "inst-qwen4-flow-h100.json.gz")
    assert search["config"]["backend"] == flow_version()
    exchange = read(path / "inst-qwen4-exchange-h100.json.gz")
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
    trials = read(path / "inst-qwen4-spans-h100.json.gz")
    assert trials["checkpoint"] == search["checkpoint"] and trials["backend"] == flow_version()
    assert trials["parent"] == exchange["validation"]["policy"][-1][1]
    assert len(trials["arms"]) == 33 and set(trials["arms"]) == set(trials["paired"])
    for key, effect in trials["paired"].items():
        assert paired(trials["rows"], key, effect["parent"]) == effect["rows"]
        for row in trials["rows"].values():
            assert len(row["samples"][key]) == trials["repeats"]
            assert row["exact_logits"][key] and row["matching_tokens"][key] == trials["steps"]
    lift = read(path / "inst-qwen4-lift-h100.json.gz")
    previous = read(path / "inst-qwen4-previous-h100.json.gz")
    assert search["config"]["exchange"]
    for run, source in ((lift, previous), (exchange, lift), (search, exchange)):
        baseline = exchange if run is search else previous
        assert run["config"]["backend"] == (flow_version() if run is search else archive_version)
        assert run["config"]["parent"] == digest(baseline["validation"]["policy"])
        assert run["initial"] == [s["best"] for s in source["states"]]
        assert [n for n, *_ in timeline(run)] == list(map(int, run["validation"]["rows"]))
        for region, (start, state) in enumerate(zip(run["initial"], run["states"], strict=True)):
            assert state["stop"] == "plateau" and state["stale"] >= 3
            if run is not lift:
                pivot = state["isolate_from"]
                assert 3 <= pivot <= len(state["rounds"]) - 3
                assert not any(r.get("promotion") for r in state["rounds"][pivot - 3 : pivot])
            assert not any(r.get("promotion") for r in state["rounds"][-3:])
            expected = start
            for i, r in enumerate(state["rounds"]):
                if run is search and i == state["isolate_from"]:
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
    assert layouts["backend"] == flow_version()
    assert set(placements()) == {2, 3, 4, 6, 8}
    for item in layouts["widths"].values():
        assert item["stop"] in ("exhausted", "plateau")
        parent = {}
        for step in item["rounds"]:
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
        assert r["summary"]["vllm"] == compare(r["warp"], r["vllm"])
        assert r["summary"]["verified"] == compare(r["warp_window"], r["vllm_window"], mode="verified")
        assert r["summary"]["verified_vs_direct"] == compare(r["warp_window"], r["vllm"], mode="mixed")
        for a, b in zip(r["warp"]["results"], r["warp_window"]["results"], strict=True):
            assert a["sequences"] == b["sequences"] and a["consistent"] and b["consistent"]
            for trial in b["samples"]:
                assert sum(k for _, k in trial["commits"]) == r["warp"]["steps"]
                assert all(0 < k <= w for w, k in trial["commits"])
        prior = read(path / f"inst-qwen4-exchange-{name}-h100.json.gz")
        assert prior["warp"]["policy"] == exchange["validation"]["policy"]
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


def gpu():
    torch.manual_seed(9024)
    original = Library()
    lib = Library(index=True)
    stream = torch.cuda.current_stream().cuda_stream
    check_lowering(original, stream)
    check_fp8(original, stream)
    scratch = torch.zeros(9216, device="cuda", dtype=torch.int)
    cache = torch.randn((4 + 262144, 128), device="cuda", dtype=torch.bfloat16)
    q = torch.randn((4, 128), device="cuda", dtype=torch.bfloat16)
    pos = torch.zeros(2, device="cuda", dtype=torch.int)
    scores = torch.empty(262144, device="cuda")
    reference = torch.empty_like(scores)
    ids = torch.empty(512, device="cuda", dtype=torch.int)
    for n in (513, 1024, 2049, 8192, 8193, 65535, 262144):
        pos[0] = n * 4 - 1
        original.bind("group_scores", (n + 3) // 4, 128, q, cache, pos, reference, n=n)(stream)
        wanted = reference[:n].topk(512, sorted=False).indices
        for lanes in (4, 8, 16, 32):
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
