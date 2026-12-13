"""Check cut legality, unblocked warp jobs, counter reuse and exact live top-k."""

import argparse
import sys

import torch
from warp_qwen4_check import FACTORY, shapes

sys.path.insert(0, str(FACTORY))
from qwen4.compare import compare
from qwen4.converge import confirmed
from qwen4.cuda import Library, flow_version
from qwen4.flow import Phase, emit, resolve
from qwen4.ready import Slice, Work, layers, plan, split
from qwen4.runtime import compile_graph
from qwen4.tune import read
from qwen4.window import Lookup, accept, placements


def cpu():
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
    p = read(FACTORY / "results/inst-qwen4-converged-h100.json.gz")["validation"][
        "policy"
    ][0][1]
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
    i = next(i for i, c in enumerate(calls) if c.n == 1281)
    stages = list(plan(m, calls[i : i + 2], dict(warps=3, slack=0)))
    assert len(stages) == 2 and all(c.threads == 96 for g, _ in stages for c in g)
    assert {c.name for c in stages[0][0]} == {"mv2048_stage", "quant"}
    assert {c.name for c in stages[1][0]} == {"route", "shared_act"}
    assert sum(b - a for _, d in stages for a, b in d["spans"]) == 1281 + 16 + 1 + 16
    for invalid in [dict(queues={"0": 3}), dict(queues={"0": 2}, stripes=3)]:
        try:
            resolve(m, calls[i : i + 1], invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted invalid ticket layout")
    f = Phase("dot", 40, 128, 0, quantum=2, stripes=4)
    assert "claim(" in emit((f,), "none")
    assert "rendezvous(" in emit((f, f), "atomic")
    assert "this_grid" in emit((f, f), "grid")
    assert accept([0, 1, 2], [1, 3, 4]) == [1, 3]
    assert accept([0, 1, 2], [4, 3, 2]) == [4]
    assert accept([0, 1, 2], [1, 2, 7]) == [1, 2, 7]
    assert Lookup([5, 9, 1] * 4).propose(4) == [1, 5, 9, 1]
    assert Lookup([1, 2, 1, 3, 1]).propose(4, 0.9) == [1]
    assert Lookup([5, 9, 1, 5], unigram=2).propose(3, 0.7) == [5]
    assert Lookup([5, 9, 1, 5, 9], unigram=2).propose(2, 0.7) == [9, 1]


def audit_archive():
    path = FACTORY / "results"
    search = read(path / "inst-qwen4-flow-h100.json.gz")
    assert search["config"]["backend"] == flow_version()
    for state in search["states"]:
        assert state["stop"] == "plateau"
        for r in state["rounds"]:
            winner = r.get("promotion")
            if winner:
                assert confirmed(r["confirmation"], winner, search["config"]["gain"])
    result = search["validation"]
    for n, row in result["rows"].items():
        assert (
            row["exact_logits"]["chosen"] and row["matching_tokens"]["chosen"] == 16
        ), n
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
        assert r["warp_window"]["placements"] == {
            str(k): v for k, v in placements().items()
        }
        assert r["summary"]["vllm"] == compare(r["warp"], r["vllm"])
        assert r["summary"]["verified"] == compare(
            r["warp_window"], r["vllm_window"], mode="verified"
        )
        assert r["summary"]["verified_vs_direct"] == compare(
            r["warp_window"], r["vllm"], mode="mixed"
        )
        for a, b in zip(r["warp"]["results"], r["warp_window"]["results"], strict=True):
            assert (
                a["sequences"] == b["sequences"] and a["consistent"] and b["consistent"]
            )
            for trial in b["samples"]:
                assert sum(k for _, k in trial["commits"]) == r["warp"]["steps"]
                assert all(0 < k <= w for w, k in trial["commits"])
        if name == "full-window":
            assert [a["prompt"] for a in r["warp"]["results"]] == list(
                map(int, result["rows"])
            )
            assert (
                r["warp"]["results"][-1]["prompt"] + r["warp"]["steps"] + 1 == 1 << 20
            )
    print("Verified full-window archives")


def gpu():
    torch.manual_seed(9024)
    original = Library()
    lib = Library(index=True)
    stream = torch.cuda.current_stream().cuda_stream
    scratch = torch.zeros(9216, device="cuda", dtype=torch.int)
    cache = torch.randn((4 + 262144, 128), device="cuda", dtype=torch.bfloat16)
    q = torch.randn((4, 128), device="cuda", dtype=torch.bfloat16)
    pos = torch.zeros(2, device="cuda", dtype=torch.int)
    scores = torch.empty(262144, device="cuda")
    reference = torch.empty_like(scores)
    ids = torch.empty(512, device="cuda", dtype=torch.int)
    for n in (513, 1024, 2049, 8192, 8193, 65535, 262144):
        pos[0] = n * 4 - 1
        original.bind("group_scores", (n + 3) // 4, 128, q, cache, pos, reference, n=n)(
            stream
        )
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
                    lib.bind("histogram", hist, 512, scores, pos, scratch, s=direct)(
                        stream
                    )
                lib.bind("select_live", 512, 512, scores, pos, ids, scratch, s=direct)(
                    stream
                )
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
