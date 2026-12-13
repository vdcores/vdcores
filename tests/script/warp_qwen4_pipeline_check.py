"""Replay optimizer decisions, verify archives and stress both sides of adaptive dispatch."""

import argparse
import ctypes as C
import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch
from warp_qwen4_adaptive import control_plans, decide, variants
from warp_qwen4_greedy import FACTORY, LENGTHS, name
from warp_qwen4_greedy_check import REFERENCE, check_counters, checked, rejected
from warp_qwen4_pipeline import best_control

sys.path.insert(0, str(FACTORY))
from inst_evolve import digest
from qwen4 import adaptive, flow, greedy, pipeline, repair
from qwen4.compare import compare
from qwen4.converge import confirmed, ratio
from qwen4.cuda import Args
from qwen4.selection import pipeline_plans
from qwen4.tune import read

ROOT = FACTORY / "results"


def structural():
    p = adaptive.Placement
    m = pipeline.Move("cyclic", 3, 12, count=4)
    rejected(lambda: p(moves=(m, m)))
    rejected(lambda: p(moves=(replace(m, first=-1),)))
    rejected(lambda: p(moves=(replace(m, route="bad"),)))
    rejected(lambda: p(group=3))
    rejected(lambda: p(writer=32))
    rejected(lambda: p(lanes=12))
    rejected(lambda: p(limit=100, bits=3))
    rejected(lambda: p(precision=3))
    sample = p(moves=(m,), limit=120, lanes=16)
    assert p(**json.loads(json.dumps(sample.record()))) == sample
    assert len(dict(adaptive.codes(sample))) == 3
    for link in pipeline.ADAPTERS:
        assert "move_stripes" in pipeline.header(link)
    assert "member < Folders" in pipeline.writer_header()
    torch.manual_seed(610)
    scale = adaptive.axes(torch.randn(2048, 512))
    x, w = torch.randn(2, 7, 2048, dtype=torch.float64)
    torch.testing.assert_close(
        adaptive.rotate(x / scale) @ adaptive.rotate(w * scale).T, x @ w.T
    )
    assert (scale.abs() >= 0.25).all() and (scale.abs() <= 4).all()
    # Recover every field of the new packet, including each straddling one.
    packed = torch.randint(256, (32, 768), dtype=torch.uint8)
    data = adaptive.repack(packed)
    u, v = (data[:, :512].reshape(32, 32, 4, 4)[:, :, j::2] for j in (0, 1))
    w = data[:, 512:].reshape(32, 32, 2, 4)
    result = [(word >> shift) & 7 for word in (u, v, w) for shift in (0, 3)]
    result.extend(((u >> 6) | ((v >> 4) & 4), (v >> 7) | ((w >> 5) & 6)))
    for i, field in enumerate(result):
        for j in (0, 1):
            lo = packed[:, :512].reshape(32, 32, 4, 4)[:, :, 2 * j + i // 4]
            hi = packed[:, 512:].reshape(32, 32, 2, 4)[:, :, j]
            assert torch.equal(
                field[:, :, j], ((lo >> ((i % 4) * 2)) & 3) | (((hi >> i) & 1) << 2)
            )


def decisions(state, starts, kind, cfg, points):
    last = starts
    stale = 0
    total = wins = 0
    for r in state["rounds"]:
        assert kind(**r["incumbent"]) == last
        if r.get("control"):
            assert cfg["promote_controls"] and stale == cfg["patience"]
            checked(r["confirmation"], points, cfg["confirm"])
            counters(r["confirmation"], r["plans"])
            plans = {k: kind(**v) for k, v in r["plans"].items()}
            pick = best_control(r["confirmation"], plans, cfg["gain"])
            assert plans["incumbent"] == last and pick and pick == r["promotion"]
            last = plans[pick]
            wins += 1
            stale = 0
            continue
        assert stale < cfg["patience"]
        plans = r["plans"]
        keys = [k for k in plans if k not in r["rejected"]]
        for k in keys:
            assert name(kind(**plans[k])) == k
        total += len(keys)
        for s in r["screen"].values():
            assert s["samples"].keys() == set(keys) | {"incumbent"}
            assert all(
                median(v) == s["median_ms"][k] and min(v) > 0
                for k, v in s["samples"].items()
            )
        trials = sorted(keys, key=lambda k: ratio(r["screen"], k))[:2]
        c = r["confirmation"]
        checked(c, points, cfg["confirm"])
        assert all(set(s["samples"]) == set(trials) | {"incumbent"} for s in c.values())
        pick = min(
            (k for k in trials if confirmed(c, k, cfg["gain"])),
            key=lambda k: ratio(c, k),
            default=None,
        )
        assert r["promotion"] == pick
        if pick:
            last = kind(**plans[pick])
            wins += 1
            stale = 0
        else:
            stale += 1
    assert stale == cfg["patience"] == state["stale"] and state["stop"] == "plateau"
    assert last == kind(**state["best"])
    return total, wins


def counters(rows, plans):
    for row in rows.values():
        for k, ch in row["checks"].items():
            check_counters(
                adaptive.Placement(**plans[k]), ch["counters"], row["matching_ids"]
            )


def archive(path, wall):
    r = read(path)
    cfg = r["config"]
    assert cfg["repair"] == repair.version() and cfg["selector"] == greedy.version()
    parent = read(ROOT / "inst-qwen4-repair-h100.json.gz")
    assert (
        cfg["parent"] == digest(parent)
        and parent["policy"] == r["policy"] == r["validation"]["policy"]
    )
    assert [n for g in cfg["groups"] for n in g] == LENGTHS
    seed = parent["qualification"]["placements"]
    _, deployed, metadata = pipeline_plans(r)
    totals = []
    for i, points in enumerate(cfg["groups"]):
        s = r["states"][str(i)]
        totals.append(
            decisions(s, pipeline.Placement(**seed[i]), pipeline.Placement, cfg, points)
        )
        controls = s["controls"]
        assert controls["plans"]["incumbent"] == s["best"]
        checked(controls["rows"], points, cfg["confirm"])
        counters(controls["rows"], controls["plans"])
        winner = best_control(
            controls["rows"],
            {k: pipeline.Placement(**v) for k, v in controls["plans"].items()},
            cfg["gain"],
        )
        if cfg.get("promote_controls"):
            assert winner is None, (i, winner)
        elif winner:
            print("Historical control passed outside the promotion loop", i, winner)
    if "adaptive" in r:
        a = r["adaptive"]
        init = adaptive.Placement(**r["validation"]["placements"][-1])
        search = a["search"]
        assert search["config"]["parent"] == a["config"]["parent"]
        totals.append(
            decisions(
                search, init, adaptive.Placement, search["config"], cfg["groups"][-1]
            )
        )
        assert digest(a["plans"]) == digest(
            {
                k: p.record()
                for k, p in variants(init, adaptive.Placement(**search["best"])).items()
            }
        )
        assert a["selected"] == decide(a["samples"], a["config"]["gain"])
        assert [(s["prefix"], s["ending"]) for s in a["samples"]] == [
            (n, e)
            for n in cfg["groups"][-1]
            for e in (
                [[]]
                if n not in (cfg["groups"][-1][0], cfg["groups"][-1][-1])
                else [[]] + a["endings"]
            )
        ]
        for case in a["samples"]:
            assert len(case["tokens"]) == case["steps"] + 1 == len(case["norm"]) + 1
            rows = {"1": case["row"]}
            checked(rows, [1], a["config"]["confirm"], case["steps"])
            counters(rows, a["plans"])
    print("Verified trials and promotions", totals)
    if wall:
        costs = read(ROOT / "inst-qwen4-pipeline-controls-h100.json.gz")
        assert costs["parent"] == digest(r)
        assert digest(costs["plans"]) == digest(
            {k: p.record() for k, p in control_plans(r, parent).items()}
        )
        checked(costs["rows"], cfg["groups"][-1], 9)
        counters(costs["rows"], costs["plans"])
        for mode, suffix in [
            (m, s) for m in ("pipeline", "plain") for s in ("full-window", "holdout")
        ]:
            _, deployed, metadata = pipeline_plans(r, plain=mode == "plain")
            baseline = read(ROOT / f"inst-qwen4-{suffix}-h100.json.gz")
            data = read(ROOT / f"inst-qwen4-{mode}-{suffix}-h100.json.gz")
            wf = data["warp"]
            assert (
                wf["selection"] == deployed
                and wf["policy"] == r["policy"]
                and wf["selector"] == cfg["selector"]
            )
            assert all(wf[k] == v for k, v in metadata.items())
            for engine, summary in data["summary"].items():
                assert (
                    baseline[engine] == data[engine]
                    and compare(wf, data[engine]) == summary
                )
            for new, old in zip(
                wf["results"], baseline["warp"]["results"], strict=True
            ):
                assert (
                    new["consistent"] and new["prompt_sha256"] == old["prompt_sha256"]
                )
                assert new["sequences"] == old["sequences"]
            print(
                "Checked",
                mode,
                suffix,
                len(wf["results"]) * wf["rounds"],
                "trajectories",
            )


@torch.inference_mode()
def keys():
    from qwen4.runtime import Call

    ordinary = (
        "__global__ void ENTRY(Args a){indexed::run_index8x2localstream_hold(a);}"
    )
    plans = [
        adaptive.Placement(lanes=lanes, batch=b, interleave=i, overlap=o, grid=128)
        for lanes, b, i, o in [
            (16, 4, False, True),
            (16, 4, True, True),
            (8, 3, True, False),
            (16, 4, False, False),
        ]
    ]
    flow.build({ordinary, *(adaptive.key_code(p) for p in plans)})
    stream = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(8173)
    q = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    for total in (513, 2051, 8193):
        cache = torch.randn(total + 4, 128, device="cuda", dtype=q.dtype)
        pos = torch.tensor([total * 4 - 1], device="cuda", dtype=torch.int32)
        ref = None
        for code in (ordinary, *(adaptive.key_code(p) for p in plans)):
            score = torch.full((total,), -1.0, device="cuda")
            hist = torch.zeros(512, device="cuda", dtype=torch.int32)
            c = Call("index8x2localstream_hold", None, 128, 256, 0, 1, 4, s=0)
            op = adaptive.bind(c, code, (q, cache, pos, score, hist), 256, 128, 1)
            op.invoke(stream)
            if ref is None:
                assert (score >= 0).all() and hist.sum().item() == total
                ref = (score, hist)
            else:
                assert torch.equal(score, ref[0]) and torch.equal(hist, ref[1])
    print(
        "Checked partial score tiles and histograms with and without register overlap"
    )


@torch.inference_mode()
def stress():
    torch.manual_seed(771)
    n = 4224
    w = torch.randn(n, 2048, dtype=torch.bfloat16, device="cuda")
    w[0].zero_()
    w[2].copy_(w[-1])
    w[1, 0], w[1, 1] = -1024, 1024
    x = torch.empty_like(w[0])
    exact = w.new_empty(n)
    token = torch.empty(1, dtype=torch.long, device="cuda")
    pos = torch.zeros(2, device="cuda", dtype=torch.int32)
    history = torch.zeros(64, device="cuda", dtype=torch.int32)
    d = adaptive.axes(torch.randn(2048, 512, device="cuda"))
    d[:4] = torch.tensor([0.25, -0.25, 4.0, -4.0], device="cuda")
    scratch = greedy.workspace(n, "cuda")
    scratch = (scratch[0].new_empty(3073), *scratch[1:])
    scratch[0][1024:3072].view(torch.float32).copy_(1 / d)
    inputs = (w, x, token, *greedy.encode(w, 4), *scratch)
    rotated = adaptive.encode(w, d)
    plans = [
        adaptive.Placement(
            limit=lim, precision=mode, tail="queue", queues=q, pdl=pdl, advance=False
        )
        for lim in (-1, 64)
        for mode in (1, 2)
        for q, pdl in ((1, False), (8, True))
    ]
    greedy.build(n, plans)
    flow.build({REFERENCE} | {s for p in plans for _, s in adaptive.codes(p)})
    mod, fn = flow._MODULES[REFERENCE]
    arg = Args(
        (C.c_void_p * 12)(w.data_ptr(), x.data_ptr(), exact.data_ptr()), n, 0, 0, 0
    )
    params = (C.c_void_p * 1)(C.addressof(arg))
    stream = torch.cuda.current_stream().cuda_stream
    trials = [
        w[-1],
        torch.randn_like(x),
        5 * torch.randn_like(x),
        torch.zeros_like(x),
        *[
            torch.full_like(x, k)
            for k in (2**-125, 2**32, 2**34, float("nan"), float("inf"))
        ],
    ]
    for p in plans:
        ops = greedy.bind((*inputs, pos, history), p)
        for i, (_, src) in enumerate(adaptive.codes(p)):
            op = ops[i]
            ops[i] = adaptive.bind(op, src, (*inputs, *rotated), op.threads, op.grid, n)
        for i, v in enumerate(trials + trials[:2]):
            x.copy_(v)
            assert mod.issue(fn, n // 4, 128, 0, 0, params, stream, None) == 0
            for op in ops:
                op.invoke(stream)
            assert token.item() == exact.float().argmax().item(), (p, i)
            assert not (scratch[3] < exact).any(), (p, i)
            if i in (6, 7, 8):
                assert torch.isposinf(scratch[3]).all()
            if p.limit > 0 and i in (1, 2, 3):
                assert scratch[0][3072].item() == int(i != 2)
    print("Checked both scan widths, tie ordering, exhaustive fallback and queue reuse")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        nargs="?",
        type=Path,
        const=ROOT / "inst-qwen4-pipeline-h100.json.gz",
    )
    parser.add_argument("--wall", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    structural()
    if args.archive:
        archive(args.archive, args.wall)
    if args.gpu:
        keys()
        stress()
