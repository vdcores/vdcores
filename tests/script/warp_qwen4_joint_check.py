"""Verify the Qwen4 joint search, including its controls and qualified checkpoints."""

import argparse
import random
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import geometric_mean
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experiments/warp_factory")
)
from inst_evolve import digest
from qwen4 import joint, pipeline, repartition
from qwen4.compare import compare
from qwen4.converge import confirmed, ratio
from qwen4.joint import Placement
from qwen4.prefix import Rewind, slices
from qwen4.runtime import Call
from qwen4.selection import install, resolve
from qwen4.tune import read
from warp_qwen4_greedy import Decoder, load, measure, reference
from warp_qwen4_greedy_check import check_counters, checked, rejected
from warp_qwen4_joint import FACTORY, LENGTHS, capture, checks, key, proposal, recover
from warp_qwen4_joint import finish as finish_joint
from warp_qwen4_pipeline import best_control, finish

ROOT = FACTORY / "results"
PARENT = ROOT / "inst-qwen4-pipeline-h100.json.gz"


def structural():
    p = Placement(limit=124)
    original, other, rotated = object(), object(), (object(),)
    assert joint.redirect(p, rotated, original, other) is other
    assert joint.redirect(p, rotated, original, original) is None
    assert (
        joint.redirect(replace(p, limit=-1), rotated, original, original) is rotated[0]
    )
    assert joint.redirect(replace(p, limit=0), rotated, original, original) is original
    rejected(lambda: replace(p, limit=0, deferred_mib=1))
    rejected(lambda: replace(p, deferred_mib=3))
    rejected(lambda: replace(p, hint="off", deferred_mib=1))
    assert "choice ? 10 : 3" in joint.deferred(replace(p, deferred_mib=1))
    for tail in ("queue", "local", "warp"):
        src = joint.retirement(248320, replace(p, tail=tail, retire=True))
        assert "if(last_arrival(" in src
    # A replacement that hits the interior of two macros must remove both.
    calls = [Call("", None, 1, 32, i, i + 1) for i in range(6)]
    old = {"0": {"length": 2}, "2": {"length": 2}, "4": {"length": 2}}
    edits = {"1": {"length": 2, "link": "grid"}}
    assert repartition.recut(calls, old, edits) == dict(edits, **{"4": old["4"]})
    rejected(lambda: repartition.recut(calls, old, {"1": {"length": 2}, "2": {}}))
    rejected(lambda: repartition.recut(calls, old, {"4": {"length": 3}}))
    r = read(PARENT)
    before = digest(r)
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "again.json.gz"
        finish(r, out)
        assert digest(read(out)) == before
        resolve(read(out))
        damaged = deepcopy(r)
        damaged["validation"]["policy"] = [[0, {}]]
        rejected(lambda: finish(damaged, out))
        assert digest(read(out)) == before
    installed = []
    model = SimpleNamespace(install=installed.append)
    install(model, r, full_logits=True)
    assert installed == [r["policy"]]
    for bad in ("policy", "search", "selector", "adaptive"):
        copy = deepcopy(r)
        if bad == "selector":
            del copy["config"]["selector"]
        elif bad == "adaptive":
            copy["adaptive"]["selected"] = "incumbent"
        else:
            copy["validation"][bad] = []
        for full in (True, False):
            rejected(partial(install, model, copy, full_logits=full))
    assert len(installed) == 1
    controls = r["states"]["0"]["controls"]
    plans = {k: pipeline.Placement(**v) for k, v in controls["plans"].items()}
    assert (
        best_control(controls["rows"], plans, r["config"]["gain"]) == "queue1_prefix1"
    )
    print(
        "Checked replacement ownership, projection operands, the missed promotion and qualified replay"
    )


def rows_ok(rows, points, trials, steps, plans):
    checked(rows, points, trials, steps)
    for row in rows.values():
        assert set(row["checks"]) == set(plans)
        for k, test in row["checks"].items():
            check_counters(plans[k][1], test["counters"], steps)


@torch.no_grad()
def alternatives(model):
    """Exercise each partition family, even if it never passed the timing screen."""
    torch.set_num_threads(4)
    report = read(PARENT)
    _, _, meta = resolve(report)
    m = Decoder(load(model), 2052)
    torch.cuda.empty_cache()
    ref = m.install(report["policy"])
    compiler = joint.Compiler(m)
    opt = report["policy"][0][1]
    p = Placement(**meta["selection"][0])
    m.reset([12] * 16)
    m.run(16)
    # Capture warmups may overwrite the first cache row.
    snap = Rewind(m, [(v, v.clone()) for _, v in slices(m.state, 0, 4, False)])
    refs = {16: reference(m, ref, snap, 16)}
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    plans = {}
    for kind, body in repartition.edits(m, opt, sms, random.Random(15)):
        plans.setdefault(kind, (body, p))
    assert set(plans) >= {
        "grid",
        "atomic",
        "last",
        "striped",
        "register",
        "cta",
        "cluster",
        "arrival",
        "tile",
        "ticket+tile",
        "ready",
        "split",
    }
    for tail in ("queue", "local", "warp"):
        plans["commit-" + tail] = opt, replace(p, tail=tail, retire=True)
    graphs, errors, _ = capture(compiler, dict(incumbent=(opt, p), **plans), True)
    assert not errors, errors
    rows = measure(
        compiler,
        graphs,
        {16: snap},
        refs,
        16,
        1,
        random.Random(9988),
        verify=True,
        queue_stats=True,
    )
    rows_ok(rows, [16], 1, 16, plans)
    print("Verified full scores, activation and IDs for", sorted(plans))


def region(cfg, s, seed, initial):
    assert s["stop"] == "plateau"
    idx = s["region"]
    points = cfg["groups"][idx]
    long = idx == len(cfg["groups"]) - 1
    opt, p = seed, initial
    stale = 0
    seen = [key(opt, p)]
    count = Counter()
    changes = []
    for j, t in enumerate(s["rounds"]):
        audit = not j or stale == cfg["patience"]
        assert t["phase"] == ("controls" if audit else "search")
        plans = t["plans"]
        trials = {k: recover(seed, v) for k, v in plans.items()}
        assert key(opt, p) not in trials
        assert all(key(v, q) == k for k, (v, q) in trials.items())
        assert set(t["rejected"]) <= set(plans)
        live = {k: y for k, y in trials.items() if k not in t["rejected"]}
        assert set(t["owners"]) == set(live) | {"incumbent"}
        assert min(t["owners"].values()) > 0
        if audit:
            expected = {}
            for kind, v, q in checks(opt, p, seed, initial, long):
                k = key(v, q)
                if k != key(opt, p):
                    expected.setdefault(k, proposal(seed, v, q, kind))
            assert (
                not t["rejected"]
                and not t["screen"]
                and digest(expected) == digest(plans)
            )
            finalists = live
        else:
            assert not set(seen) & set(trials)
            screen = t["screen"]
            assert list(screen) == [str(points[j % len(points)])]
            row = next(iter(screen.values()))
            assert row["matching_ids"] == (64 if long else 16)
            assert set(row["samples"]) == set(live) | {"incumbent"}
            for k, samples in row["samples"].items():
                assert (
                    len(samples) == 3
                    and min(samples) > 0
                    and sorted(samples)[1] == row["median_ms"][k]
                )
            keys = sorted(live, key=lambda k: ratio(screen, k))[: cfg["finalists"]]
            finalists = {k: trials[k] for k in keys}
        seen.extend(trials)
        count.update(plans[k]["kind"].split("+tail")[0] for k in live)
        rows = t["confirmation"]
        rows_ok(rows, points, cfg["confirm"], 64, finalists)
        passing = [k for k in finalists if confirmed(rows, k, cfg["gain"])]
        extra = t["endings"]
        if long and passing:
            lengths = [
                n + len(e) for n in (min(points), max(points)) for e in cfg["endings"]
            ]
            rows_ok(extra, lengths, cfg["confirm"], 32, {k: trials[k] for k in passing})
        else:
            assert not extra
        winner = min(
            (k for k in passing if confirmed({**rows, **extra}, k, cfg["gain"])),
            key=lambda k: ratio(rows, k),
            default=None,
        )
        assert winner == t["promotion"]
        if winner:
            opt, p = trials[winner]
            changes.append((j, plans[winner]["kind"], round(ratio(rows, winner), 6)))
            stale = 0
        elif not audit:
            stale += 1
        elif j:
            assert j + 1 == len(s["rounds"])
    assert audit and not winner and stale == cfg["patience"] == s["stale"]
    assert p == Placement(**s["best"]) and opt == s["options"] and s["seen"] == seen
    print(
        "Verified region",
        idx,
        len(s["rounds"]),
        "passes",
        sum(count.values()),
        "measurements",
        changes,
    )
    return count


def archive(path, wall, parent_path):
    r = read(path)
    parent = read(parent_path)
    cfg = r["config"]
    assert cfg["parent"] == digest(parent) and r["checkpoint"] == parent["checkpoint"]
    assert cfg["gain"] > 0 and cfg["confirm"] >= 1 and cfg["patience"] > 0
    assert (
        cfg["groups"] == parent["config"]["groups"]
        and sum(cfg["groups"], []) == LENGTHS
    )
    assert [x[0] for x in r["policy"]] == [x[0] for x in parent["policy"]]
    _, _, before = resolve(parent)
    backend, placements, meta = resolve(r)
    assert backend == joint and len(placements) == len(r["policy"])
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "copy.json.gz"
        finish_joint(r, output)
        assert digest(read(output)) == digest(r)
        incomplete = deepcopy(r)
        del incomplete["validation"]
        del incomplete["states"]["0"]["stop"]
        finish_joint(incomplete, output)
        assert "validation" not in read(output)
        damaged = deepcopy(r)
        damaged["validation"]["policy"] = [[0, {}]]
        rejected(lambda: finish_joint(damaged, output))
        assert digest(read(output)) == digest(incomplete)
    for which in ("best", "options", "stop"):
        corrupted = deepcopy(r)
        corrupted["states"]["0"][which] = None
        for full in (True, False):
            rejected(partial(install, None, corrupted, full_logits=full))
    counts = Counter()
    for i, (_, seed) in enumerate(parent["policy"]):
        s = r["states"][str(i)]
        assert s["region"] == i
        counts.update(region(cfg, s, seed, Placement(**before["selection"][i])))
    print("Measured families", dict(counts))
    if wall:
        for suffix in ("full-window", "holdout"):
            data = read(ROOT / f"inst-qwen4-joint-{suffix}-h100.json.gz")
            baseline = read(ROOT / f"inst-qwen4-{suffix}-h100.json.gz")["warp"]
            wf = data["warp"]
            assert all(wf[k] == v for k, v in meta.items())
            assert wf["policy"] == r["policy"] and wf["checkpoint"] == r["checkpoint"]
            assert data["summary"]["vllm"] == compare(wf, data["vllm"])
            previous = data["parent_warp"]
            assert all(previous[k] == v for k, v in before.items())
            assert previous["policy"] == parent["policy"]
            assert data["summary"]["parent_vllm"] == compare(previous, data["vllm"])
            pairs = list(zip(wf["results"], previous["results"], strict=True))
            assert all(a["sequences"] == b["sequences"] for a, b in pairs)
            assert data["summary"]["parent_latency_reduction"] == 1 - geometric_mean(
                a["median_ms"] / b["median_ms"] for a, b in pairs
            )
            for new, old in zip(wf["results"], baseline["results"], strict=True):
                assert (
                    new["consistent"] and new["prompt_sha256"] == old["prompt_sha256"]
                )
                assert new["sequences"] == old["sequences"]
            print(
                "Checked wall times and IDs", suffix, len(wf["results"]) * wf["rounds"]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, nargs="?", const=ROOT / "inst-qwen4-joint-h100.json.gz"
    )
    parser.add_argument("--wall", action="store_true")
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument(
        "--model", type=Path, help="Exercise each partition family on an H100"
    )
    args = parser.parse_args()
    if args.wall and not args.archive:
        parser.error("--wall needs --archive")
    structural()
    if args.archive:
        archive(args.archive, args.wall, args.parent)
    if args.model:
        alternatives(args.model)
