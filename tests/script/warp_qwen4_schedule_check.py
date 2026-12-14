"""Replay the resource-aware Qwen4 search decisions without loading the weights."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, median
from types import SimpleNamespace

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experiments/warp_factory")
)
from inst_evolve import digest
from inst_frontier import finalists
from inst_schedule import Machine, analyze, arrange, partition
from inst_telemetry import intervals, machine
from qwen4 import schedule, search_graph
from qwen4.compare import compare
from qwen4.converge import confirmed, ratio
from qwen4.cuda import Args
from qwen4.frontier import key, physical_key, recover
from qwen4.iteration import Decoder, Group
from qwen4.program import program, tile_dataflow
from qwen4.runtime import Call
from qwen4.schedule import Placement
from qwen4.selection import resolve
from qwen4.streams import Tile, emit
from qwen4.tune import read
from warp_qwen4_greedy import FACTORY, LENGTHS
from warp_qwen4_greedy_check import rejected
from warp_qwen4_joint_check import rows_ok
from warp_qwen4_schedule import candidates

ROOT = FACTORY / "results"
PARENT = ROOT / "inst-qwen4-joint-h100.json.gz"


def identity():
    # Different Python objects may bind exactly the same executable.
    # A changed operand, acquire, or CTA width still needs a measurement.
    def bound(value):
        arg = Args()
        arg.p[3] = value

        def invoke(stream, keep=(arg,)):
            raise AssertionError("Inspection should not launch")

        return Call("entry", invoke, 32, 128, 0, 1)

    a, b = bound(7), bound(7)
    assert physical_key([a]) == physical_key([b]) != physical_key([bound(9)])
    b.flags = 1
    assert physical_key([a]) != physical_key([b])
    b.flags = 0
    b.threads = 256
    assert physical_key([a]) != physical_key([b])
    # The inherited vocabulary projection becomes a private screen.
    # Changing only its load mode cannot change greedy execution.
    actions = tile_dataflow(*program(True))
    buf = defaultdict(lambda: SimpleNamespace(shape=(1,)))
    buf["head"] = SimpleNamespace(shape=(248320,))
    imported = list(schedule.bindings(SimpleNamespace(actions=actions, buf=buf)))
    available = {i for site in imported for i in range(site.pc, site.end)}
    assert len(available) == 2657 and len(actions["instructions"]) == 3504
    assert 3496 not in available


def structural():
    identity()
    hw = Machine()
    t = Tile(4, (), hw)
    a = t.add(0, "float", "RESULT=1;", fp32=1)
    b = t.add(1, "float", "RESULT=2;", alu=1)
    v = t.add(2, "float", "RESULT=@0+@1;", (a, b), fp32=1)
    t.add(3, "", "(void)@0;", (v,), after=(a,))
    analyze(t.graph, t.costs)
    g, c = arrange(t.graph, t.costs, hw, warps=2)
    assert g[0][1] != g[1][1]
    plan = partition(t.graph, g, c, cuts=(2,), edge="pdl")
    assert [k.flags for k in emit(t, plan)] == [2, 1]
    for bad in (
        dict(copies=33),
        dict(stages=9),
        dict(mode="queue", workers=2, queues=3),
        dict(mode="invalid"),
        dict(barrier="absent"),
        dict(cap=True),
    ):
        rejected(lambda bad=bad: list(emit(t, plan | bad)))
    rejected(
        lambda: list(emit(t, dict(plan, groups=[g[::-1]], links=[], fabrics=["grid"])))
    )
    rejected(lambda: Placement(join="pdl", repeat=1))
    rejected(lambda: Placement(join="fold", repeat=2, retire=True))
    rejected(lambda: Placement(join="graph", ahead=1, ahead_pc=3))
    # Gaps, multiple physical launches per owner, nonmonotone issue order.
    rows = [
        f"{a}\t{b}\t{i}\t132\t128\t48\t0\t0\t1\tk"
        for a, b, i in ((2, 8, 1), (3, 7, 0), (10, 13, 1))
    ]
    result = intervals(rows, 2)
    assert result["duration_ns"] == 11 and result["gap_ns"] == 2
    assert [k["exposed"] for k in result["kernels"]] == [4, 5]
    rejected(lambda: intervals(rows, 3))
    for repeat in (2, 3, 4, 8):
        for length in range(36):
            calls = []

            def make(cut, repeat=repeat, calls=calls):
                def graph(n):
                    return SimpleNamespace(replay=lambda: calls.extend([cut] * n))

                return cut, Group(graph(1), graph(repeat), repeat)

            schedule = tuple(make(cut) for cut in (24, 13, 0))
            m = SimpleNamespace(
                pos=0,
                capacity=35,
                schedule=schedule,
                graph=schedule[-1][1],
                buf={"history": range(38)},
            )
            out = Decoder.run(m, length)
            assert list(out) == list(range(3, length + 3))
            assert calls == [
                next(cut for cut, _ in schedule if cut <= i) for i in range(length)
            ]
    print(
        "Checked transport legality, overlap accounting and grouped tails at all cuts"
    )


def region(cfg, s, seed, initial):
    idx = s["region"]
    points = cfg["groups"][idx]
    long = idx == len(cfg["groups"]) - 1
    assert (
        machine(s["calibration"]).device.sms == s["sms"]
        and s["calibration"]["uuid"] == s["uuid"]
    )
    opt, p = seed, initial
    seen = [key(opt, p)]
    stale = 0
    count = Counter()
    changes = []
    if "network" in cfg:
        ops = tile_dataflow(*program(True))["instructions"]
        resets = {pc for pc, op in enumerate(ops) if op["op"] == "select.top512"}
    for j, t in enumerate(s["rounds"]):
        audit = stale >= cfg["patience"]
        assert t["phase"] == ("controls" if audit else "search")
        trace = t["profile"]
        assert trace["length"] == points[j % len(points)]
        assert t["matched_tensors"] == 30 * 2 + 10 * 3 + 1 + 4
        assert all(
            v > 0 and 0 <= gap < v
            for v, gap in zip(trace["durations"], trace["gaps"], strict=True)
        )
        for kernel in trace["kernels"]:
            assert kernel["launches"] and 0 <= kernel["exposed"] <= kernel["ns"]
            assert all(
                a["registers"] > 0 and a["threads"] > 0 for a in kernel["launches"]
            )
        plans = t["plans"]
        trials = {k: recover(seed, v) for k, v in plans.items()}
        assert key(opt, p) not in trials and all(
            key(o, q) == k for k, (o, q) in trials.items()
        )
        assert t["rejected"].keys() <= trials.keys()
        live = {k: v for k, v in trials.items() if k not in t["rejected"]}
        assert t["resources"].keys() == live.keys() | {"incumbent"}
        for k in live:
            assert len(t["resources"][k]["compiled"]) == len(live[k][1].maps)
        if "network" in cfg:
            for k, (_, proposal) in trials.items():
                for item in proposal.maps:
                    for a, b in item["pcs"]:
                        # A hidden histogram crosses the edge entering
                        # selection. Verify every proposed interface.
                        assert a not in resets and b not in resets
                info = plans[k].get("evidence") or {}
                if "pressure" in info:
                    pressure = info["pressure"]
                    bounds = pressure["bounds_ns"]
                    assert bounds[pressure["dominant"]] == max(bounds.values())
                    assert info["feasible"] > 0 and info["alternatives"] > 0
                if k in live:
                    for compiled in t["resources"][k]["compiled"]:
                        for grid in compiled["grids"]:
                            assert len(grid["issue_partitions"]) == 4
                            assert grid["resident"] and grid["registers"] > 0
                            assert grid["async_bytes"] == 0 or grid["stage_bytes"] > 0
        screen = t["screen"]
        if audit:
            state = dict(
                s, best=p.record(), options=opt, rounds=s["rounds"][:j], seen=seen
            )
            expected = candidates(None, state, cfg, seed, initial, None, None, True)
            assert (
                all(
                    x.startswith("Duplicate executable of ")
                    for x in t["rejected"].values()
                )
                and not screen
                and digest(expected) == digest(plans)
            )
            chosen = list(live)
        else:
            assert not set(seen) & trials.keys()
            assert list(screen) == [
                str(points[z % len(points)]) for z in (j, j + len(points) // 2)
            ]
            for row in screen.values():
                assert row["matching_ids"] == (32 if long else 16)
                assert row["samples"].keys() == live.keys() | {"incumbent"}
                for k, v in row["samples"].items():
                    assert (
                        len(v) == 3 and min(v) > 0 and median(v) == row["median_ms"][k]
                    )
            chosen = finalists(screen, plans, cfg["finalists"], s["rounds"][:j])
        assert chosen == t["finalists"]
        seen.extend(trials)
        count.update(plans[k]["family"] for k in live)
        rows = t["confirmation"]
        rows_ok(rows, points, cfg["confirm"], 64, {k: live[k] for k in chosen})
        passing = [k for k in chosen if confirmed(rows, k, cfg["gain"])]
        extra = t["endings"]
        if long and passing:
            lengths = [
                n + len(e) for n in (min(points), max(points)) for e in cfg["endings"]
            ]
            rows_ok(extra, lengths, cfg["confirm"], 32, {k: live[k] for k in passing})
        else:
            assert not extra
        eligible = [
            k for k in passing if not extra or confirmed(rows | extra, k, cfg["gain"])
        ]
        winner = min(eligible, key=lambda k: ratio(rows, k), default=None)
        assert winner == t["promotion"]
        if winner:
            opt, p = live[winner]
            changes.append((j, plans[winner]["kind"], round(ratio(rows, winner), 6)))
            stale = 0
        elif audit:
            assert j == len(s["rounds"]) - 1 and s["stop"] == "plateau"
        else:
            stale += 1
    if s.get("stop"):
        assert audit and not winner and s["stop"] == "plateau"
    assert s["stale"] == stale and s["seen"] == seen
    assert key(opt, p) == key(s["options"], Placement(**s["best"]))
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


def archive(path, wall):
    r = read(path)
    cfg = r["config"]
    graph = "network" in cfg
    parent = read(ROOT / "inst-qwen4-schedule-h100.json.gz" if graph else PARENT)
    if graph:
        assert cfg["network"] == search_graph.version()
    assert cfg["parent"] == digest(parent) and r["checkpoint"] == parent["checkpoint"]
    assert (
        cfg["groups"] == parent["config"]["groups"]
        and sum(cfg["groups"], []) == LENGTHS
    )
    if "validation" not in r:
        assert cfg["schedule"] == schedule.version()
    # The archived campaign predated the optional whole-network strategy.
    # resolve() restricts that deployment to the exact validated history.
    historical = (
        r.get("validation", {}).get("search")
        == "515d5be8f6f4d0eb0c4bc2a1237b66b5029836a919d9012ae19ab8c0a48e1cae"
    )
    assert historical or cfg["strategy"] == digest(
        [
            (Path(__file__).with_name("warp_qwen4_schedule.py")).read_text(),
            (FACTORY / "inst_frontier.py").read_text(),
            (FACTORY / "qwen4/frontier.py").read_text(),
        ]
    )
    assert [x[0] for x in r["policy"]] == [x[0] for x in parent["policy"]]
    _, _, before = resolve(parent)
    counts = Counter()
    for i, s in r["states"].items():
        assert i == str(s["region"])
        counts.update(
            region(
                cfg,
                s,
                parent["policy"][int(i)][1],
                Placement(**before["selection"][int(i)]),
            )
        )
    print("Measured families", dict(counts))
    if "validation" not in r:
        assert not wall and len(r["states"]) < len(cfg["groups"])
        return
    backend, placements, meta = resolve(r)
    assert meta["schedule"] == cfg["schedule"]
    assert backend is (search_graph if graph else schedule)
    assert len(placements) == len(cfg["groups"])
    for field in (("network",) if graph else ()) + ("schedule", "joint"):
        rejected(lambda field=field: resolve(dict(r, config=cfg | {field: "invalid"})))
    if wall:
        for suffix in ("full-window", "holdout"):
            name = "network" if graph else "schedule"
            data = read(ROOT / f"inst-qwen4-{name}-{suffix}-h100.json.gz")
            baseline = read(ROOT / f"inst-qwen4-{suffix}-h100.json.gz")["warp"]
            wf, old = data["warp"], data["parent_warp"]
            assert all(wf[k] == v for k, v in meta.items())
            assert all(old[k] == v for k, v in before.items())
            assert wf["policy"] == r["policy"] and wf["checkpoint"] == r["checkpoint"]
            assert old["policy"] == parent["policy"]
            assert data["summary"]["vllm"] == compare(wf, data["vllm"])
            assert data["summary"]["parent_vllm"] == compare(old, data["vllm"])
            pairs = list(zip(wf["results"], old["results"], strict=True))
            assert all(a["sequences"] == b["sequences"] for a, b in pairs)
            assert data["summary"]["parent_latency_reduction"] == 1 - geometric_mean(
                a["median_ms"] / b["median_ms"] for a, b in pairs
            )
            for new, ref in zip(wf["results"], baseline["results"], strict=True):
                assert (
                    new["consistent"] and new["prompt_sha256"] == ref["prompt_sha256"]
                )
                assert new["sequences"] == ref["sequences"]
            print(
                "Checked wall times and IDs", suffix, len(wf["results"]) * wf["rounds"]
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--archive",
        nargs="?",
        type=Path,
        const=ROOT / "inst-qwen4-schedule-h100.json.gz",
    )
    ap.add_argument("--wall", action="store_true")
    args = ap.parse_args()
    structural()
    if args.archive:
        archive(args.archive, args.wall)
