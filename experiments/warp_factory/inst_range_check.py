"""Audit a search, every dispatch position, and optional longer GPU replays."""

import argparse
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
from inst_donors.fragments import vector_program
from inst_donors.streams import contracts, max_depth
from inst_evolve import digest, save
from inst_fragments import stages
from inst_generation import GenerationSession
from inst_ir import model_shape
from inst_joint_tune import candidates as joint_candidates
from inst_joint_tune import cost as joint_cost
from inst_length import compile_regions, load_policy
from inst_length_tune import measure, variant
from inst_population import localize, propose, specialists, strategies
from inst_range_tune import (
    advance,
    checkpoints,
    compare,
    decision,
    dispatch,
    domains,
    points,
    read,
    reference,
    segments,
)
from inst_reduction_policy import (
    accuracy,
    champion_policy,
    safe,
    scope_choice,
    scope_regions,
    scoped_policy,
)
from inst_reduction_search import program_for, propose_graphs
from inst_resource_tune import model_sessions
from inst_resources import Device, folded
from transformers import AutoModelForCausalLM


def checks():
    # A losing epoch must preserve both per-length specialists. No proposal
    # may silently re-use an already measured schedule on restart.
    fixture = [
        dict(
            measurements={
                1: dict(median_ms=dict(incumbent=1, a=0.92, b=1.01)),
                2: dict(median_ms=dict(incumbent=1, a=1.02, b=0.9)),
            }
        )
    ]
    assert specialists(fixture) == ["a", "b"]
    records = dict(a=dict(origin="left"), b=dict(origin="right"))
    trial = dict(new=["a", "b"], measurements={1: fixture[0]["measurements"][1]})
    rank = strategies([trial], records)
    assert rank["left"] > rank["right"]
    assert rank == strategies([dict(trial, new=["b", "a"])], records)
    p = vector_program(131072, dict(x=8, y=4, z=4, t=8, splits=160, merge_warps=16), 64)
    costs = contracts(p)
    schedule = dict(
        groups=folded(p.graph, costs, 0),
        execution=dict(slots=2, short=True),
        links=["pdl"],
    )
    local = localize(p.graph, costs, schedule)
    code = stages(p, local, [], None)[0][0]["code"]
    assert "wait_group" in code and "ch.bulk" not in code
    invalid = dict(local, execution=dict(local["execution"], slots=9))
    try:
        stages(p, invalid, [], None)
    except ValueError:
        pass
    else:
        raise AssertionError("Illegal asynchronous depth")
    args = (p.graph, costs, [p.blocks, 32], [5, 1], max_depth(p), Device())
    old, _ = propose(*args, dict(history=[], candidates={}), 91, 4)
    for item in old.values():
        width = 1 + max(w for _, w in item["schedule"]["groups"][0])
        item["compiled"] = [dict(threads=width * 32, registers=80)]
    epoch = dict(
        new=list(old), measurements={1: dict(median_ms={"incumbent": 1, **dict.fromkeys(old, 1.05)})}
    )
    state = dict(history=[epoch], candidates=old)
    new, restart = propose(*args, state, 92, 4)
    assert restart and len(new) == 4 and not set(new) & set(old)
    assert any(v["origin"] == "redistribute" for v in new.values())
    for v in new.values():
        stages(p, v["schedule"], [], None)
    assert propose(*args, state, 92, 4) == (new, restart)
    assert list(checkpoints([2, 3], 6, 2)) == [4, 6]
    assert list(checkpoints([3, 4], 7, 2)) == [4, 6, 7]
    report = dict(sites=[state], selection={"policy": "winner"}, long_replay={"steps": 32})
    advance(report)
    advance(report)
    assert "selection" not in report and "long_replay" not in report
    assert report["previous"] == [dict(rounds=[1], selection={"policy": "winner"}, long_replay={"steps": 32})]

    # A candidate can beat history and still lose against a newer champion
    # or a single validation length. The terminal token has its own check.
    def select(peak, best):
        rows = {
            n: dict(median_ms=dict(incumbent=1.0, candidate=ratio, champion=best))
            for n, ratio in enumerate((0.95, peak, 1.03))
        }
        return decision([rows], [dict(lengths=[0])], [0, 1], "old", "new", "champ")["selection"]["policy"]

    assert select(0.95, 0.95) == "champ"
    assert select(1.011, 0.99) == "champ"
    assert select(0.95, 0.97) == "new"
    numerical = dict(qualified=True, max_logits=0.01, max_kv=0.01, top1_equal=99, steps=100)
    assert safe(numerical)
    assert not safe(dict(numerical, max_logits=0.025))
    assert not safe(dict(numerical, top1_equal=98))
    assert not safe(dict(numerical, max_kv=0.1))

    def row(bad=False):
        names = ["4", "8"]
        exact = dict(bitwise=True, max_logits=0.0, max_kv=0.0, top1_equal=4, tokens_equal=4, steps=4)
        return dict(
            median_ms={"incumbent": 1, "4": 0.95, "8": 0.97},
            relative_mae=dict.fromkeys(names, 0.0),
            attention_mae=dict.fromkeys(names, 0.0),
            forced={"4": dict(exact, max_logits=0.03 if bad else 0.0), "8": exact},
        )

    # Prompt-specific counterexamples enter the accuracy guard only. Reloaded
    # JSON keys are strings even if the live training grid used integers.
    assert scope_choice([{1: row(), 3: row()}, {"1": row()}], [1]) == 4
    assert scope_choice([{1: row(), 3: row(True)}, {"1": row()}], [1]) == 8
    old, trial = dict(name="base"), dict(name="changed")
    selection = dict(winner="candidate", policy=trial)
    rejected = dict(policy=digest(trial), accuracy=dict(numerical, max_logits=0.03))
    apply_replay(selection, trial, old, dict(rejected, policy=digest(old)))
    assert selection["policy"] == trial
    apply_replay(selection, trial, old, rejected)
    assert selection == dict(winner="incumbent", policy=old)
    print("Restart, novelty, independent winners and ownership checks passed")


def audit(path):
    report = read(path)
    shape, cap = report["model"], report["capacity"]
    transform = report.get("transform", False)
    joint = report.get("joint", False)
    base = reference(shape, transform or joint)
    steps = report["steps"]
    sites = domains(shape, cap, base, points(cap, steps), steps, transform, joint)
    selected = load_policy(path, shape)
    for field in ("long_replay", "exploratory_replay"):
        if field not in report:
            continue
        replay = report[field]
        assert replay["policy"] == digest(policy_for(report, replay.get("candidate_index")))
        if joint and field == "long_replay":
            verify_joint_replay(report, replay)
        if transform:
            assert replay["accuracy"] == accuracy([replay["measurements"]], "selected")
        else:
            assert replay["exact"]
    decisions = []
    for site, state in zip(sites, report["sites"], strict=True):
        tried = [k for epoch in state["history"] for k in epoch["new"]]
        assert len(set(tried)) == len(tried) == len(state["candidates"])
        program = vector_program(cap, site["region"], shape["head_dim"])
        # A completed archive must also support another search epoch.
        span = site["region"]["splits"] * site["region"]["z"] * site["region"]["t"]
        seed = report["seed"] + len(state["history"]) * 100 + len(decisions)
        if joint:
            upcoming, _ = joint_candidates(
                site,
                cap,
                shape["head_dim"],
                state,
                Device(**report["device"]),
                seed,
                report["budget"]["width"],
            )
        elif transform:
            upcoming, _ = propose_graphs(
                site, shape["head_dim"], state, Device(**report["device"]), seed, report["budget"]["width"]
            )
        else:
            upcoming, _ = propose(
                program.graph,
                contracts(program),
                [program.blocks, 32],
                [min(5, max(site["lengths"]) // span + 1), 1],
                max_depth(program),
                Device(**report["device"]),
                state,
                seed,
                report["budget"]["width"],
            )
        assert upcoming and not set(upcoming).intersection(tried)
        for new in upcoming.values():
            if transform:
                program = program_for(site, cap, shape["head_dim"], new["schedule"])
            stages(program, new["schedule"], [], None)
        for k, v in state["candidates"].items():
            d = v["schedule"]
            if transform:
                program = program_for(site, cap, shape["head_dim"], d)
                assert len(program.graph) == v["instructions"]
            if joint:
                assert joint_cost(program, d, Device(**report["device"]), v["compiled"]) == v["model"]
            assert digest(d)[:12] == k
            _, _, plan = stages(program, d, [], None)
            for actual, g in zip(v["compiled"], plan["macros"], strict=True):
                assert actual["threads"] == g["threads"]
                assert actual["shared"] >= g["shared_bytes"]
        decisions.append(segments(site, state))
    if "scope" in report:
        scope = report["scope"]
        if "sweep" in scope:
            assert scope_regions(report, scope["sweep"]) == scope
        else:
            assert scope_choice(scope["samples"], sites[0]["lengths"]) == scope["layers"]
        assert scoped_policy(report, scope["source"], scope["layers"]) == report["candidate"]
    else:
        assert dispatch(base, sites, report["sites"], decisions) == report["candidate"]
    assert (report["exact"] or transform) and "1" in report["ratios"] and str(cap - 1) in report["ratios"]
    trials = [{int(n): row for n, row in trial.items()} for trial in report["holdouts"]]
    assert len(trials) == len(set(report["validation_seeds"]))
    lengths = [n for n in trials[0] if n <= cap - steps]
    champion = champion_policy(report)
    verified = decision(trials, sites, lengths, base, report["candidate"], champion)
    if transform and "long_replay" in report:
        apply_replay(verified["selection"], report["candidate"], base, report["long_replay"])
    assert verified["selection"] == report["selection"]
    assert all(
        {str(n): v for n, v in ratios.items()} == report[key]
        for key, ratios in verified.items()
        if key != "selection"
    )
    arm = "candidate" if selected == report["candidate"] else verified["selection"]["winner"]
    if transform:
        assert report["accuracy"][arm] == accuracy(trials, arm)
        assert report["exact"] == report["accuracy"][arm]["bitwise"]
    relative = compare(trials, arm, "incumbent")
    mean = statistics.mean(relative[n] for s in sites for n in s["lengths"])
    print(f"Selected {arm}, mean reduction {1 - mean:.2%}, worst change {max(relative.values()) - 1:+.2%}")
    count = check_positions(shape, cap, selected)
    if selected != report["candidate"]:
        assert check_positions(shape, cap, report["candidate"]) == count
    print(
        shape["layers"], "layers,", count, "positions,", len(report["ratios"]), "measured lengths", flush=True
    )
    return report


def check_positions(shape, cap, policy):
    _, regions = compile_regions(shape, cap, policy)
    ends = [r["start"] - 1 for r in regions[1:]] + [cap]
    assert regions[0]["start"] == 1 and ends == sorted(set(ends))
    # Check every legal cursor including the exclusive endpoints. A
    # request ending exactly on a boundary belongs to just one body.
    bodies = [(end, i, None) for i, end in enumerate(ends)]
    session = SimpleNamespace(_bodies=bodies, _local_loops={i: i for _, i, _ in bodies}, _loop_exec=-1)
    count = 0
    for end, i, _ in bodies:
        assert end > count
        for start in range(count, end):
            assert GenerationSession._decode_loop(session, start, end) == i
            if end < cap:
                assert GenerationSession._decode_loop(session, start, end + 1) == -1
        count = end
    return count


def apply_replay(selection, candidate, control, replay):
    """A failed long check vetoes promotion of the same short-trial policy."""
    if (
        replay["policy"] == digest(candidate)
        and selection["policy"] == candidate
        and not safe(replay["accuracy"])
    ):
        selection.update(winner="incumbent", policy=control)


def verify_joint_replay(report, replay):
    rows = replay["measurements"]
    if (
        not replay["exact"]
        or replay.get("candidate_index") is not None
        or replay["policy"] != digest(report["selection"]["policy"])
        or replay["steps"] <= report["steps"]
        or not {1, report["capacity"] - replay["steps"]}.issubset(map(int, rows))
    ):
        raise ValueError("Expected a longer exact replay of the selected policy through the last position")
    for row in rows.values():
        if (
            row["relative_mae"]["selected"] != 0
            or row["attention_mae"]["selected"] != 0
            or row["top1"]["selected"] != row["top1"]["incumbent"]
            or any(
                statistics.median(row["samples"][arm]) != row["median_ms"][arm]
                for arm in ("incumbent", "selected")
            )
        ):
            raise ValueError("Inconsistent joint replay evidence")


def include_replay(report, replay):
    if report.get("joint"):
        verify_joint_replay(report, replay)
        report["long_replay"] = replay
        return
    if (
        not report.get("transform")
        or replay["policy"] != digest(report["candidate"])
        or replay["steps"] <= report["steps"]
        or accuracy([replay["measurements"]], "selected") != replay["accuracy"]
    ):
        raise ValueError("Expected a longer replay of the current transformed candidate")
    report["long_replay"] = dict(replay, candidate_index=-1)
    apply_replay(report["selection"], report["candidate"], report["control"], replay)
    winner = report["selection"]["winner"]
    report["exact"] = report["accuracy"][winner if winner in report["accuracy"] else "candidate"]["bitwise"]


def policy_for(report, index):
    if index is None:
        return report["selection"]["policy"]
    return [*report.get("previous", []), report][index]["candidate"]


@torch.inference_mode()
def longer(report, path, output, index):
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    ).eval()
    if model_shape(model.config.to_dict()) != report["model"]:
        raise ValueError("Wrong model")
    cap = report["capacity"]
    old = model_sessions(model, cap, report["control"])
    policy = policy_for(report, index)
    sessions = {"incumbent": old, "selected": variant(old, policy)}
    transform = report.get("transform", False)
    if report["model"]["head_dim"] == 64 and not (transform or report.get("joint")):
        sessions["deployed"] = model_sessions(
            model,
            cap,
            load_policy(
                Path(__file__).parent / "results/inst-frontiers-1b-h100.json.gz",
                report["model"],
            ),
        )
    steps = 32
    lengths = {
        1,
        128,
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
        32768,
        65536,
        98304,
        cap - steps,
    }
    lengths.update(end - steps // 2 for end, _, _ in sessions["selected"]._bodies[:-1])
    lengths = sorted(n for n in lengths if 0 < n <= cap - steps)
    seed = report["seed"] + 2000000 + sum("long_replay" in v for v in report.get("previous", []))
    rows = measure(sessions, lengths, steps, 7, seed, exact=not transform, check_cache=True)
    ratios = [row["median_ms"]["selected"] / row["median_ms"]["incumbent"] for row in rows.values()]
    result = dict(
        seed=seed, steps=steps, measurements=rows, exact=True, policy=digest(policy), candidate_index=index
    )
    if transform:
        result["accuracy"] = accuracy([rows], "selected")
        result["exact"] = result["accuracy"]["bitwise"]
        print("Accuracy", result["accuracy"])
    save(output, result)
    print("Mean ratio", statistics.mean(ratios))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--candidate", type=int, help="Replay an experimental dispatch (0 first, -1 latest)")
    parser.add_argument(
        "--include-replay", type=Path, help="Recheck promotion with saved candidate replay data"
    )
    parser.add_argument("--export", type=Path, help="Write an explicitly experimental KV profile")
    args = parser.parse_args()
    if args.export and (args.candidate is None or args.export.exists()):
        parser.error("Export needs --candidate and a new output file")
    if args.candidate is not None and not args.report:
        parser.error("Choose a --report to inspect")
    if args.include_replay and (
        not args.report or args.model or args.export or not args.output or args.output.exists()
    ):
        parser.error(
            "Attach a replay to --report with a new --output, separately from measurement and export"
        )
    checks()
    if args.report:
        report = audit(args.report)
    if args.include_replay:
        include_replay(report, read(args.include_replay))
        save(args.output, report)
        print("After long replay", report["selection"]["winner"])
    if args.export:
        policy = policy_for(report, args.candidate)
        save(
            args.export,
            dict(
                model=report["model"],
                capacity=report["capacity"],
                catalog=report["catalog"],
                experimental=True,
                source=digest(report),
                candidate_index=args.candidate,
                selection=dict(policy=policy),
            ),
        )
        print("Experimental profile. This bypasses validation and can change generated tokens.")
    if args.model:
        if not args.report or not args.output or args.output == args.report:
            parser.error("Replay needs --report and a separate --output")
        longer(report, args.model, args.output, args.candidate)
