"""Check unit overlap, physical formats, slot reuse and actual decoder state."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from inst_donors.fragments import gqa
from inst_donors.streams import contracts
from inst_evolve import save
from inst_fragments import stages
from inst_mapping import Instruction
from inst_resources import (
    Device,
    Variant,
    analyze,
    colocate,
    folded,
    frontiers,
    place,
    predict,
)


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Expected an illegal implementation")


def checks():
    v = Variant((), "bf16", (("fp32", 12),), 24, 10)
    independent = [Instruction((), 4)] * 4
    result = place(independent, [[v]] * 4, 4)
    assert len({w for _, w, start, _ in result["assignment"].values() if start == 0}) == 4
    assert place(independent, [[v]] * 4, 1)["cycles"] > result["cycles"]
    # One tensor pipeline, several independent issue lanes. The second
    # operation can issue before its predecessor has produced a result.
    mma = replace(v, service=(("tensor", 4),), latency=32)
    group = replace(mma, width=4, latency=12, shared=8192)
    result = place(independent[:2], [[mma], [mma]], 2)
    assert result["assignment"][1][2] == 4
    assert place(independent[:1], [[mma, group]], 4)["assignment"][0][0] == 1
    assert place(independent[:1], [[mma, group]], 1)["assignment"][0][0] == 0
    assert place(independent[:1], [[mma, group]], 4, device=Device(shared=4096))["assignment"][0][0] == 0
    consumer = replace(v, inputs=("fp32",))
    dep = [independent[0], Instruction((0,), 0)]
    reject(lambda: place(dep, [[v], [consumer]], 4))
    match = place(dep, [[v, replace(v, output="fp32")], [consumer]], 4)
    assert match["assignment"][0][0] == 1 and match["assignment"][1][2] >= 24
    reject(lambda: place(independent[:1], [[replace(v, registers=256)]], 1))

    program = gqa(8448, 64)
    costs = contracts(program)
    graph = program.graph
    original = frontiers(graph, costs, [512, 32], [4, 1], 5)
    for i, action in enumerate(program.actions):
        action.update(op=str(999 - i), role="unused", warp=31, source="irrelevant")
    assert original == frontiers(graph, costs, [512, 32], [4, 1], 5)
    levels = analyze(graph, [[c] for c in costs])["levels"]
    assert any(len(s) == 8 for s in levels)
    for _, _, _, d in original:
        plans = predict(graph, costs, d, [512, 32], [4, 1])
        for g, p in zip(d["groups"], plans, strict=True):
            assert all(end >= start for _, _, _, start, end in p["timeline"])
            assert p["resident"] > 0 and p["warps"] == max(w for _, w in g) + 1
    d = schedule(program, 2, 1)
    emitted, _, plan = stages(program, d, [], None)
    assert "if(it>=slots)" in emitted[0]["code"]
    assert plan["macros"][0]["transactions"] == 2
    assert any(e["transport"] == "replicate" for e in plan["edges"])
    reject(lambda: stages(program, dict(d, execution={"slots": 0}), [], None))
    moved = colocate(graph, costs, d)
    assert dict(moved["groups"][0])[9] == 4 and dict(moved["groups"][0])[10] == 5
    code = stages(program, moved, [], None, acquire=True)[0][0]["code"]
    assert code.index("sm[slot].kv.k[(pos-first)") < code.index("ch.bulk")
    assert "barrier.sync 1,128" not in code
    assert "if(warp>=4 && begin+32>pos)" in code
    wrong = schedule(program, 2, 2)
    wrong["groups"][0][0:2] = wrong["groups"][0][0:2][::-1]
    reject(lambda: stages(program, wrong, [], None))
    small = Device(bandwidth=1)
    slow = place(independent, [[replace(v, traffic=256)]] * 4, 4, device=small)
    assert slow["cycles"] >= 1024
    assert result["assignment"][1][2] < result["assignment"][0][3]
    after = [independent[0], Instruction((), 4, after=(0,))]
    assert place(after, [[v]] * 2, 2)["assignment"][1][2] >= 24
    test_dispatch(d, moved)
    print("Parallelism, width alternatives, operand formats, occupancy and reuse passed", flush=True)


def test_dispatch(d, moved):
    from inst_length import compile_regions
    from inst_resource_tune import specialize

    model = {"heads": 32, "kv_heads": 8, "head_dim": 64}
    base = {"dispatch": "graph", "regions": [[1, "parallel"], [4097, "vecPipe64"], [12289, "vecWide160"]]}
    arms = {"a": {"schedule": d}, "b": {"schedule": moved}}
    rows = {
        n: {"median_ms": {"incumbent": 3, "a": 1 if n % 2048 == 0 else 2, "b": 1.5}}
        for n in (4096, 5120, 6144, 7168, 8192)
    }
    choice, detail = specialize(base, "vecPipe64", arms, rows, 2048, 32, 8448)
    mode, regions = compile_regions(model, 16384, choice)
    assert mode == "graph" and detail["best"] == {0: "a", 1024: "b"}
    assert [r.get("mapping") for r in regions] == [None, d, moved, d, moved, d, None, None]
    assert regions[-2]["start"] == 8449
    reject(lambda: compile_regions(model, 8192, dict(choice, dispatch="kernel")))
    reject(lambda: compile_regions(model, 8192, dict(base, region_mappings={"90": d})))


def schedule(p, extra, slots, **kw):
    groups = folded(p.graph, contracts(p), extra, spread=2, affine=False)
    return {
        "groups": groups,
        "links": ["pdl"],
        "execution": dict(slots=slots, short=True, bounded=True, flat=True, **kw),
    }


@torch.inference_mode()
def decoder(path, output):
    from inst_generation import GenerationSession
    from inst_length_tune import rewind, variant
    from inst_resource_probe import probe
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    ).eval()
    capacity = 8448
    root = GenerationSession(
        model, capacity, kv_policy="vecPipe64", attention_link="pdl_merge", replay_block=1
    )
    program = gqa(capacity, 64)
    schedules = [schedule(program, 2, n) for n in (1, 2, 3)]
    schedules.extend(
        [schedule(program, 0, 2), schedule(program, 1, 2), schedule(program, 2, 3, last_use=True)]
    )
    schedules.extend(
        colocate(program.graph, contracts(program), schedule(program, extra, depth))
        for extra, depth in ((1, 2), (2, 2), (2, 3))
    )
    arms = [root]
    for d in schedules:
        arms.append(
            variant(root, {"dispatch": "graph", "regions": [[1, "vecPipe64"]], "mappings": {"vecPipe64": d}})
        )
    ids = torch.randint(32, 10000, (capacity,), generator=torch.Generator().manual_seed(92)).cuda()
    root.reset(ids)
    starts = [capacity - 17, 8191, 6143, 4095, 2047, 255, 127, 31, 0]
    for start in starts:
        for i, arm in enumerate(arms):
            for data in arm.cache.values():
                data[:, :, start : start + 17].fill_(float("nan"))
            rewind(arm, start, ids[start : start + 1])
            tokens = arm.decode(17, copy=True)
            logits = arm.program.outputs["logits"].clone()
            cache = torch.stack([x[:, :, start : start + 17] for x in arm.cache.values()])
            if not i:
                expected = tokens, logits, cache
            else:
                torch.testing.assert_close(
                    (tokens, logits, cache),
                    expected,
                    atol=0,
                    rtol=0,
                    msg=lambda detail, i=i, start=start: f"arm {i} at {start} {detail}",
                )
        print(start, "tokens, logits and KV exact", flush=True)
    probes = []
    for j in (1, 2, 3, len(schedules)):
        readings = probe(arms[j], program, 0, 7, 8192, 111)
        readings["schedule"] = j - 1
        print("schedule", j - 1, readings["cycles"], flush=True)
        probes.append(readings)
    save(output, {"positions": starts, "steps": 17, "schedules": schedules, "exact": True, "probes": probes})


@torch.inference_mode()
def verify_report(path, report_path, output):
    """Replay both sides of every switch and audit compiled dense implementations."""
    import gc
    import gzip
    import json

    from inst_evolve import movement_profile
    from inst_ir import model_shape
    from inst_length_tune import measure, rewind
    from inst_resource_tune import model_sessions
    from transformers import AutoModelForCausalLM

    with (gzip.open if report_path.suffix == ".gz" else open)(report_path, "rt") as f:
        report = json.load(f)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    ).eval()
    if report["model"] != model_shape(model.config.to_dict()):
        raise ValueError("Different model shape")
    capacity = report["capacity"]
    old = model_sessions(model, capacity, report["control"])
    new = model_sessions(model, capacity, report["best_policy"])
    starts = sorted({end - 8 for end, _, _ in new._bodies[:-1] if 8 < end <= capacity - 9}, reverse=True)
    seed = report["seed"] + 101
    ids = torch.randint(32, 10000, (capacity,), generator=torch.Generator().manual_seed(seed))
    ids[0] = 128000
    old.reset(ids)
    for key, target in new.cache.items():
        target.copy_(old.cache[key])
    for start in starts:

        def sample(arm, start=start):
            for data in arm.cache.values():
                data[:, :, start : start + 17].fill_(float("nan"))
            rewind(arm, start, ids[start : start + 1].cuda())
            tokens = arm.decode_until_eos(17)
            return (
                tokens.clone(),
                arm.program.outputs["logits"].clone(),
                torch.stack([x[:, :, start : start + 17] for x in arm.cache.values()]),
            )

        got, expected = sample(new), sample(old)
        assert len(got[0]) == 17
        torch.testing.assert_close(got, expected, atol=0, rtol=0)
        print("Switch", start + 8, "exact", flush=True)

    profiles = {}
    for name, item in report["projection"]["alternatives"].items():
        challenger = model_sessions(
            model, capacity, dict(report["best_policy"], projection_choices=item["patch"])
        )
        profiles[name] = movement_profile(challenger.program.plan, challenger.program.dense_resources)
        del challenger
        gc.collect()
    profiles["incumbent"] = movement_profile(old.program.plan, old.program.dense_resources)
    profiles["candidate"] = movement_profile(new.program.plan, new.program.dense_resources)
    timings = measure(
        {"incumbent": old, "candidate": new}, report["lengths"], report["steps"], 31, seed + 1, exact=True
    )
    save(
        output,
        {
            "seed": seed,
            "switches": [x + 8 for x in starts],
            "steps": 17,
            "exact": True,
            "dense": profiles,
            "independent": timings,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--verify", type=Path, help="Check a completed tuning report across all dispatch edges"
    )
    args = parser.parse_args()
    if args.verify and not args.model:
        parser.error("Provide a local --model for GPU verification")
    checks()
    if args.model:
        if not args.output:
            parser.error("Provide --output for the GPU report")
        if args.verify:
            verify_report(args.model, args.verify, args.output)
        else:
            decoder(args.model, args.output)
