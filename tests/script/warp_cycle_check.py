"""Audit the recurrent compiler, measured placements and optional longer H100 replays."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/warp_factory"))
from inst_cycle import cycle_ir, sites
from inst_cycle_search import effects, propose, select
from inst_evolve import digest, save
from inst_generation import compile_generation
from inst_ir import model_shape
from inst_length import load_policy, resolve_policy
from inst_length_tune import measure, variant
from inst_range_tune import RESULTS, read
from inst_resource_tune import model_sessions
from inst_runtime import inst_dense
from inst_sm import prefetch
from transformers import AutoModelForCausalLM
from warp_generation_check import numerical


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("Invalid cycle placement accepted")


def audit(size):
    report = read(RESULTS / f"inst-cycle-{size}-h100.json.gz")
    shape = report["model"]
    cfg = dict(
        model_type="llama",
        max_position_embeddings=131072,
        hidden_size=shape["hidden"],
        intermediate_size=shape["intermediate"],
        num_hidden_layers=shape["layers"],
        num_attention_heads=shape["heads"],
        num_key_value_heads=shape["kv_heads"],
        vocab_size=shape["vocab"],
        rms_norm_eps=shape["eps"],
    )
    base = load_policy(RESULTS / f"inst-joint-{size}-h100.json.gz", shape)
    assert report["control"] == base
    original = compile_generation(cfg, 131072, kv_policy=base)
    assert sites(original) == report["sites"]
    graph = cycle_ir(cfg, original)
    assert json.loads(json.dumps(graph)) == report["ir"]
    feedback = graph["feedback"]
    assert all(e["iteration"] == 1 for e in feedback)
    assert {e["operand"] for e in feedback} == {
        "ids",
        "cos",
        "sin",
        *(f"{kind}.{i}" for kind in "kv" for i in range(shape["layers"])),
    }

    def compile_choice(policy):
        return compile_generation(cfg, 131072, kv_policy=dict(base, cycle_schedule=policy))

    key = next(iter(report["critical_us"]))
    reject(compile_choice, dict(placement={key: dict(warps=7)}))
    reject(compile_choice, dict(placement={key: dict(occurrence=shape["layers"])}))
    for move in [
        dict(source="argmax", bytes=1),
        dict(source=key, bytes=16, distance=0),
        dict(source=key, bytes=2**30),
        dict(source=key, bytes=16, warp=32),
    ]:
        reject(compile_choice, dict(moves=[move]))
    reject(prefetch, "p", 16, 0, 1)
    seen = set()
    for epoch in report["history"]:
        assert epoch["exact"]
        for name, arm in epoch["arms"].items():
            assert digest(arm) not in seen
            seen.add(digest(arm))
            observation = epoch["profiles"][name]
            for worker in observation["workers"]:
                sm, order = worker["sm"], worker["order"]
                assert sorted(order) == list(range(len(sm)))
                if "ranked" in name:
                    assert sorted(range(len(order)), key=order.__getitem__) == sorted(
                        range(len(sm)), key=sm.__getitem__
                    )
            if name.startswith("pair_"):
                for comparison in observation["locality"]:
                    paired = zip(comparison["producer"], comparison["consumer"], strict=True)
                    assert comparison["matches"] == sum(a == b for a, b in paired)
                plan = compile_choice(arm)
                workers = [m for m in plan["macros"] if m["attrs"].get("residency")]
                assert len(workers) == 2
                for m in workers:
                    spec = inst_dense.DenseSpec.from_attrs(m["attrs"])
                    _, code = inst_dense.emit(spec, dict(dense=m["insts"], dense_reduce=[]))
                    assert "%%smid" in code
                    if spec.residency == "ranked":
                        assert "this_grid().sync" in code
                    if spec.residency == "claim":
                        assert "atomicExch" in code and "this_grid().sync" not in code
                if name.endswith("_hint"):
                    (load,) = plan["generation"]["packet_moves"]
                    assert load["iteration"] == 1 and load["dst"] == 1 and load["phase"] == "worker_tail"
                    assert load["reader_pcs"] == graph["packet_readers"][1]
    assert report["effects"] == effects(report)
    upcoming = propose(report, 6, 111111)
    assert len(upcoming) == 6 and upcoming == propose(report, 6, 111111)
    assert not seen.intersection(digest(arm) for arm in upcoming.values())
    for arm in upcoming.values():
        compile_choice(arm)
    for result in [*report.get("past", []), report]:
        holdout = result["holdout"]
        assert holdout["exact"]
        historical = dict(report, history=report["history"][: result["selection"]["epochs"]])
        assert result["selection"] == select(historical, holdout["arms"], holdout["measurements"])
        lengths = {int(k) for k in holdout["measurements"]}
        assert max(lengths) + holdout["steps"] == 131072
        assert all(any(n < cut <= n + holdout["steps"] for n in lengths) for cut, _ in base["regions"][1:])
    policy = resolve_policy(shape, 131072, "auto")
    assert policy == report["selection"]["policy"] == report["replay"]["policy"]
    assert report["replay"]["exact"] and report["replay"]["steps"] == 64
    plan = compile_generation(cfg, 131072)
    assert plan["generation"]["feedback"] == feedback
    assert len(plan["generation"]["packet_moves"]) == shape["layers"]
    assert all(m["reader_pcs"] for m in plan["generation"]["packet_moves"])
    print(size, len(seen), "unique schedules, recurrent dependencies, SM permutations and holdouts passed")


@torch.inference_mode()
def replay(model_path, output):
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    ).eval()
    shape = model_shape(model.config.to_dict())
    capacity = 131072
    size = {64: "1b", 128: "8b"}[shape["head_dim"]]
    base = load_policy(RESULTS / f"inst-joint-{size}-h100.json.gz", shape)
    selected = resolve_policy(shape, capacity, "auto")
    control = model_sessions(model, capacity, base)
    deployed = variant(control, selected)
    cuts = [n for n, _ in base["regions"][1:]]
    checks = [numerical(deployed, n, 8) for n in sorted({1, cuts[0] - 3, cuts[-1] - 3}) if n < 4096]
    lengths = sorted({128, 4096, 16384, 65536, *(c - 33 for c in cuts)})
    seed = 44196
    rows = measure(
        dict(incumbent=control, deployed=deployed), lengths, 64, 7, seed, exact=True, check_cache=True
    )
    save(
        output,
        dict(
            checkpoint=model_path.name,
            model=shape,
            policy=selected,
            seed=seed,
            steps=64,
            exact=True,
            reference=checks,
            measurements=rows,
            gpu=torch.cuda.get_device_name(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.model:
        if not args.output:
            parser.error("--model needs --output")
        replay(args.model, args.output)
    else:
        audit("1b")
        audit("8b")
