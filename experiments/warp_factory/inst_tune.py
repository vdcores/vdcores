"""Compile proposed warp schedules and interleave complete decode graph replays on one GPU."""

import argparse
import gzip
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from fixture import token_ids
from inst_bench import clocks
from inst_compiler import compile_program
from inst_feedback import signature
from inst_fixture import prepare, errors, sha
from inst_ir import llama_program
from inst_runtime import CompiledDecode


def profile(ir, schedule, sm):
    return {"workloads": [{"signature": signature(ir), "sm": sm, "schedule": schedule}]}


def check(runner, ref, batch, initial):
    logits = runner.outputs["logits"].cpu()
    norm = runner.outputs["normalized"].cpu()
    ids = runner.outputs["tokens"].tolist()
    kv = torch.stack(
        [
            torch.stack([runner.physical_cache[f"{k}.{i}"][:batch, :, -1] for k in ("k", "v")])
            for i in range(runner.plan["model"]["layers"])
        ]
    ).cpu()
    truth = torch.stack([ref["keys"], ref["values"]], dim=1)
    kv_errors = [
        error
        for x, y in zip(kv, truth, strict=True)
        for error in errors(x.transpose(0, 1), y.transpose(0, 1))
    ]
    groups = (errors(logits, ref["logits"]), errors(norm, ref["normalized"]), kv_errors)
    all_errors = [max(group) if all(map(math.isfinite, group)) else None for group in groups]
    witness = [sha(t) for t in (logits, norm, kv)]
    ok = (
        ids == logits.argmax(-1).tolist() == ref["logits"].argmax(-1).tolist()
        and (initial is None or witness == initial)
        and all(
            x is not None and x <= limit
            for x, limit in zip(all_errors, (0.10, 0.05, 0.10), strict=True)
        )
    )
    return dict(passed=ok, tokens=ids, relative_mae=all_errors, witness=witness)


def read_json(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def patch_schedule(base, patch):
    value = dict(base)
    for key, option in patch.items():
        if option is None:
            value.pop(key, None)
        elif isinstance(option, dict):
            value[key] = patch_schedule(base.get(key, {}), option)
        else:
            value[key] = option
    return value


def measure(args, proposals, ir, sm, model, prefix, ref, ids):
    dev = torch.cuda.get_device_properties(0)
    if not proposals:
        raise ValueError("Supply at least one schedule")
    runners = {}
    cases = {}
    for name, schedule in proposals.items():
        if name == "frozen_plan" and args.baseline_plan:
            plan = read_json(args.baseline_plan)
            if (
                plan["model"] != ir["model"]
                or plan["batch"] != ir["batch"]
                or plan["context"] != ir["context"]
            ):
                raise ValueError("Frozen control has different model geometry")
        else:
            try:
                plan = compile_program(ir, sm=sm, schedule_profile=profile(ir, schedule, sm))
            except ValueError as exc:
                cases[name] = dict(schedule=schedule, passed=False, rejected=str(exc))
                print(f"{name}: rejected by compiler ({exc})", flush=True)
                continue
        try:
            runner = CompiledDecode(plan, model, prefix, observe_packet_order=args.observe_packet_order)
        except ValueError as exc:
            cases[name] = dict(schedule=schedule, passed=False, rejected=str(exc))
            continue
        runner.capture(ids[:, -1].to("cuda"))
        runners[name] = runner
        cases[name] = dict(
            schedule=schedule,
            plan_sha256=runner.plan_sha,
            dense_resources=getattr(runner, "dense_resources", {}),
            execution_sha256=hashlib.sha256(
                json.dumps(plan["macros"], sort_keys=True).encode()
            ).hexdigest(),
            macros=len(plan["macros"]),
            graph_edges=runner.captured_edges,
            clusters={
                k: v.cluster_info
                for k, v in runner.libraries.items()
                if getattr(v, "cluster_info", {})
            },
            samples_ms=[],
            checks=[],
            passed=True,
        )
        print(f"{name}: captured {len(plan['macros'])} nodes", flush=True)
    rng = random.Random(args.order_seed)
    for r in range(args.warmup + args.rounds):
        names = list(runners)
        rng.shuffle(names)
        for name in names:
            runner = runners[name]
            case = cases[name]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            runner.graph.replay()
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end)
            if args.observe_packet_order and r >= args.warmup:
                case.setdefault("packet_readiness", []).append(runner.dense_lib.packet_choices())
            result = check(runner, ref, args.batch, case.get("witness"))
            case.setdefault("witness", result["witness"])
            case["passed"] &= result["passed"]
            case["checks"].append(result)
            if r >= args.warmup:
                case["samples_ms"].append(ms)
    for name in runners:
        c = cases[name]
        c["median_ms"] = statistics.median(c["samples_ms"])
        print(f"{name}: {c['median_ms']:.5f} ms, passed={c['passed']}", flush=True)
    qualified = [n for n, c in cases.items() if c["passed"]]
    winner = min(qualified, key=lambda n: cases[n]["median_ms"]) if qualified else None
    report = dict(
        checkpoint=args.model.name,
        gpu=dev.name,
        gpu_uuid=str(dev.uuid),
        torch=torch.__version__,
        sm=sm,
        fixture_seed=args.fixture_seed,
        batch=args.batch,
        context=args.context,
        order_seed=args.order_seed,
        rounds=args.rounds,
        warmup=args.warmup,
        clock_state=clocks(dev),
        selected=winner,
        cases=cases,
        input_sha256=sha(ids),
        prefix_kv_sha256=ref["prefix_sha"],
        reference_logits_sha256=sha(ref["logits"]),
    )
    for runner in runners.values():
        runner.calls.clear()
    return report


@torch.inference_mode()
def compare(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    ids = token_ids(args.batch, args.context, args.fixture_seed)
    prefix, ref = prepare(model, ids, args.prefix_cache_dir, args.model.name)
    ir = llama_program(model.config.to_dict(), args.batch, args.context)
    dev = torch.cuda.get_device_properties(0)
    sm = 10 * dev.major + dev.minor

    def save(report):
        args.output.parent.mkdir(parents=True, exist_ok=True)
        data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
        args.output.write_bytes(
            gzip.compress(data, mtime=0) if args.output.suffix == ".gz" else data
        )

    if args.space:
        space = read_json(args.space)
        incumbent = space.get("initial", {})
        studies = {}
        for axis in space["axes"]:
            if axis["name"] in studies or "incumbent" in axis["choices"]:
                raise ValueError("Axis names must be unique and incumbent is reserved")
            proposals = {"incumbent": incumbent}
            proposals.update(
                (name, patch_schedule(incumbent, patch)) for name, patch in axis["choices"].items()
            )
            report = measure(args, proposals, ir, sm, model, prefix, ref, ids)
            studies[axis["name"]] = report
            save({"studies": studies})
            if report["selected"] is None:
                raise ValueError(f"No qualified schedule for {axis['name']}")
            incumbent = proposals[report["selected"]]
        winner = incumbent
    else:
        proposals = read_json(args.proposals)
        if args.study:
            proposals = {
                name: case["schedule"]
                for name, case in proposals["studies"][args.study]["cases"].items()
            }
        if args.baseline_plan:
            proposals = proposals | {"frozen_plan": {}}
        report = measure(args, proposals, ir, sm, model, prefix, ref, ids)
        save(report)
        if report["selected"] is None:
            raise ValueError("No schedule passed numerical qualification")
        if report["selected"] == "frozen_plan" and args.baseline_plan and args.emit_profile:
            raise ValueError("A frozen control cannot be emitted as a scheduling profile")
        winner = proposals[report["selected"]]
    if args.emit_profile:
        args.emit_profile.parent.mkdir(parents=True, exist_ok=True)
        args.emit_profile.write_text(json.dumps(profile(ir, winner, sm), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    search = p.add_mutually_exclusive_group(required=True)
    search.add_argument("--proposals", type=Path, help="Named schedules or a saved study archive")
    search.add_argument(
        "--space",
        type=Path,
        help="Ordered axes with schedule patches to test against the incumbent",
    )
    p.add_argument("--study", help="Replay named cases from a compressed study archive")
    p.add_argument(
        "--baseline-plan",
        type=Path,
        help="Include a previously frozen plan in the randomized replay order",
    )
    p.add_argument("--prefix-cache-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--emit-profile", type=Path)
    p.add_argument("--observe-packet-order", action="store_true",
                   help="Collect per-CTA packet readiness on each replay of a progress schedule")
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--fixture-seed", type=int, default=791)
    p.add_argument("--order-seed", type=int, default=701)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--context", type=int, default=256)
    args = p.parse_args()
    if args.rounds < 1 or args.warmup < 0:
        p.error("Invalid timing sample count")
    if args.space and (args.study or args.baseline_plan):
        p.error("--study and --baseline-plan apply to --proposals")
    compare(args)
