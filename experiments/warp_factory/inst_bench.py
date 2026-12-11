"""Qualify a compiled CUDA graph against a byte-paired Hugging Face decode."""

import argparse
from collections import Counter
import hashlib
import json
import os
import subprocess
from pathlib import Path
import statistics

import torch
from transformers import AutoModelForCausalLM

from fixture import token_ids
from inst_compiler import compile_llama
from inst_ir import model_shape
from inst_fixture import errors, prepare, sha
from inst_runtime import CompiledDecode


def instrument(program, tracer):
    from profile_plan import check

    tracer.reset_labels()

    def label(call, name):
        def wrapped(stream):
            if not torch.cuda.is_current_stream_capturing():
                return call(stream)
            check(tracer, tracer.snapshot(stream, name, True))
            try:
                return call(stream)
            finally:
                check(tracer, tracer.snapshot(stream, name, False))

        return wrapped

    for i, (macro, call) in enumerate(zip(program.macros, program.calls, strict=True)):
        role = macro["kind"]
        if role.startswith("dense"):
            role += "/" + macro["attrs"]["role"]
        program.calls[i] = label(call, f"{macro['id']}/{role}".encode())


def trace_summaries(runner, tracer, path):
    from profile_plan import check

    path.parent.mkdir(parents=True, exist_ok=True)
    check(tracer, tracer.begin_trace(os.fsencode(path)))
    runner.graph.replay()
    torch.cuda.synchronize()
    check(tracer, tracer.end_trace())
    return timeline_summary(path.read_text().splitlines(), runner.macros)


def timeline_summary(lines, macros):
    """Aggregate physical kernel intervals. Overlapping kernels count once in busy time."""
    durations = Counter()
    intervals = {}
    for line in lines:
        start, end, _, _, _, label, _ = line.split("\t")
        mid, role = label.split("/", 1)
        start, end = int(start), int(end)
        if end < start:
            raise ValueError("Invalid kernel interval")
        intervals.setdefault(int(mid), []).append((start, end))
        durations[role] += (end - start) / 1000
    if set(intervals) != {m["id"] for m in macros}:
        raise ValueError("Profiler missed planned macro nodes")
    spans = sorted(span for group in intervals.values() for span in group)
    first = retired = spans[0][0]
    busy = 0
    for start, end in spans:
        busy += max(0, end - max(start, retired))
        retired = max(retired, end)
    edges = []
    for m in macros:
        for edge in m["incoming"]:
            if edge["transport"] != "pdl":
                continue
            source, target = edge["source"], m["id"]
            ns = sum(
                max(0, min(v, b) - max(u, a))
                for u, v in intervals[source]
                for a, b in intervals[target]
            )
            edges.append(dict(source=source, target=target, overlap_us=ns / 1000))
    return dict(durations), dict(
        span_us=(retired - first) / 1000,
        busy_us=busy / 1000,
        idle_us=(retired - first - busy) / 1000,
        concurrent_kernel_us=sum(durations.values()) - busy / 1000,
        pdl_edges=edges,
    )


def clocks(device):
    fields = "pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu"
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "GPU-" + str(device.uuid).removeprefix("GPU-"),
            "--query-gpu=" + fields,
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()


def top2(logits):
    val, idx = logits.float().topk(2)
    return {"ids": idx.tolist(), "margins": (val[:, 0] - val[:, 1]).tolist()}


@torch.inference_mode()
def full_reference(model, ids):
    out = model(
        ids.to(model.device),
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
    )
    cache = out.past_key_values
    return {
        "logits": out.logits[:, -1].float().cpu(),
        "normalized": out.hidden_states[-1][:, -1].cpu(),
        "kv": torch.stack(
            [torch.stack((l.keys[:, :, -1], l.values[:, :, -1])) for l in cache.layers]
        ).cpu(),
    }


def round_norm_like_hf(plan):
    for macro in plan["macros"]:
        if macro["kind"] == "dense" and macro["attrs"].get("norm_ranks"):
            from llama.inst_dense import DenseSpec, instruction_lists

            macro["attrs"]["norm_round"] = True
            macro["insts"] = instruction_lists(DenseSpec.from_attrs(macro["attrs"]))["dense"]
            continue
        for inst in macro["insts"]:
            if inst["op"] == "norm_apply":
                inst["attrs"]["stage_norm"] = True
                macro["attrs"]["stage_norm"] = True
    plan["norm_rounding"] = "bf16-before-gamma"


@torch.inference_mode()
def benchmark(args):
    device = torch.cuda.get_device_properties(0)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    all_costs = json.loads(args.costs.read_text()) if args.costs else {}
    rows = []
    tracer = None
    if args.trace_dir:
        from profile_plan import build_tracer, check

        tracer = build_tracer()
        check(tracer, tracer.attach())
    for b in args.batches:
        ids = token_ids(b, args.context, args.fixture_seed)
        prefix, ref = prepare(model, ids, args.prefix_cache_dir, args.model.name)
        costs = all_costs.get(str(b), all_costs)
        name = f"{args.model.name}-{b}.json"
        if args.load_plans:
            plan = json.loads((args.load_plans / name).read_text())
            if (
                plan["model"] != model_shape(model.config.to_dict())
                or plan.get("batch_placement", {}).get("logical_batch", plan["batch"])
                != b
                or plan["context"] != args.context
            ):
                raise ValueError(
                    f"Frozen plan does not match checkpoint/request extent: {name}"
                )
        else:
            plan = compile_llama(
                model.config.to_dict(),
                b,
                args.context,
                costs=costs,
                placement_profile=args.placement_profile,
                schedule_profile=args.schedule_profile,
                strategy=args.strategy,
                allow_pdl=not args.no_pdl,
                tile_batches=(
                    [b, 8]
                    if args.search_tile_batch
                    else [args.tile_batch]
                    if args.tile_batch
                    else None
                ),
            )
        if args.hf_round_norm:
            round_norm_like_hf(plan)
        if args.plans:
            args.plans.mkdir(parents=True, exist_ok=True)
            (args.plans / f"{args.model.name}-{b}.json").write_text(
                json.dumps(plan, indent=2) + "\n"
            )
        print(f"Building {len(plan['macros'])} macro calls at B{b}", flush=True)
        runner = CompiledDecode(plan, model, prefix)
        del prefix
        if tracer:
            instrument(runner, tracer)
        runner.capture(ids[:, -1].to(device="cuda"))
        edges = runner.captured_edges
        if edges["pdl"] != runner.edge_counts["pdl"]:
            raise ValueError(
                f"Captured {edges['pdl']} PDL edges, planned {runner.edge_counts['pdl']}"
            )
        outputs = runner.outputs
        expected = ref["logits"].argmax(-1).tolist()
        kvref = torch.stack([ref["keys"], ref["values"]], dim=1)
        samples = []
        first = None
        for replay in range(args.warmup + args.repeats):
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            runner.graph.replay()
            end.record()
            end.synchronize()
            ms = begin.elapsed_time(end)
            logits = outputs["logits"].cpu()
            norm = outputs["normalized"].cpu()
            tokens = outputs["tokens"].tolist()
            current = torch.stack(
                [
                    torch.stack(
                        [
                            runner.physical_cache[f"{kind}.{layer}"][:b, :, -1]
                            for kind in ("k", "v")
                        ]
                    )
                    for layer in range(plan["model"]["layers"])
                ]
            ).cpu()
            # Exact replay witnesses include every layer's newly appended K and V.
            witness = {
                "logits": sha(logits),
                "norm": sha(norm),
                "appended_kv": sha(current),
            }
            if first is None:
                first = witness
            kv_by_row = errors(
                current.permute(2, 0, 1, 3, 4), kvref.permute(2, 0, 1, 3, 4)
            )
            per_layer = [
                max(errors(layer.permute(1, 0, 2, 3), truth.permute(1, 0, 2, 3)))
                for layer, truth in zip(current, kvref, strict=True)
            ]
            logits_error = errors(logits, ref["logits"])
            norm_error = errors(norm, ref["normalized"])
            consistent = tokens == logits.argmax(-1).tolist()
            stable = first == witness
            passed = (
                tokens == expected
                and consistent
                and stable
                and max(logits_error) <= 0.10
                and max(norm_error) <= 0.05
                and max(per_layer) <= 0.10
            )
            samples.append(
                dict(
                    milliseconds=ms,
                    warmup=replay < args.warmup,
                    tokens=tokens,
                    passed=passed,
                    argmax_consistent=consistent,
                    stable=stable,
                    logits_relative_mae=logits_error,
                    norm_relative_mae=norm_error,
                    cache_relative_mae=kv_by_row,
                    cache_max_layer_mae=max(per_layer),
                    witness=witness,
                )
            )
        binaries = {}
        for name, lib in runner.libraries.items():
            paths = (
                set(lib.paths.values())
                if hasattr(lib, "paths")
                else [lib.path if hasattr(lib, "path") else lib.so]
            )
            for index, path in enumerate(sorted(paths)):
                key = name if len(paths) == 1 else f"{name}/{index}"
                binaries[key] = {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        result = dict(
            backend="warp-inst",
            physical_batch=plan["batch"],
            batch_placement=plan.get("batch_placement"),
            batch=b,
            context=args.context,
            model=args.model.name,
            gpu=device.name,
            gpu_uuid=str(device.uuid),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            fixture_seed=args.fixture_seed,
            input_sha256=sha(ids),
            prefix_kv_sha256=ref["prefix_sha"],
            reference_logits_sha256=sha(ref["logits"]),
            expected=expected,
            reference_top2=top2(ref["logits"]),
            candidate_top2=top2(logits),
            plan_sha256=runner.plan_sha,
            program_sha256=plan["program_sha256"],
            macro_count=len(plan["macros"]),
            instruction_count=plan["instruction_count"],
            macro_kinds=dict(Counter(x["kind"] for x in plan["macros"])),
            choices=dict(Counter(d["choice"] for d in plan["decisions"])),
            captured_edges=edges,
            binaries=binaries,
            dense_resources=getattr(runner, "dense_resources", {}),
            median_ms=statistics.median(
                s["milliseconds"] for s in samples if not s["warmup"]
            ),
            records=samples,
            passed=all(s["passed"] for s in samples),
        )
        result["clock_state"] = clocks(device)
        if args.full_reference:
            full = full_reference(model, ids)
            full_tokens = full["logits"].argmax(-1).tolist()
            full_errors = errors(logits, full["logits"])
            full_norm_errors = errors(norm, full["normalized"])
            full_kv_errors = [
                max(errors(a.permute(1, 0, 2, 3), h.permute(1, 0, 2, 3)))
                for a, h in zip(current, full["kv"], strict=True)
            ]
            result["full_reference"] = {
                "logits_sha256": sha(full["logits"]),
                "greedy": full_tokens,
                "top2": top2(full["logits"]),
                "cached_matches": [
                    x == y for x, y in zip(expected, full_tokens, strict=True)
                ],
                "candidate_matches": [
                    x == y for x, y in zip(tokens, full_tokens, strict=True)
                ],
                "candidate_logits_relative_mae": full_errors,
                "candidate_norm_relative_mae": full_norm_errors,
                "candidate_cache_max_layer_relative_mae": max(full_kv_errors),
                "passed": tokens == full_tokens
                and max(full_errors) <= 0.10
                and max(full_norm_errors) <= 0.05
                and max(full_kv_errors) <= 0.10,
            }
            result["passed"] &= result["full_reference"]["passed"]
        if tracer:
            path = args.trace_dir / f"{args.model.name}-B{b}.tsv"
            result["profile_total_us"], result["timeline"] = trace_summaries(runner, tracer, path)
        rows.append(result)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        print(
            f"B{b}: {result['median_ms']:.4f} ms, passed={result['passed']}, tokens={tokens}, expected={expected}, "
            f"max rel MAE logits/norm/KV={max(logits_error):.4f}/{max(norm_error):.4f}/{max(per_layer):.4f}",
            flush=True,
        )
        runner.calls.clear()
        del runner
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=list(range(1, 9)))
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--fixture-seed", type=int, default=791)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=11)
    ap.add_argument("--prefix-cache-dir", required=True, type=Path)
    schedule = ap.add_mutually_exclusive_group()
    schedule.add_argument("--schedule-profile", type=Path)
    schedule.add_argument("--no-schedule-profile", dest="schedule_profile", action="store_const", const=False)
    ap.add_argument("--costs", type=Path)
    ap.add_argument("--plans", type=Path)
    ap.add_argument(
        "--load-plans", type=Path, help="Execute frozen checkpoint-batch JSON plans"
    )
    ap.add_argument(
        "--trace-dir",
        type=Path,
        help="Attribute one graph replay to macros using CUPTI",
    )
    ap.add_argument(
        "--strategy", choices=("auto", "cuda", "atomic", "live_queue", "pdl", "vdcores"), default="auto"
    )
    ap.add_argument("--no-pdl", action="store_true")
    ap.add_argument(
        "--full-reference",
        action="store_true",
        help="Also run HF on the entire prompt for all active rows",
    )
    ap.add_argument(
        "--hf-round-norm",
        action="store_true",
        help="Select BF16 rounding before RMS gamma in emitted instructions",
    )
    tile = ap.add_mutually_exclusive_group()
    tile.add_argument("--placement-profile", type=Path, help="Use measured tile placements for matching workload shapes")
    tile.add_argument(
        "--tile-batch",
        type=int,
        help="Use this physical tile for all requested active batch sizes",
    )
    tile.add_argument(
        "--search-tile-batch",
        action="store_true",
        help="Cost exact and physical B8 tiles and select the less costly plan",
    )
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.warmup < 0 or args.repeats <= 0:
        ap.error("Require nonnegative warmup and positive repeats")
    raise SystemExit(benchmark(args))
