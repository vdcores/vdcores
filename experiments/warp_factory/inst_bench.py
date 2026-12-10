"""Qualify a compiled CUDA graph against a byte-paired Hugging Face decode."""

import argparse
from collections import Counter
import ctypes
import ctypes.util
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


def graph_edges(graph):
    # CUDA 13 cudaGraphEdgeData has from_port, to_port, type and five reserved bytes.
    cudart = ctypes.CDLL(ctypes.util.find_library("cudart"))
    get_edges = cudart.cudaGraphGetEdges
    get_edges.argtypes = [ctypes.c_void_p] * 4 + [ctypes.POINTER(ctypes.c_size_t)]
    count = ctypes.c_size_t()
    ptr = graph.raw_cuda_graph()
    rc = get_edges(ptr, None, None, None, ctypes.byref(count))
    if rc:
        raise RuntimeError(f"CUDA graph edge query returned {rc}")
    src, dst = ((ctypes.c_void_p * count.value)() for _ in range(2))
    edges = ((ctypes.c_ubyte * 8) * count.value)()
    rc = get_edges(ptr, src, dst, edges, ctypes.byref(count))
    if rc:
        raise RuntimeError(f"CUDA graph edge read returned {rc}")
    return {"total": count.value, "pdl": sum(e[0] == 1 and e[2] == 1 for e in edges)}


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
        program.calls[i] = label(call, f"{i}/{role}".encode())


def trace_summaries(runner, tracer, path):
    from profile_plan import check

    path.parent.mkdir(parents=True, exist_ok=True)
    check(tracer, tracer.begin_trace(os.fsencode(path)))
    runner.graph.replay()
    torch.cuda.synchronize()
    check(tracer, tracer.end_trace())
    durations = Counter()
    ids = set()
    for line in path.read_text().splitlines():
        start, end, _, _, _, label, _ = line.split("\t")
        mid, role = label.split("/", 1)
        ids.add(int(mid))
        durations[role] += (int(end) - int(start)) / 1000
    if len(ids) != len(runner.macros):
        raise ValueError("Profiler missed planned macro nodes")
    return dict(durations)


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
                or plan["batch"] != b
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
                strategy=args.strategy,
                allow_pdl=not args.no_pdl,
            )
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
        edges = graph_edges(runner.graph)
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
                            runner.physical_cache[f"{kind}.{layer}"][:, :, -1]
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
            path = lib.path if hasattr(lib, "path") else lib.so
            binaries[name] = {
                "name": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        result = dict(
            backend="warp-inst",
            batch=b,
            context=args.context,
            model=args.model.name,
            gpu=device.name,
            gpu_uuid=str(device.uuid),
            torch=torch.__version__,
            cuda=torch.version.cuda,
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
            median_ms=statistics.median(
                s["milliseconds"] for s in samples if not s["warmup"]
            ),
            records=samples,
            passed=all(s["passed"] for s in samples),
        )
        result["clock_state"] = clocks(device)
        if tracer:
            path = args.trace_dir / f"{args.model.name}-B{b}.tsv"
            result["profile_total_us"] = trace_summaries(runner, tracer, path)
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
        "--strategy", choices=("auto", "cuda", "atomic", "live_queue"), default="auto"
    )
    ap.add_argument("--no-pdl", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.warmup < 0 or args.repeats <= 0:
        ap.error("Require nonnegative warmup and positive repeats")
    raise SystemExit(benchmark(args))
