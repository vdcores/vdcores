"""Search compatible compositions using the same CUDA action entry points as decode.

Each phase's output has a canonical BF16 layout. This makes the sum of measured
phase costs separable. End-to-end replay is the check on that cost assumption.
"""
import argparse
from dataclasses import asdict, replace
from itertools import product
import json
import math
from pathlib import Path
import random
import statistics

import torch
from transformers import AutoModelForCausalLM

import packed
from executor import DecodeProgram, Dense, Policy, build_library, layer_schedule, H, VOCAB


def phase_actions(name, grouped):
    if name == "head":
        return (Dense("lm_head", ("lm_head",), VOCAB, H, 8, 1),)
    return tuple(a for a in layer_schedule(Policy(group_weights=grouped)) if a.name == name)


def matrix(model, index, member):
    if member == "lm_head":
        return model.lm_head.weight
    layer = model.model.layers[index]
    owner = layer.self_attn if hasattr(layer.self_attn, member) else layer.mlp
    return getattr(owner, member).weight


def invoke(probe, jobs, weights, x, residual):
    ys = [probe.dense(a, w, x, residual) for a, w in zip(jobs, weights, strict=True)]
    return torch.cat(ys, dim=1) if len(ys) > 1 else ys[0]


def plans(backend):
    if backend == "torch":
        return [(8, 1, 1, 16)]
    # Vary K partition count independently of warp count and load lookahead.
    return list(product((4, 8), (1, 2, 4, 8), (1, 4) if backend == "packed" else (1,),
                        (8, 16, 32) if backend == "bulk" else (16,)))


def measure(fn, n, rounds):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(n):
            fn(i)
    graph.replay()
    samples = []
    for _ in range(rounds):
        a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for _ in range(4):
            graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) / (4 * n))
    return samples


@torch.inference_mode()
def search(args):
    torch.manual_seed(168)
    rng = random.Random(168)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                                 dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    probe = DecodeProgram.__new__(DecodeProgram)
    probe.device = torch.device("cuda")
    probe.policy = Policy()
    probe.early_qkv = False
    probe.lib = build_library()
    probe.packed = packed
    probe.packed_lib = packed.build_library()
    if "bulk" in args.backends:
        import bulk
        probe.bulk = bulk
        probe.bulk_lib = bulk.build_library()
    selected = {str(b): {"groups": {}} for b in args.batches}
    trials = []
    device = torch.cuda.get_device_properties(0)
    options = [(name, grouped) for name in ("qkv", "out", "gateup", "down", "head")
               for grouped in ((True, False) if name in ("qkv", "gateup") else (True,))]
    for name, grouped in options:
        actions = phase_actions(name, grouped)
        rows, cols = sum(j.rows for j in actions), actions[0].cols
        # Rotate through different real layers. Even compressed data exceeds L2.
        copies = math.ceil(3 * device.L2_cache_size / (1.5 * rows * cols))
        x = torch.randn(max(args.batches), cols, device="cuda", dtype=torch.bfloat16)
        residual = torch.randn(max(args.batches), rows, device="cuda", dtype=torch.bfloat16)
        raw = [[[matrix(model, layer, m) for m in a.members] for a in actions]
               for layer in range(copies)]
        for backend in args.backends:
            weights = [[probe.prepare_weight(w, backend) for w in layer] for layer in raw]
            configs = plans(backend)
            rng.shuffle(configs)
            for batch in args.batches:
                probe.batch = batch
                probe.partial = torch.empty(8 * rows * batch, device="cuda")
                res = residual[:batch] if name in ("out", "down") else None
                xt = x[:batch]
                expected = torch.cat([xt.float() @ w.float().T for block in raw[0] for w in block], 1).bfloat16()
                if res is not None:
                    expected += res
                for warps, splits, stages, steps in configs:
                    if backend == "bulk" and cols % (16 * splits * steps):
                        continue
                    jobs = tuple(replace(a, warps=warps, splits=splits, stages=stages, backend=backend, steps=steps)
                                 for a in actions)
                    def execute(i):
                        return invoke(probe, jobs, weights[i], xt, res)
                    actual = execute(0)
                    relative = ((expected.float() - actual.float()).abs().mean(1) /
                                expected.abs().float().mean(1)).max().item()
                    if not relative <= .006:
                        raise ValueError(f"Invalid projection {jobs} B{batch}: {relative}")
                    times = measure(execute, copies, args.rounds)
                    trials.append(dict(phase=name, grouped=grouped, batch=batch, copies=copies,
                                       jobs=[asdict(a) for a in jobs], milliseconds=times,
                                       relative_mae=relative, median_ms=statistics.median(times)))
            del weights
        for b in args.batches:
            best = min((r for r in trials if r["phase"] == name and r["batch"] == b),
                       key=lambda r: r["median_ms"])
            choice = selected[str(b)]
            if name in ("qkv", "gateup"):
                choice["groups"][name] = best["grouped"]
            for a in best["jobs"]:
                key = f"{a['name']}:{a['rows']}x{a['cols']}"
                choice[key] = {k: a[k] for k in ("backend", "warps", "splits", "stages", "steps")}
        args.output.write_text(json.dumps(selected, indent=2) + "\n")
        args.output.with_suffix(".samples.json").write_text(json.dumps(trials, separators=(",", ":"))+"\n")
        print(name, "grouped" if grouped else "separate",
              [round(min(t["median_ms"] for t in trials if t["phase"] == name and t["batch"] == b)*1e3, 2)
               for b in args.batches], "us", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batches", nargs="+", type=int, default=list(range(1, 9)))
    parser.add_argument("--backends", nargs="+", choices=("packed", "mma", "stream", "torch", "bulk"),
                        default=("packed", "stream", "torch"))
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1 or any(b not in range(1,9) for b in args.batches):
        parser.error("Use positive rounds and batches in 1..8")
    search(args)
