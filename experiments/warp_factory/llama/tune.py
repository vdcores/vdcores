"""Benchmark packed BF16 projections with a rotating weight set larger than L2."""

import argparse
import dataclasses
import json
import statistics
from pathlib import Path

import torch

from executor import DecodeProgram, Dense, Policy, build_library


@torch.inference_mode()
def run(args):
    b = max(args.batches)
    probe = DecodeProgram.__new__(DecodeProgram)
    probe.lib = build_library()
    probe.policy = Policy()
    probe.device = torch.device("cuda")
    device = torch.cuda.get_device_properties(0)
    shapes = [(6144, 4096), (4096, 4096), (28672, 4096), (4096, 14336), (128256, 4096)]
    records = []
    optima = {}
    for rows, cols in shapes:
        copies = max(2, (3 * device.L2_cache_size) // (rows * cols * 2) + 1)
        x = torch.randn((b, cols), device="cuda", dtype=torch.bfloat16)
        matrices = [
            torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) for _ in range(copies)
        ]
        packed = [probe.prepare_weight([m], args.backend) for m in matrices]
        probe.partial = torch.empty(8 * b * rows, device="cuda")
        for batch in args.batches:
            probe.batch = batch
            ref = (x[:batch].float() @ matrices[0].float().T).to(torch.bfloat16)
            for warps in (4, 8):
                for splits in (1, 2, 4, 8):
                    job = Dense("test", ("test",), rows, cols, warps, splits, args.backend)
                    test = probe.dense(job, packed[0], x[:batch])
                    rel = ((test - ref).abs().float().mean() / ref.abs().float().mean()).item()
                    if rel >= 0.002:
                        raise ValueError(
                            f"Incorrect dot output {job} at B={batch}, relative MAE {rel}"
                        )
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        for w in packed:
                            probe.dense(job, w, x[:batch])
                    g.replay()
                    times = []
                    for _ in range(args.repeats):
                        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        start.record()
                        for _ in range(3):
                            g.replay()
                        end.record()
                        end.synchronize()
                        times.append(start.elapsed_time(end) / (3 * copies))
                    ms = statistics.median(times)
                    records.append(
                        dict(
                            rows=rows,
                            cols=cols,
                            batch=batch,
                            warps=warps,
                            splits=splits,
                            backend=args.backend,
                            copies=copies,
                            mae=rel,
                            samples_ms=times,
                            ms=ms,
                            effective_TBs=(rows * cols * 2) / (ms * 1e9),
                        )
                    )
                    del g
            best = min(
                (
                    r
                    for r in records
                    if r["rows"] == rows and r["cols"] == cols and r["batch"] == batch
                ),
                key=lambda r: r["ms"],
            )
            optima.setdefault(str(batch), {})[f"{rows}x{cols}"] = {
                k: best[k] for k in ("warps", "splits", "backend")
            }
            print(
                "best",
                batch,
                rows,
                cols,
                best["warps"],
                best["splits"],
                round(best["effective_TBs"], 3),
                "TB/s",
                flush=True,
            )
            args.output.write_text(json.dumps(optima, indent=2) + "\n")
            args.output.with_suffix(".samples.json").write_text(
                json.dumps(records, indent=2) + "\n"
            )
        del matrices, packed, x
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("mma", "stream"), default="mma")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--repeats", type=int, default=5)
    run(parser.parse_args())
