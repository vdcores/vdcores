"""Compare compiled compact/raw tile placement to the fastest regular packed plan."""

import argparse
import ctypes
from dataclasses import replace
import json
import math
from pathlib import Path
import statistics

import torch
from transformers import AutoModelForCausalLM

from executor import DecodeProgram, Policy, build_library
from select_plan import matrix, measure, phase_actions
import packed
import partitioned


@torch.inference_mode()
def run(args):
    probe = DecodeProgram.__new__(DecodeProgram)
    probe.device = torch.device("cuda")
    probe.policy = Policy()
    probe.lib = build_library()
    probe.packed, probe.packed_lib = packed, packed.build_library()
    probe.partitioned = partitioned
    partitioned.bind(probe.lib)
    p, i = ctypes.c_void_p, ctypes.c_int
    probe.lib.wf_partition_restore.argtypes = [p, p, i, i, i, p]
    torch.manual_seed(190)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda"}
    ).eval()
    selected = json.loads(args.policy.read_text())
    records = []
    for phase in args.phases:
        (action,) = phase_actions(phase, True)
        rows, cols = action.rows, action.cols
        count = max(
            1,
            math.ceil(3 * torch.cuda.get_device_properties(0).L2_cache_size / (rows * cols * 1.5)),
        )
        layout = [
            probe.prepare_weight([matrix(model, l, m) for m in action.members])
            for l in range(count)
        ]
        planar = [packed.prepare(probe.packed_lib, w) for w in layout]
        raw = torch.cat([matrix(model, 0, m) for m in action.members])
        x = torch.randn((max(args.batches), cols), device="cuda", dtype=torch.bfloat16)
        residual = torch.randn((max(args.batches), rows), device="cuda", dtype=torch.bfloat16)
        probe.partial = torch.empty((8 * max(args.batches) * rows,), device="cuda")
        probe.retirement_counts = torch.zeros(rows//16, device="cuda", dtype=torch.int32)
        for b in args.batches:
            probe.batch = b
            xt = x[:b]
            res = residual[:b] if phase in ("out", "down") else None
            ref = (xt.float() @ raw.float().T).bfloat16()
            if res is not None:
                ref = ref + res
            cfg = selected[str(b)][f"{rows}x{cols}"]
            direct = replace(action, **cfg)
            control = [
                probe.prepare_weight(
                    [matrix(model, l, m) for m in action.members],
                    "packed",
                    direct.mode,
                    direct.stripe,
                )
                for l in range(count)
            ]

            def bench(job, ws):
                def invoke(i):
                    return probe.dense(job, ws[i], xt, res)

                actual = invoke(0)
                error = (
                    ((actual.float() - ref.float()).abs().mean(1) / ref.float().abs().mean(1))
                    .max()
                    .item()
                )
                if error > 0.005:
                    raise ValueError(f"Incorrect {job} B{b}: {error}")
                if job.last_cta:
                    match = probe.dense(replace(job,last_cta=False),ws[0],xt,res)
                    if not torch.equal(actual,match):
                        raise ValueError(f"Last-arrival collection differs from separate reduction in {job}")
                times = measure(invoke, count, args.repeats)
                if job.last_cta and torch.count_nonzero(probe.retirement_counts).item():
                    raise RuntimeError("A completed replay left live split-K participants")
                records.append(
                    dict(
                        phase=phase,
                        batch=b,
                        warps=job.warps,
                        splits=job.splits,
                        stages=job.stages,
                        backend=job.backend,
                        last_cta=job.last_cta,
                        median_ms=statistics.median(times),
                        samples_ms=times,
                        fp32_ref_mae=error,
                        nbytes=ws[0].nbytes,
                        weight_copies=count,
                    )
                )

            bench(direct, control)
            del control
            for splits in (1, 2, 4, 8):
                ws = [partitioned.prepare(w, cols, splits) for w in planar]
                restored = torch.empty_like(layout[0])
                for original, w in zip(layout, ws):
                    probe.call(
                        "partition_restore", ctypes.byref(w.view()), restored, rows, cols, splits
                    )
                    if not torch.equal(original.view(torch.int16), restored.view(torch.int16)):
                        raise RuntimeError("Partitioning changed BF16 bits")
                for warps in (4, 8):
                    for stages in (1, 4):
                        job = replace(action,backend="partitioned",warps=warps,splits=splits,stages=stages)
                        bench(job,ws)
                        if args.last_cta and splits>1:
                            bench(replace(job,last_cta=True),ws)
                del ws
            runs = [r for r in records if r["phase"] == phase and r["batch"] == b]
            win = min(runs[1:], key=lambda r: r["median_ms"])
            print(
                phase,
                b,
                "packed vs static-placement us",
                round(runs[0]["median_ms"] * 1000, 2),
                round(win["median_ms"] * 1000, 2),
                "choice",
                win["warps"],
                win["splits"],
                win["stages"],
                flush=True,
            )
            args.output.write_text(json.dumps(records, indent=2) + "\n")
        del layout, planar, raw
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--phases", nargs="+", default=["qkv", "out", "gateup", "down", "head"])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--last-cta",action="store_true",help="Compare last-arrival per-tile retirement with the separate reduction")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
