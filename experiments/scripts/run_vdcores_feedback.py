"""Validate and time a conventional feedback loop on actual VDCores attention.

This is a baseline only. It does not use or benchmark the custom shared counter.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments/python"))
from dae_experiments.attention_feedback import check_attention_output, load_split_attention_state, run_feedback


def source_hashes():
    # A working-tree snapshot can be measured without a .git directory.
    paths = []
    for directory in ("src", "include", "python/dae", "app/python", "tools", "build/generated"):
        paths += [p for p in (ROOT / directory).rglob("*")
                  if p.is_file() and p.suffix in (".py", ".cu", ".cuh", ".h", ".inc")]
    paths += [ROOT / p for p in ("Makefile", "setup.py",
              "experiments/scripts/run_vdcores_feedback.py",
              "experiments/python/dae_experiments/attention_feedback.py")]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.iterations <= 0 or args.warmup < 0 or args.trials <= 0:
        parser.error("iterations/trials must be positive and warmup nonnegative")
    if args.output is not None and args.output.exists():
        parser.error("choose a new output path")

    import torch
    from dae import runtime

    torch.set_num_threads(1)
    result = {
        "experiment": "vdcores_conventional_attention_feedback",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU query -> blocking VDCores attention -> full output readback -> CPU control",
        "timing": "Python perf_counter_ns around query preparation/copy, output clear, Launcher.launch, float32 full output readback, RMS and control update",
        "reference_limit": .05,
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "gpu_status_before": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used", "--format=csv"], text=True),
            "nvcc": subprocess.check_output(["nvcc", "--version"], text=True),
            "source_sha256": source_hashes(),
            "extension_sha256": hashlib.sha256(Path(runtime.__file__).read_bytes()).hexdigest(),
            "supported_compute_ops": list(runtime.supported_compute_ops),
        },
        "configuration": {"iterations": args.iterations, "warmup": args.warmup, "trials": args.trials},
        "validation": [], "runs": [],
    }
    phase = "load_split_attention_state"
    try:
        state = load_split_attention_state(ROOT)
        base = state["matQ"].detach().cpu().clone()
        result["workload"] = {name: state[name] for name in
                              ("KV_SEQ_LEN", "HEAD_DIM", "NUM_REQ", "NUM_Q_HEAD", "NUM_KV_HEAD", "split_kv", "num_sms")}
        result["shared_memory_bytes"] = state["dae"].smem_size
        phase = "changing_query_reference_validation"
        # Every changing-query validation frame uses the app's existing reference.
        result["validation"] = run_feedback(state, frames=3, base_query=base, check_attention=True)
        for trial in range(args.trials):
            phase = f"trial_{trial + 1}"
            rows = run_feedback(state, frames=args.iterations, warmup=args.warmup, base_query=base)
            error = check_attention_output(state)
            samples = sorted(row["latency_ns"] for row in rows)
            result["runs"].append({"trial": trial + 1, "median_ns": statistics.median(samples),
                "p95_ns": samples[math.ceil(.95 * len(samples)) - 1],
                "final_attention_normalized_mean_error": error, "frames": rows})
            print(f"Trial {trial + 1}: median {statistics.median(samples)/1e6:.3f} ms, normalized error {error:.6f}", flush=True)
        result["status"] = "passed"
    except Exception as error:
        result.update(status="failed", failure_phase=phase, error_type=type(error).__name__, error=str(error))
        raise
    finally:
        encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as stream:
                stream.write(encoded)
        else:
            print(encoded, end="")


if __name__ == "__main__":
    main()
