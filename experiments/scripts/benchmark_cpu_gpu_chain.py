"""One matched CPU/GPU chain on coherent hardware; does not run the VDCores VM."""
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


def summarize(values):
    ordered = sorted(values)
    return {"count": len(values), "median_ns": statistics.median(values),
            "p95_ns": ordered[math.ceil(.95 * len(ordered)) - 1], "max_ns": ordered[-1]}


def collect_environment(torch, handoff_runtime, extra_sources=()):
    sources = ["src/torch_handoff.cu", "experiments/native/cpu_gpu_chain.cu",
               "setup_handoff.py", "python/dae/__init__.py",
               "experiments/scripts/benchmark_cpu_gpu_chain.py", *extra_sources]
    return {
        "python": sys.version, "platform": platform.platform(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "capabilities": dict(handoff_runtime.handoff_capabilities()),
        "gpu_status_before": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used", "--format=csv"], text=True),
        "nvcc": subprocess.check_output(["nvcc", "--version"], text=True),
        "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
        "extension_sha256": hashlib.sha256(Path(handoff_runtime.__file__).read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.iterations <= 0 or args.warmup < 0 or args.trials <= 0:
        parser.error("iterations/trials must be positive; warmup must be nonnegative")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    directory = args.output_dir or ROOT / "experiments/results/cpu_gpu_chain" / stamp
    if directory.exists():
        parser.error("choose a fresh output directory")

    import torch
    from dae import handoff_runtime

    environment = collect_environment(torch, handoff_runtime)
    # Integer-valued float64 fixtures give an exact, independent CPU oracle.
    fixtures = [[i % 17 - 8 for i in range(1024)],
                [(i * 7) % 23 - 11 for i in range(1024)]]
    inputs = [torch.tensor(values, dtype=torch.float64, device="cuda") for values in fixtures]
    expected = [float(sum(x * x for x in values)) for values in fixtures]
    payload = torch.empty(3, dtype=torch.float64, device="cpu")
    counter = torch.zeros(1, dtype=torch.int32, device="cpu")
    validations = []
    for fixture, (device_input, reference) in enumerate(zip(inputs, expected)):
        check = handoff_runtime.benchmark_cpu_gpu_chain(device_input, payload, counter, reference, 0, 2)
        validations.append({"fixture": fixture, "passed": True,
                            "checked_chains": check["checked_chains"],
                            "expected_a": check["expected_a"], "expected_c": check["expected_c"]})
    runs = []
    for trial in range(args.trials):
        run = dict(handoff_runtime.benchmark_cpu_gpu_chain(
            inputs[0], payload, counter, expected[0], args.warmup, args.iterations))
        run["trial"] = trial + 1
        for method in ("traditional", "custom"):
            run[method]["summary"] = {metric: summarize(run[method][metric])
                                       for metric in ("latency_ns", "host_thread_cpu_ns")}
        runs.append(run)
        print(f"Trial {trial + 1}: traditional={run['traditional']['summary']['latency_ns']['median_ns']/1000:.3f} us, "
              f"custom={run['custom']['summary']['latency_ns']['median_ns']/1000:.3f} us", flush=True)

    result = {"experiment": "standalone_cpu_gpu_chain", "created_at_utc": stamp,
              "scope": "shared-counter bridge only; VDCores VM not executed",
              "task": "a=sum(x*x), CPU b=2*a+1, GPU c=3*b; 1024 float64 inputs",
              "payload": "GPU input resident; three ordinary coherent CPU float64 scalars; CPU int32 counter",
              "timing": "host steady clock before producer submission through stream synchronization after consumer",
              "cpu_timing": "host-thread CPU time per complete chain, not isolated polling cost",
              "ordering": "within each trial alternate traditional-first and custom-first pairs",
              "configuration": {"iterations": args.iterations, "warmup": args.warmup, "trials": args.trials},
              "environment": environment, "validation": validations, "runs": runs}
    lines = ["# First matched CPU/GPU chain", "", f"Run: {stamp} (UTC).", "",
             "This measures the standalone shared-counter bridge on GH200. The VDCores GPU VM does not run.", "",
             "GPU computes `a=sum(x*x)` over 1,024 values; CPU computes `b=2a+1`; GPU computes `c=3b`.", "",
             "Traditional uses CUDA-event polling and then launches a plain consumer. Custom uses counter notification and a prequeued waiting consumer. Both use identical coherent scalar buffers and arithmetic.", "",
             "| Trial | Traditional median / p95 (us) | Custom median / p95 (us) | Latency reduction |",
             "| --- | ---: | ---: | ---: |"]
    reductions = []
    for run in runs:
        normal, custom = [run[m]["summary"]["latency_ns"] for m in ("traditional", "custom")]
        reduction = 100 * (1 - custom["median_ns"] / normal["median_ns"])
        reductions.append(reduction)
        lines.append(f"| {run['trial']} | {normal['median_ns']/1000:.3f} / {normal['p95_ns']/1000:.3f} | "
                     f"{custom['median_ns']/1000:.3f} / {custom['p95_ns']/1000:.3f} | {reduction:.2f}% |")
    direction = "lower" if min(reductions) > 0 else "higher" if max(reductions) < 0 else "mixed"
    lines += ["", f"Custom median latency was {direction} across these trials. Negative reduction means a regression.", "",
              "| Trial | Traditional host-thread CPU median (us) | Custom host-thread CPU median (us) |",
              "| --- | ---: | ---: |"]
    for run in runs:
        lines.append(f"| {run['trial']} | {run['traditional']['summary']['host_thread_cpu_ns']['median_ns']/1000:.3f} | "
                     f"{run['custom']['summary']['host_thread_cpu_ns']['median_ns']/1000:.3f} |")
    checked = sum(v["checked_chains"] for v in validations) + sum(r["checked_chains"] for r in runs)
    lines += ["", f"Correctness: {checked:,} chains checked, including warmup and two distinct validation fixtures. "
              "Every producer, CPU result, and final GPU result matched the exact CPU oracle.", "",
              f"Each trial has {args.warmup} warmup pairs and {args.iterations} measured pairs. Allocation, input upload, stream/event creation, reference checks, Python dispatch, and result storage are outside latency timing. "
              "Native host submission, polling, CPU arithmetic, both GPU operations, and final stream completion are inside.", "",
              "The input is resident on the GPU. The payload scalars live in coherent host memory in both methods. No explicit bulk copy is benchmarked; coherent accesses still generate memory/interconnect traffic.", "",
              "Limits: one tiny fixed chain on one idle GH200; synthetic CPU arithmetic; no contention study. "
              "The custom producer publishes a system-scope atomic and its consumer waits on the CPU. These costs are included, not isolated. "
              "This does not establish a VDCores runtime speedup or performance on other workloads.", "",
              "Reproduce from the matching source snapshot:", "", "```bash",
              "TORCH_CUDA_ARCH_LIST=9.0 python3 setup_handoff.py build_ext --inplace --build-temp build/handoff",
              "python3 experiments/scripts/benchmark_cpu_gpu_chain.py --iterations 1000 --warmup 100 --trials 3 --output-dir /tmp/cpu-gpu-chain-new",
              "```", "", "If distro Torch lacks PyBind headers, add the installed `pybind11.get_include()` directory to `CPATH` for the build.", "",
              "[Raw samples, environment, and source hashes](results.json)."]
    directory.mkdir(parents=True)
    (directory / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (directory / "README.md").write_text("\n".join(lines) + "\n")
    print(f"Saved {directory}")


if __name__ == "__main__":
    main()
