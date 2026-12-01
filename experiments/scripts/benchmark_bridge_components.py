"""Measure the bridge handoffs and two smaller notification controls."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from benchmark_cpu_gpu_chain import ROOT, collect_environment, summarize

DESCRIPTIONS = {
    "notification": (
        "GPU sums 1,024 squared resident values; CPU observes and reads the result. "
        "Traditional polls a CUDA event; custom polls the producer's shared counter.",
        "Host time before producer submission through CPU reading its output. "
        "Includes launch, reduction, notification and observation; excludes final stream drain. "
        "This is submission-to-observation latency, not pure atomic latency."),
    "continuation": (
        "CPU writes b; GPU computes c=3b. Traditional launches a plain consumer. "
        "Custom releases an already-running consumer, whose readiness was confirmed before timing.",
        "Host time before writing b through consumer stream completion. "
        "Excludes custom prelaunch and readiness polling, and excludes calculating b. "
        "Includes publication, launch or release, arithmetic and common completion observation. "
        "This measures the benefit when a waiting consumer is already available, not its total cost."),
    "matched_notification": (
        "Both methods run the same reducing producer and publish the counter. "
        "The baseline polls a CUDA event; custom polls the counter.",
        "Producer submission through CPU reading its output. The counter store is present "
        "in both paths, but the event still reports kernel completion while the counter can report earlier."),
    "empty_notification": (
        "Both methods run the same trivial producer, which writes one input value and publishes "
        "the counter. The baseline polls a CUDA event; custom polls the counter.",
        "Producer submission through CPU reading its output. This removes the 1,024-value reduction, "
        "but still includes kernel launch, output write and notification."),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=[*DESCRIPTIONS, "both", "all"], default="both")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.iterations <= 0 or args.warmup < 0 or args.trials <= 0:
        parser.error("iterations/trials must be positive; warmup must be nonnegative")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    directory = args.output_dir or ROOT / "experiments/results/bridge_components" / stamp
    if directory.exists():
        parser.error("choose a fresh output directory")

    import torch
    from dae import handoff_runtime

    environment = collect_environment(
        torch, handoff_runtime, ["experiments/scripts/benchmark_bridge_components.py"])
    fixtures = [[i % 17 - 8 for i in range(1024)], [(i * 7) % 23 - 11 for i in range(1024)]]
    inputs = [torch.tensor(x, dtype=torch.float64, device="cuda") for x in fixtures]
    expected = [float(sum(x * x for x in values)) for values in fixtures]
    payload = torch.empty(3, dtype=torch.float64, device="cpu")
    counter = torch.zeros(1, dtype=torch.int32, device="cpu")
    experiments = (["notification", "continuation"] if args.experiment == "both" else
                   list(DESCRIPTIONS) if args.experiment == "all" else [args.experiment])
    results = {}
    lines = ["# Bridge component measurements", "", f"Run: {stamp} (UTC).", "",
             "Standalone bridge only. These experiments do not execute the VDCores VM.", ""]
    for name in experiments:
        notification = name != "continuation"
        signal_baseline = name in ("matched_notification", "empty_notification")
        empty_producer = name == "empty_notification"
        reference_values = [float(values[0]) for values in fixtures] if empty_producer else expected
        checks = []
        for fixture, (device_input, reference) in enumerate(zip(inputs, reference_values)):
            check = handoff_runtime.benchmark_bridge_component(
                device_input, payload, counter, reference, notification, 0, 2,
                signal_baseline, empty_producer)
            checks.append({"fixture": fixture, "expected_a": reference,
                           "expected_c": 3 * (2 * reference + 1), **dict(check)})
        runs = []
        description, timing = DESCRIPTIONS[name]
        lines += [f"## {name.capitalize()}", "", description, "", timing, "",
                  "| Trial | Traditional median / p95 (us) | Custom median / p95 (us) | Median reduction |",
                  "| --- | ---: | ---: | ---: |"]
        for trial in range(args.trials):
            run = dict(handoff_runtime.benchmark_bridge_component(
                inputs[0], payload, counter, reference_values[0], notification,
                args.warmup, args.iterations, signal_baseline, empty_producer))
            run["trial"] = trial + 1
            for method in ("traditional", "custom"):
                run[method]["summary"] = {metric: summarize(run[method][metric])
                                         for metric in ("latency_ns", "host_thread_cpu_ns")}
            normal, custom = [run[m]["summary"]["latency_ns"] for m in ("traditional", "custom")]
            reduction = 100 * (1 - custom["median_ns"] / normal["median_ns"])
            lines.append(f"| {trial + 1} | {normal['median_ns']/1000:.3f} / {normal['p95_ns']/1000:.3f} | "
                         f"{custom['median_ns']/1000:.3f} / {custom['p95_ns']/1000:.3f} | {reduction:.2f}% |")
            runs.append(run)
            print(f"{name}, trial {trial + 1}: median reduction {reduction:.2f}%", flush=True)
        checked = sum(r["checked_operations"] for r in checks + runs)
        lines += ["", f"Correctness: {checked:,} operations checked against exact CPU references, "
                  "including two input fixtures and warmup. Negative reduction means a regression.", ""]
        results[name] = {"description": description, "timing": timing, "validation": checks, "runs": runs}
    lines += [f"Each experiment uses {args.trials} trials, {args.warmup} warmup pairs and "
              f"{args.iterations} measured pairs per trial, alternating method order each pair.", "",
              "Both methods use the same arithmetic and coherent host scalar payloads. "
              "Allocation, Python dispatch and correctness assertions are outside timing. "
              "Host-thread CPU time is recorded separately in the JSON; its interval also includes wall-clock read overhead.", "",
              "These are separate operating conditions. Do not add their medians or subtract them from the full-chain result "
              "to claim an exact breakdown. A waiting kernel occupies GPU resources; this test has no competing workload. "
              "Neither experiment measures bulk copies or establishes application performance.", "",
              "[Raw samples, CPU-time summaries, versions and source hashes](results.json)."]
    result = {"created_at_utc": stamp, "configuration": {"warmup": args.warmup, "iterations": args.iterations,
              "trials": args.trials}, "environment": environment, "experiments": results}
    directory.mkdir(parents=True)
    (directory / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (directory / "README.md").write_text("\n".join(lines) + "\n")
    print(f"Saved {directory}")


if __name__ == "__main__":
    main()
