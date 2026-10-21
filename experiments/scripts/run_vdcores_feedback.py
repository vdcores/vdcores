"""Plan, inspect, or explicitly execute the original-VDCores feedback experiment."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments" / "python"))
from dae_experiments.vdcores_readiness import HardwareSnapshot, assess, experiment_plan, probe_local


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan-only", action="store_true", help="no Torch/CUDA imports or execution")
    modes.add_argument("--preflight", action="store_true", help="inspect local capabilities without launching kernels")
    modes.add_argument("--execute", action="store_true", help="explicitly run original VDCores; compatible GPU required")
    parser.add_argument("--snapshot", type=Path, help="assess saved hardware JSON instead of inspecting this machine")
    parser.add_argument("--require-coherent", action="store_true", help="also require existing coherent-counter capabilities")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--validate-only", action="store_true", help="execute only the untimed all-frame attention validation")
    parser.add_argument("--validation-frames", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--poll-us", type=float, default=50)
    parser.add_argument("--timeout-s", type=float, default=60)
    parser.add_argument("--mean-error-limit", type=float, default=.05)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.snapshot is not None and not args.preflight:
        parser.error("--snapshot is only valid with --preflight")
    if args.require_coherent and not args.preflight:
        parser.error("--require-coherent is only a preflight check, not an execution transport")
    if args.device < 0:
        parser.error("device must be nonnegative")
    if args.validate_only and not args.execute:
        parser.error("--validate-only requires --execute")
    if args.execute and args.output is None:
        parser.error("--execute requires --output to preserve results or a failure record")
    if args.workers not in range(1, 33) or args.validation_frames not in range(1, 101):
        parser.error("workers must be 1..32 and validation-frames 1..100")
    if args.iterations + args.warmup > 10_000 or args.repeats > 20:
        parser.error("experiment exceeds bounded frame/trial limits")
    if not math.isfinite(args.poll_us) or args.poll_us < 0 or not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("invalid polling interval or timeout")
    if not math.isfinite(args.mean_error_limit) or args.mean_error_limit <= 0:
        parser.error("mean-error-limit must be finite and positive")
    if args.output is not None and args.output.exists():
        parser.error("output exists; choose a fresh path")
    try:
        experiment_plan(iterations=args.iterations, warmup=args.warmup, repeats=args.repeats)
    except ValueError as error:
        parser.error(str(error))
    return args


def write_result(result, output):
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
    print(encoded)


def main():
    args = parse_args()
    if args.plan_only:
        write_result(experiment_plan(iterations=args.iterations, warmup=args.warmup, repeats=args.repeats), args.output)
        return 0
    if args.snapshot is not None:
        values = json.loads(args.snapshot.read_text())
        snapshot = HardwareSnapshot.from_dict(values.get("snapshot", values))
        source = "supplied_snapshot_not_live_hardware_verification"
    else:
        snapshot, source = probe_local(args.device), "local_capability_inspection_no_kernels"
    result = assess(snapshot)
    result.update(mode="preflight", hardware_execution_performed=False, inspection_source=source)
    if args.execute:
        if not result["stream_feedback_eligible"]:
            result.update(mode="execution_blocked", experiment_completed=False)
            write_result(result, args.output)
            return 2
        from dae_experiments.vdcores_feedback_experiment import execute_experiment
        report, status = execute_experiment(args, result, ROOT)
        write_result(report, args.output)
        return status
    write_result(result, args.output)
    ready_key = "existing_coherent_chain_eligible" if args.require_coherent else "stream_feedback_eligible"
    return 0 if result[ready_key] else 2


if __name__ == "__main__":
    raise SystemExit(main())
