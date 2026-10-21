"""Future hardware experiment orchestration; never used as a CPU simulator."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib
from pathlib import Path
import platform
import subprocess
import sys


def measure_frames(result, warmup):
    from .embedded_experiment import summarize
    rows = [r for r in result["frames"] if r["frame"] >= warmup]
    if not rows:
        raise ValueError("no measured frames after warmup")
    first, last = min(r["admitted_ns"] for r in rows), max(r["end_ns"] for r in rows)
    return {"latency": summarize([r["end_ns"] - r["admitted_ns"] for r in rows]),
            "throughput_frames_per_second": len(rows) * 1e9 / max(1, last - first),
            "scope": "single-lane host query preparation, original VM, readback, audited CPU control, and Python coordination"}


def _command(root, *command):
    result = subprocess.run(command, cwd=root, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def execute_experiment(args, readiness, root: Path):
    """Requires LIVE eligibility; the CLI never accepts a snapshot for execution.

    Records partial failure honestly. No code here supplies a Torch-GPU replacement
    for original attention. Correctness reference operations are not timed trials.
    """
    if not readiness["stream_feedback_eligible"]:
        raise ValueError("actual VDCores execution did not pass live capability screening")
    import torch
    from .attention_feedback import SplitAttentionFeedback, load_split_attention_state, run_feedback

    sources = ["experiments/python/dae_experiments/attention_feedback.py",
           "experiments/python/dae_experiments/vdcores_readiness.py",
           "experiments/python/dae_experiments/vdcores_feedback_experiment.py", "python/dae/graph_execution.py",
               "python/dae/launcher.py", "app/python/attention_split_kv.py",
               "src/runtime.cu", "src/torch_runtime.cu", "include/task/attention.cuh",
               "experiments/scripts/run_vdcores_feedback.py"]
    result = {"schema_version": 1, "experiment": "vdcores_split_attention_cpu_feedback",
              "mode": "hardware_validation" if args.validate_only else "hardware_comparison",
              "created_at": datetime.now(timezone.utc).isoformat(), "experiment_completed": False,
              "hardware_execution_performed": False, "hardware_validation_status": "not_completed",
              "completion_transport": "stream completion and owned readback; NOT coherent shared counter",
              "gpu_executor": "original_vdcores_launcher", "readiness": readiness,
              "configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "environment": {"python": sys.version, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                              "platform": platform.platform(), "git_revision": _command(root, "git", "rev-parse", "HEAD"),
                              "git_status": _command(root, "git", "status", "--short"),
                              "source_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in sources}},
              "runs": []}
    stage = "setup"
    try:
        torch.set_num_threads(1)
        runtime_path = Path(importlib.import_module("dae.runtime").__file__).resolve()
        result["environment"].update(runtime_module_path=str(runtime_path),
                                     runtime_binary_sha256=hashlib.sha256(runtime_path.read_bytes()).hexdigest())
        result["hardware_execution_performed"] = True  # App setup creates CUDA tensors.
        state, setup_log = load_split_attention_state(root, args.device)
        result["setup_log"] = setup_log
        base_query = state["matQ"].detach().cpu().clone()
        stage = "validation"
        print("[launch] original VDCores attention feedback validation", file=sys.stderr, flush=True)
        binding = SplitAttentionFeedback(state, base_query=base_query, check_attention=True,
                                         mean_error_limit=args.mean_error_limit)
        validation = run_feedback(binding, frames=args.validation_frames, workers=args.workers,
                                  poll_us=args.poll_us, timeout_s=args.timeout_s)
        result["validation"] = {"host_correctness": validation["host_correctness"],
                                "attention_reference_checks": len(binding.reference_errors),
                                "max_attention_normalized_mean_error": max(binding.reference_errors),
                                "scope": "separate all-frame validation phase; excluded from timing comparisons"}
        if not args.validate_only:
            stage = "measurement"
            for repeat in range(args.repeats):
                for blocking in ((True, False) if repeat % 2 == 0 else (False, True)):
                    binding = SplitAttentionFeedback(state, base_query=base_query,
                                                     mean_error_limit=args.mean_error_limit)
                    run = run_feedback(binding, frames=args.warmup + args.iterations, blocking=blocking,
                                       workers=args.workers, poll_us=args.poll_us, timeout_s=args.timeout_s)
                    # The last frame's actual matQ/output are still bound. Validate
                    # after timing stops, before any subsequent trial overwrites them.
                    error = binding.validate_current_attention()
                    run.update(repeat=repeat,
                               method="blocking_launcher" if blocking else "async_stream_completion",
                               final_attention_normalized_mean_error=error,
                               attention_check_scope="separate initial validation plus each trial's final frame")
                    run["measurements"] = measure_frames(run, args.warmup)
                    for frame in run["frames"]:
                        frame["output"] = frame["output"].tolist()
                    result["runs"].append(run)
                    print(f'[trial] {run["method"]} repeat={repeat} completed', file=sys.stderr, flush=True)
        result.update(experiment_completed=True, hardware_validation_status="passed_for_this_recorded_run")
        return result, 0
    except (Exception, KeyboardInterrupt) as error:
        result.update(hardware_validation_status="failed_or_incomplete",
                      error={"stage": stage, "type": type(error).__name__, "message": str(error)})
        return result, 130 if isinstance(error, KeyboardInterrupt) else 1
