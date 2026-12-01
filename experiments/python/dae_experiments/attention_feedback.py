"""Conventional CPU -> original VDCores attention -> CPU feedback loop."""
from contextlib import redirect_stdout
import io
import math
from pathlib import Path
import runpy
import sys
import time


def load_split_attention_state(root: Path):
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("The current VDCores build requires a Hopper CUDA GPU")
    target = root / "app/python/attention_split_kv.py"
    old_argv, old_path = sys.argv[:], sys.path[:]
    try:
        sys.argv = [str(target)]
        sys.path.insert(0, str(target.parent))
        with redirect_stdout(io.StringIO()):
            state = runpy.run_path(str(target), run_name="__main__")
        torch.cuda.synchronize()
        return state
    finally:
        sys.argv, sys.path[:] = old_argv, old_path


def check_attention_output(state, limit=.05):
    """Compare with the app's reference, outside benchmark timing."""
    _, expected = state["gqa_ref"]()
    actual = state["matO_attn_view"].float()
    expected = expected.reshape(actual.shape).float()
    error = float((actual - expected).abs().mean().item())
    scale = float(expected.abs().mean().item())
    normalized = error / max(scale, 1e-12)
    if not math.isfinite(normalized) or normalized > limit:
        raise AssertionError(f"attention error {normalized} exceeds {limit}")
    return normalized


def run_feedback(state, *, frames, warmup=0, base_query=None, check_attention=False):
    """One serial loop; timings include copies, launch, CPU work, and Python.

    A CPU-only test double can check wiring. Hardware execution uses the
    original app's Launcher; this function supplies no replacement GPU kernel.
    """
    if frames <= 0 or warmup < 0:
        raise ValueError("frames must be positive and warmup nonnegative")
    query, output = state["matQ"], state["matO_attn_view"]
    base = query.detach().cpu().clone() if base_query is None else base_query.clone()
    control = 0.
    rows = []
    for frame in range(warmup + frames):
        start = time.perf_counter_ns()
        next_query = (base.float() * (1 + .25 * control) + .001 * (frame % 7)).to(base.dtype)
        # Update in place: the original app's TMA descriptors hold these addresses.
        query.copy_(next_query)
        output.zero_()
        state["dae"].launch()  # Blocking conventional completion.
        host_output = output.detach().float().cpu()
        rms = float(host_output.double().square().mean().sqrt().item())
        control = .8 * control + .2 * math.tanh(64 * rms)
        elapsed = time.perf_counter_ns() - start
        if not math.isfinite(rms):
            raise AssertionError("attention produced nonfinite output")
        error = check_attention_output(state) if check_attention else None
        if frame >= warmup:
            row = {"frame": frame, "latency_ns": elapsed, "rms": rms, "control": control}
            if error is not None:
                row["attention_normalized_mean_error"] = error
            rows.append(row)
    return rows
