"""Bind the EXISTING VDCores split-attention app to a host feedback loop.

No GPU fallback: hardware execution uses the original Launcher and fixed TMA
buffers. CPU test doubles exercise contracts only. Importing this module does
not import Torch/CUDA; load_split_attention_state is explicitly hardware-only.
"""
from __future__ import annotations

from contextlib import nullcontext, redirect_stdout
import hashlib
import io
import math
from pathlib import Path
import runpy
import sys
import time

from dae.graph_execution import Task, TaskGraph, VDCoresTaskBackend, execute_graph
from dae.heterogeneous import OperationSpec
from .vdcores_readiness import REQUIRED_SHARED_BYTES, REQUIRED_SMS


def load_split_attention_state(root: Path, device=0):
    import torch
    target = root / "app/python/attention_split_kv.py"
    old_argv, old_path = sys.argv[:], sys.path[:]
    output = io.StringIO()
    try:
        sys.argv = [str(target)]  # dae_app prepares the app, without -l/-b.
        sys.path.insert(0, str(target.parent))
        with torch.cuda.device(device), redirect_stdout(output):
            state = runpy.run_path(str(target), run_name="__main__")
            torch.cuda.current_stream().synchronize()  # Initialization, not timing.
    finally:
        sys.argv, sys.path[:] = old_argv, old_path
    if state["dae"].num_sms != REQUIRED_SMS or state["dae"].smem_size != REQUIRED_SHARED_BYTES:
        raise RuntimeError("original workload resource requirements changed; update the readiness contract")
    if state["matQ"].device.type != "cuda":
        raise RuntimeError("actual VDCores execution requires CUDA buffers; no CPU fallback")
    return state, output.getvalue()


def _query_hash(query):
    import torch
    return hashlib.sha256(query.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _query_from_control(base, frame, previous):
    return (base.float() * (1 + .25 * previous) + .001 * (frame % 7)).to(base.dtype).contiguous()


class SplitAttentionFeedback:
    """Exclusive reusable app buffers; host outputs are independent copies."""
    def __init__(self, state, *, base_query=None, check_attention=False, mean_error_limit=.05):
        import torch
        if not math.isfinite(mean_error_limit) or mean_error_limit <= 0:
            raise ValueError("mean error limit must be finite and positive")
        self.torch, self.state, self.launcher = torch, state, state["dae"]
        self.query, self.output = state["matQ"], state["matO_attn_view"]
        if self.query.dtype != torch.bfloat16:
            raise ValueError("existing attention query must use bfloat16")
        base = self.query.detach().cpu() if base_query is None else base_query
        if base.device.type != "cpu" or tuple(base.shape) != tuple(self.query.shape) or base.dtype != self.query.dtype:
            raise ValueError("base query must be a matching CPU bfloat16 tensor")
        self.base_query = base.clone().contiguous()
        self.check_attention, self.mean_error_limit = check_attention, mean_error_limit
        self.records, self.reference_errors = [], []
        self._pending = None
        self._closed = False

    def device_context(self):
        return self.torch.cuda.device(self.query.device) if self.query.device.type == "cuda" else nullcontext()

    def preprocess(self, frame, previous, *, device):
        if device != "cpu" or type(frame) is not int or frame < 0:
            raise ValueError("query preparation requires CPU and a nonnegative frame index")
        return _query_from_control(self.base_query, frame, float(previous[0]))

    @staticmethod
    def gpu_placeholder(*args, **kwargs):
        raise RuntimeError("attention must execute through the original VDCores Launcher, never Torch fallback")

    def graph(self):
        return TaskGraph([
            Task(OperationSpec("preprocess", self.query.numel(), devices=("cpu",)),
                 ("frame", "previous"), self.preprocess),
            Task(OperationSpec("attention", self.query.numel(), ("preprocess",), ("gpu",)),
                 ("preprocess",), self.gpu_placeholder, gpu_executor="vdcores"),
            Task(OperationSpec("control", self.output.numel(), ("attention",), ("cpu",)),
                 ("attention", "previous"), self.control),
        ])

    def prepare(self, task, arguments):
        if self._closed or self._pending is not None:
            raise RuntimeError("attention binding is closed or has an outstanding frame")
        if task.operation.name != "attention" or len(arguments) != 1:
            raise ValueError("attention binding received the wrong operation/arguments")
        query = arguments[0]
        if (not isinstance(query, self.torch.Tensor) or query.device.type != "cpu" or query.dtype != self.query.dtype or
                tuple(query.shape) != tuple(self.query.shape) or not query.is_contiguous()):
            raise ValueError("query must be a matching contiguous CPU bfloat16 tensor")
        if not self.torch.isfinite(query).all():
            raise ValueError("query contains nonfinite values")
        self._pending = {"frame": len(self.records), "query_sha256": _query_hash(query)}
        # Keep TMA pointers/shapes stable. Both comparison modes include these
        # same transfers and zero fill; never replace tensors bound to the app.
        try:
            with self.device_context():
                self.query.copy_(query)
                self.output.zero_()
        except BaseException:
            self.close()  # prepare must drain its own partially submitted work.
            raise
        return self.launcher

    def validate_current_attention(self):
        with self.device_context():
            _, expected = self.state["gqa_ref"]()  # Existing app reference, not new attention math.
            expected = expected.reshape(self.output.shape).float()
            actual = self.output.float()
            error = float((actual - expected).abs().mean().item())
            scale = float(expected.abs().mean().item())
            normalized = error / max(scale, 1e-12)
        if not math.isfinite(normalized) or normalized > self.mean_error_limit:
            raise AssertionError(f"original VDCores attention error {normalized} exceeds {self.mean_error_limit}")
        self.reference_errors.append(normalized)
        return normalized

    def read_output(self, launcher):
        if launcher is not self.launcher or self._pending is None or self._closed:
            raise RuntimeError("unexpected or stale attention completion")
        with self.device_context():
            if self.check_attention:
                self._pending["attention_normalized_mean_error"] = self.validate_current_attention()
            # This synchronous readback occurs only after Launcher completion.
            # It is included in application timing and is NOT coherent zero-copy.
            host = self.output.detach().float().cpu().clone()
        if not self.torch.isfinite(host).all():
            raise AssertionError("attention produced nonfinite output")
        self.records.append(self._pending)
        self._pending = None
        return host

    def control(self, attention, previous, *, device):
        if device != "cpu" or attention.device.type != "cpu":
            raise ValueError("CPU control cannot consume a GPU output before readback")
        rms = float(attention.double().square().mean().sqrt().item())
        values = attention.reshape(-1).tolist()
        # Independent scalar reduction for audit. This instrumentation remains
        # inside both measured paths; this is not an optimized-controller claim.
        self.records[-1]["reference_rms"] = math.sqrt(math.fsum(x * x for x in values) / len(values))
        action = min(1., max(-1., .8 * float(previous[0]) + .2 * math.tanh(64 * rms)))
        return self.torch.tensor([action, rms], dtype=self.torch.float64)

    def close(self):
        if not self._closed:
            try:
                with self.device_context():
                    self.launcher.synchronize()
                    if self.query.device.type == "cuda":
                        self.torch.cuda.current_stream(self.query.device).synchronize()
            finally:
                self._closed = True
                self._pending = None


class FeedbackLauncherBackend:
    """Matched real-Launcher blocking and asynchronous completion transports."""
    kind = "vdcores"

    def __init__(self, binding, *, blocking=False):
        self.binding, self.blocking = binding, blocking
        self.inner = VDCoresTaskBackend(binding.prepare, binding.read_output)
        self.identity = "original_vdcores_" + ("blocking_launcher" if blocking else "async_stream_completion")

    def available(self):
        return self.inner.available()

    def submit(self, task, arguments):
        with self.binding.device_context():
            if not self.blocking:
                return self.inner.submit(task, arguments)
            if not self.available():
                raise RuntimeError("VDCores launcher already in flight")
            launcher = self.binding.prepare(task, arguments)
            self.inner.active = launcher
            started = time.perf_counter_ns()
            launcher.launch()  # Original blocking API, same workload/buffers.
            value = self.binding.read_output(launcher)
            self.inner.active = None
            timing = {"started_ns": started, "finished_ns": time.perf_counter_ns()}
        class Future:
            used = False
            def done(self):
                return True
            def result(self):
                if self.used:
                    raise RuntimeError("result already released")
                self.used = True
                return value, timing
        return Future()

    def close(self):
        try:
            with self.binding.device_context():
                self.inner.close()
        finally:
            self.binding.close()


def verify_host_feedback(result, binding, *, frames):
    if len(result["frames"]) != frames or len(binding.records) != frames:
        raise AssertionError("missing feedback frame or attention publication")
    previous = 0.
    previous_end = 0
    tasks = {(t["frame"], t["task"]): t for t in result["tasks"]}
    if len(tasks) != frames * 3:
        raise AssertionError("missing or duplicate task trace")
    for frame, row in enumerate(sorted(result["frames"], key=lambda r: r["frame"])):
        record = binding.records[frame]
        if row["frame"] != frame or row["lane"] != 0 or record["frame"] != frame:
            raise AssertionError("unexpected frame identity")
        expected_query = _query_from_control(binding.base_query, frame, previous)
        if record["query_sha256"] != _query_hash(expected_query):
            raise AssertionError("query did not receive the previous controller output")
        rms = record["reference_rms"]
        expected = min(1., max(-1., .8 * previous + .2 * math.tanh(64 * rms)))
        actual = row["output"].tolist()
        if not all(math.isfinite(x) for x in actual) or not math.isclose(actual[0], expected, abs_tol=1e-12, rel_tol=1e-12) or not math.isclose(actual[1], rms, abs_tol=1e-12, rel_tol=1e-12):
            raise AssertionError("controller output disagrees with independent scalar feedback check")
        prep, attn, ctrl = [tasks[frame, name] for name in ("preprocess", "attention", "control")]
        for task in (prep, attn, ctrl):
            if not (task["ready_ns"] <= task["submitted_ns"] <= task["started_ns"]
                    <= task["finished_ns"] <= task["completed_ns"]):
                raise AssertionError("task timestamp order violated")
        if not (previous_end <= row["admitted_ns"] <= prep["submitted_ns"] <= prep["completed_ns"]
                <= attn["submitted_ns"] <= attn["completed_ns"] <= ctrl["submitted_ns"]
                <= ctrl["completed_ns"] <= row["end_ns"]):
            raise AssertionError("feedback/dependency timestamp order violated")
        previous, previous_end = expected, row["end_ns"]
    return {"passed": True, "checked_frames": frames,
            "scope": "scalar RMS, controller recurrence, query feedback, buffer publication, and task order; attention checked separately"}


def run_feedback(binding, *, frames, blocking=False, workers=2, poll_us=50, timeout_s=60):
    backend = FeedbackLauncherBackend(binding, blocking=blocking)
    try:
        result = execute_graph(binding.graph(), lambda lane, frame, previous: {"frame": frame, "previous": previous},
                               frames=frames, lanes=1, workers=workers, placement="gpu", gpu_backend=backend,
                               initial=binding.torch.zeros(2, dtype=binding.torch.float64),
                               poll_us=poll_us, timeout_s=timeout_s)
    finally:
        backend.close()  # Also covers argument validation before executor startup.
    result["host_correctness"] = verify_host_feedback(result, binding, frames=frames)
    result["attention_records"] = binding.records
    result["attention_reference_errors"] = binding.reference_errors
    return result
