"""CPU numerical doubles test host contracts, NOT original GPU kernel execution."""
from pathlib import Path
import math
import sys

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments" / "python"))
from dae_experiments.attention_feedback import FeedbackLauncherBackend, SplitAttentionFeedback, run_feedback, verify_host_feedback


@pytest.fixture(autouse=True)
def cpu_thread_budget():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def fake_state(*, corrupt=False, launch_failure=False):
    """Small CPU GQA schema matching the app's tensors and Launcher interface."""
    q = torch.tensor([[.1, .2, -.3, .4, .2, -.1, .3, .1]], dtype=torch.bfloat16)
    k = torch.arange(24, dtype=torch.float32).reshape(1, 6, 1, 4).div(25).to(torch.bfloat16)
    v = k.flip(1).contiguous()
    out = torch.zeros(1, 1, 2, 4, dtype=torch.bfloat16)
    calls = []
    def reference():
        queries = q.view(1, 1, 2, 4).float()
        keys = k.permute(0, 2, 1, 3).float()
        values = v.permute(0, 2, 1, 3).float()
        scores = queries @ keys.transpose(-1, -2) / math.sqrt(4)
        return scores, (scores.softmax(-1) @ values).to(torch.bfloat16)
    class Stream:
        ready = False
        def query(self):
            return self.ready
    class FakeLauncher:
        def __init__(self):
            self.stream = Stream()
        def launch_async(self):
            calls.append("launch_async")
            if launch_failure:
                raise RuntimeError("injected original-launch failure")
            out.copy_(reference()[1])
            if corrupt:
                out.fill_(100)
            self.stream.ready = True
            return self.stream
        def launch(self):
            calls.append("launch")
            if launch_failure:
                raise RuntimeError("injected original-launch failure")
            out.copy_(reference()[1])
            if corrupt:
                out.fill_(100)
        def synchronize(self):
            calls.append("synchronize")
    return {"dae": FakeLauncher(), "matQ": q, "matO_attn_view": out,
            "gqa_ref": reference, "calls": calls}


@pytest.mark.parametrize("blocking", [False, True])
def test_cpu_double_wires_repeated_original_launcher_feedback(blocking):
    state = fake_state()
    qptr, optr = state["matQ"].data_ptr(), state["matO_attn_view"].data_ptr()
    binding = SplitAttentionFeedback(state, check_attention=True)
    result = run_feedback(binding, frames=20, blocking=blocking)
    assert result["host_correctness"]["passed"]
    assert len(result["attention_reference_errors"]) == 20
    assert max(result["attention_reference_errors"]) == 0
    assert len({r["query_sha256"] for r in binding.records}) > 1
    assert state["matQ"].data_ptr() == qptr and state["matO_attn_view"].data_ptr() == optr
    assert state["calls"].count("launch" if blocking else "launch_async") == 20
    assert not state["calls"].count("launch_async" if blocking else "launch")
    rows = sorted(result["frames"], key=lambda r: r["frame"])
    assert rows[0]["output"][0] != rows[-1]["output"][0]


def test_modes_use_identical_queries_and_outputs():
    results = []
    for blocking in (True, False):
        state = fake_state()
        binding = SplitAttentionFeedback(state, check_attention=True)
        results.append(run_feedback(binding, frames=10, blocking=blocking))
    assert [r["query_sha256"] for r in results[0]["attention_records"]] == [r["query_sha256"] for r in results[1]["attention_records"]]
    assert torch.equal(torch.stack([r["output"] for r in results[0]["frames"]]),
                       torch.stack([r["output"] for r in results[1]["frames"]]))


def test_output_publication_owns_a_copy():
    state = fake_state()
    binding = SplitAttentionFeedback(state)
    graph = binding.graph()
    query = binding.preprocess(0, torch.zeros(2), device="cpu")
    backend = FeedbackLauncherBackend(binding)
    future = backend.submit(graph.tasks["attention"], (query,))
    host, _ = future.result()
    original = host.clone()
    state["matO_attn_view"].fill_(123)
    assert torch.equal(host, original)
    backend.close()


@pytest.mark.parametrize("blocking", [False, True])
def test_failed_launch_drains_and_closes_binding(blocking):
    state = fake_state(launch_failure=True)
    binding = SplitAttentionFeedback(state)
    with pytest.raises(RuntimeError, match="injected"):
        run_feedback(binding, frames=2, blocking=blocking)
    assert binding._closed
    assert "synchronize" in state["calls"]


def test_bad_attention_is_not_published_as_success():
    binding = SplitAttentionFeedback(fake_state(corrupt=True), check_attention=True)
    with pytest.raises(AssertionError, match="attention error"):
        run_feedback(binding, frames=1)
    assert binding._closed


def test_feedback_audit_rejects_corrupted_controller_output():
    binding = SplitAttentionFeedback(fake_state())
    result = run_feedback(binding, frames=2)
    result["frames"][1]["output"][0] += 1
    with pytest.raises(AssertionError, match="controller"):
        verify_host_feedback(result, binding, frames=2)


def test_query_shape_and_relaunch_ownership_guards():
    binding = SplitAttentionFeedback(fake_state())
    task = binding.graph().tasks["attention"]
    with pytest.raises(ValueError, match="matching"):
        binding.prepare(task, (torch.zeros(1),))
    q = binding.preprocess(0, torch.zeros(2), device="cpu")
    binding.prepare(task, (q,))
    with pytest.raises(RuntimeError, match="outstanding"):
        binding.prepare(task, (q,))
    binding.close()
    with pytest.raises(RuntimeError, match="closed"):
        binding.prepare(task, (q,))


def test_binding_never_supplies_a_torch_gpu_fallback():
    binding = SplitAttentionFeedback(fake_state())
    with pytest.raises(RuntimeError, match="never Torch fallback"):
        binding.graph().tasks["attention"].function()


def test_cpu_feedback_changes_the_next_query():
    binding = SplitAttentionFeedback(fake_state())
    a = binding.preprocess(1, torch.tensor([0., 0.]), device="cpu")
    b = binding.preprocess(1, torch.tensor([.5, 0.]), device="cpu")
    assert not torch.equal(a, b)


def test_trials_restore_same_original_base_query():
    state = fake_state()
    base = state["matQ"].clone()
    first = run_feedback(SplitAttentionFeedback(state, base_query=base), frames=5)
    second = run_feedback(SplitAttentionFeedback(state, base_query=base), frames=5, blocking=True)
    assert [r["query_sha256"] for r in first["attention_records"]] == [r["query_sha256"] for r in second["attention_records"]]


def test_per_trial_attention_check_can_run_after_timing_and_close():
    binding = SplitAttentionFeedback(fake_state())
    result = run_feedback(binding, frames=2)
    assert not result["attention_reference_errors"]
    assert binding.validate_current_attention() == 0
    assert len(result["attention_reference_errors"]) == 1


def test_invalid_executor_arguments_still_close_binding():
    binding = SplitAttentionFeedback(fake_state())
    with pytest.raises(ValueError, match="positive"):
        run_feedback(binding, frames=0)
    assert binding._closed


def test_loading_failure_restores_process_arguments_and_import_paths(monkeypatch):
    from contextlib import nullcontext
    import dae_experiments.attention_feedback as module
    original_argv, original_path = sys.argv[:], sys.path[:]
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    def fail(*args, **kwargs):
        assert sys.argv[0].endswith("attention_split_kv.py")
        raise RuntimeError("injected workload import failure")
    monkeypatch.setattr(module.runpy, "run_path", fail)
    with pytest.raises(RuntimeError, match="import failure"):
        module.load_split_attention_state(Path("/unused-test-root"))
    assert sys.argv == original_argv and sys.path == original_path


def test_measurement_summary_excludes_warmup_frames():
    from dae_experiments.vdcores_feedback_experiment import measure_frames
    result = {"frames": [{"frame": 0, "admitted_ns": 0, "end_ns": 9999},
                          {"frame": 1, "admitted_ns": 10000, "end_ns": 10010},
                          {"frame": 2, "admitted_ns": 10010, "end_ns": 10030}]}
    metrics = measure_frames(result, 1)
    assert metrics["latency"]["count"] == 2
    assert metrics["latency"]["max_ns"] == 20
    with pytest.raises(ValueError, match="no measured"):
        measure_frames(result, 3)
