"""Test data flow on CPU; these tests do not validate VDCores GPU execution."""
import math
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from dae_experiments.attention_feedback import run_feedback


def fake_state(corrupt=False):
    query = torch.tensor([[.001, -.002, .003, -.004]], dtype=torch.bfloat16)
    output = torch.zeros_like(query)
    queries = []

    class Launcher:
        def launch(self):
            queries.append(query.clone())
            output.copy_(query * 2 if not corrupt else query * 0 + 100)

    return {"dae": Launcher(), "matQ": query, "matO_attn_view": output,
            "gqa_ref": lambda: (None, query * 2), "queries": queries}


def test_cpu_uses_output_and_changes_next_query_without_replacing_buffers():
    state = fake_state()
    base = state["matQ"].clone()
    pointers = state["matQ"].data_ptr(), state["matO_attn_view"].data_ptr()
    rows = run_feedback(state, frames=4, check_attention=True)
    previous = 0.
    for frame, row in enumerate(rows):
        expected_query = (base.float() * (1 + .25 * previous) + .001 * (frame % 7)).to(base.dtype)
        assert torch.equal(state["queries"][frame], expected_query)
        rms = math.sqrt(sum(float(x) ** 2 for x in (expected_query * 2).flatten()) / base.numel())
        expected_control = .8 * previous + .2 * math.tanh(64 * rms)
        assert row["rms"] == pytest.approx(rms)
        assert row["control"] == pytest.approx(expected_control)
        previous = expected_control
    assert pointers == (state["matQ"].data_ptr(), state["matO_attn_view"].data_ptr())


def test_reference_detects_wrong_attention_output():
    with pytest.raises(AssertionError, match="attention error"):
        run_feedback(fake_state(corrupt=True), frames=1, check_attention=True)


def test_warmup_is_excluded_and_trials_can_reuse_the_same_starting_query():
    state = fake_state()
    base = state["matQ"].clone()
    first = run_feedback(state, frames=3, warmup=2, base_query=base)
    second = run_feedback(state, frames=3, warmup=2, base_query=base)
    assert [row["frame"] for row in first] == [2, 3, 4]
    assert [row["control"] for row in first] == [row["control"] for row in second]
