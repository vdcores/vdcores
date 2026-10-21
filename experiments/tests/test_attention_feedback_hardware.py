"""Explicit opt-in only; ordinary CPU CI must never launch the hardware path."""
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments" / "python"))


@pytest.mark.skipif(os.environ.get("VDCORES_RUN_HARDWARE_TESTS") != "1",
                    reason="set VDCORES_RUN_HARDWARE_TESTS=1 only on a prepared Hopper GPU host")
def test_actual_split_attention_feedback_on_prepared_hopper():
    from dae_experiments.vdcores_readiness import assess, probe_local
    from dae_experiments.attention_feedback import SplitAttentionFeedback, load_split_attention_state, run_feedback
    report = assess(probe_local())
    assert report["stream_feedback_eligible"], report["gpu_vm_blockers"]
    state, _ = load_split_attention_state(ROOT)
    base = state["matQ"].detach().cpu().clone()
    for blocking in (True, False):
        binding = SplitAttentionFeedback(state, base_query=base, check_attention=True)
        result = run_feedback(binding, frames=3, blocking=blocking)
        assert result["host_correctness"]["passed"]
        assert len(binding.reference_errors) == 3
