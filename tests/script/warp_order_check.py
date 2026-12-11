"""Check progress accounting, forward task IDs and legal whole-collective placement."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/warp_factory"))
from llama import inst_dense, inst_progress
from llama.inst_warp_order import WarpOrder
from inst_order_check import next_round


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Accepted invalid warp placement or dependency")


def check():
    assert inst_progress.progress([1, 1, 5, 2, 2]) == (11, 10, 9, 4, 2)
    rank = inst_progress.priority
    assert rank(2, 1, 3) < rank(4, 0, 999)  # Older task, shorter remaining delay.
    assert rank(2, 1, 18) < rank(3, 0, 3)   # Same task, longer remaining delay.
    ring = inst_dense.DenseSpec(256, 1024, 1, warps=2, depth=4, a_stages=2)
    seq = inst_dense.instruction_lists(ring)["dense"]
    assert inst_progress.task_offsets(seq) == {"producer": 0, "consumer": 1}
    broken = deepcopy(seq)
    next(i for i in broken if i["op"] == "packet.copy.async")["inputs"].remove("ready_channel")
    rejected(lambda: inst_progress.task_offsets(broken))
    for kwargs in (dict(a_stages=1), dict(a_prefill=1), dict(atom="wgmma_rs")):
        rejected(lambda: replace(ring, packet_order="progress", **kwargs))
    for groups, window in ((8, 2), (4, 4)):
        rejected(lambda: WarpOrder("issue", groups=groups, window=window).describe(32, 1))
    rejected(lambda: WarpOrder("issue", groups=4).describe(8, 4))
    assert WarpOrder("issue", groups=2).describe(8, 4)["collective_threads"] == 128
    schedules = {name: {"case": name} for name in (
        "incumbent", "selected", "progress", "producer-first", "consumer-first",
        "progress-hint", "progress-on-full", "full-then-issue")}
    counts = {"both": 0, "neither": 2, "full_only": 3, "consumers_only": 2}
    probe = dict(batch=1, context=256, sm=90, cases={"progress": dict(
        passed=True, schedule=schedules["progress"], packet_readiness=[counts])})
    first, _ = next_round(probe, schedules, 256)
    assert {"full-then-issue", "progress-on-full"} <= first.keys()
    counts["both"] = 5
    second, _ = next_round(probe, schedules, 256)
    assert {"producer-first", "consumer-first", "progress-hint"} <= second.keys()


if __name__ == "__main__":
    check()
