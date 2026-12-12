"""Check the common tile placer on a non-attention SSA graph and optional H100 replays."""

import argparse
import copy
from pathlib import Path
import tempfile

import torch

from inst_bench import instrument, trace_summaries
from inst_compiler import compile_program
from inst_composition import domain, place, proposals, sample
from inst_donors import lower
from inst_evolve import observation, propose, save
from inst_ir import value
from inst_runtime import CompiledProgram
from inst_tune import profile
from profile_plan import build_tracer, check


def graph():
    # A partial final vector tile, with several full turns of each ring.
    n = 2**18 + 8
    return dict(version=1, context=1, batch=1, model={},
                values={k: value([1, n], role="input" if k in "xz" else "temp") for k in "xzabc"},
                instructions=[dict(op="silu", inputs=["x"], outputs=["a"]),
                              dict(op="mul", inputs=["x", "z"], outputs=["b"]),
                              dict(op="residual_add", inputs=["a", "b"], outputs=["c"])],
                outputs={"result": "c"})


def compile_case(ir, schedule):
    return compile_program(ir, strategy="cuda", profiles=[], schedule_profile=profile(ir, schedule, 90))


def compiler_checks(ir, plan):
    m, = plan["macros"]
    site = m["tile_site"]
    loop = site["loop"]
    facts = dict(key=site["key"], role=m["kind"], loop=loop, current=None)
    metric = dict(tiles_per_cta=7, wait_cycles=20, loop_cycles=100)

    def choices(**change):
        return list(proposals(dict(tile_loops=[dict(facts, profile=dict(metric, **change))])))

    assert not choices(wait_cycles=1) and not choices(tiles_per_cta=1)
    family, = choices()
    widths = set()
    for patch in family["variants"].values():
        out = compile_case(ir, patch)
        group, = out["macros"]
        placement = group["tile_loops"][0]["plan"]
        workers = placement["choice"]["producer_warps"]
        widths.add(workers)
        assert placement["threads"] == (1 + workers)*32
        assert all(e["distance"] == placement["choice"]["slots"] for e in placement["reuse"])
        assert all(e["producer"] == placement["last_read"] for e in placement["reuse"])
        code = lower.emit(group, {}, 1, 1)
        assert ("port.consume" in code) == bool(workers)
        assert ("port.release" in code) == bool(workers)
    assert widths == {0, 1, 2}
    # Bigger operands can be striped over more warps than the number of reads.
    large = copy.deepcopy(loop)
    large.update(slot_bytes=8192, widths=[1, 2, 4], shared_limit=227*1024)
    for v in large["values"].values():
        if v["space"] == "shared":
            v["bytes"] = 4096
    site = dict(facts, loop=large, profile=dict(metric, tiles_per_cta=40), cuts=["local","publish"],
                issues=["early","late"], current=dict(slots=2, producer_warps=1, copy="async"))
    options = list(domain(site))
    assert max(c["slots"] for c in options) == 28
    assert max(c["slots"] for c in options if c["barrier"] == "named") == 7
    assert max(c["producer_warps"] for c in options) == 16
    assert max(c["slots"] for c in options if c["barrier"] == "cta") == 9
    selected = list(sample(site, 24))
    assert selected == list(sample(site, 24)) and selected != list(sample(site, 24, seed=2))
    assert {c["compute_warps"] for c in selected} == {1, 2, 4}
    assert {c["barrier"] for c in selected} == {"cta", "named", "mbarrier"}
    assert {(c["cut"], c["issue"]) for c in selected} >= {("local","late"), ("publish","early"), ("publish","late")}
    matched = list(sample(dict(site, pair_cuts=True), 13))
    assert len(matched) == 13
    assert all(c["issue"] == "early" for c in matched)
    for c in matched:
        if c["cut"] == "local":
            assert dict(c, cut="publish") in matched
    for choice in selected:
        layout = place(large, choice)
        assert layout["shared_bytes"] <= large["shared_limit"]
        assert len({w for i in layout["moves"] for w in layout["insts"][i]["warps"]}) == (
            choice["producer_warps"] or choice["compute_warps"])
    choice = dict(producer_warps=1, slots=2, copy="bulk")
    wide = place(dict(loop, compute_warps=4), choice)
    assert all(i["warps"] == list(range(4)) for i in wide["insts"] if i.get("effect") != "copy")
    for case in ("mutable", "reverse", "backward", "grid", "collective", "shared", "warps"):
        bad = copy.deepcopy(loop)
        if case == "mutable":
            bad["values"]["$input.0"]["immutable"] = False
        elif case == "reverse":
            bad["dependencies"] = [dict(producer=1, consumer=2, kind="execute_after", mapping="same_tile")]
        elif case == "backward":
            bad["dependencies"] = [dict(producer=3, consumer=1, kind="execute_after", mapping="same_tile")]
        elif case == "grid":
            bad["dependencies"] = [dict(producer=1, consumer=3, kind="execute_after")]
        elif case == "collective":
            bad["instructions"][-1]["collective"] = 4
        elif case == "shared":
            bad["shared_limit"] = 2048
        else:
            bad["compute_warps"] = 32
        try:
            place(bad, choice)
        except ValueError:
            continue
        raise AssertionError(case)
    print("Placement, resource, collective and ordering checks passed", flush=True)


@torch.inference_mode()
def gpu_checks(ir, plan):
    torch.manual_seed(17041)
    inputs = {k: torch.randn(ir["values"][k]["shape"], device="cuda", dtype=torch.bfloat16) for k in "xz"}
    baseline = CompiledProgram(plan, inputs)
    tracer = build_tracer()
    check(tracer, tracer.attach())
    instrument(baseline, tracer)
    baseline.capture()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"pointwise.tsv"
        _, trace = trace_summaries(baseline, tracer, path)
        observed = observation(dict(timeline=trace, macro_count=1, instruction_count=3,
                                    plan_sha256=baseline.plan_sha), plan, path.read_text())
    schedules, trials = propose([], observed, {}, [], 5)
    assert len(trials) == 5
    for name in trials:
        runner = CompiledProgram(compile_case(ir, schedules[name]), inputs)
        runner.capture()
        for _ in range(8):
            runner.graph.replay()
            torch.testing.assert_close(runner.outputs, baseline.outputs, atol=0, rtol=0)
        print(name, "exact", flush=True)
    return dict(observed=observed, trials=trials, exact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=Path, help="Also check GPU results and save observation and trials")
    args = parser.parse_args()
    ir = graph()
    plan = compile_case(ir, {})
    compiler_checks(ir, plan)
    if args.gpu:
        save(args.gpu, gpu_checks(ir, plan))
