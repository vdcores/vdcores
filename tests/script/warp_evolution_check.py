"""CPU regression checks for dataflow partitioning and paired schedule selection."""

import json
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

WF = Path(__file__).resolve().parents[2] / "experiments/warp_factory"
sys.path.insert(0, str(WF))

from inst_bench import round_norm_like_hf
from inst_compiler import compile_program
from inst_evolve import evaluate, observation, propose, run_stage
from inst_ir import llama_program
from inst_partition_check import scattered_order, transform
from inst_tune import profile


def check_selection():
    plan = {
        "macros": [
            {"id": 0, "kind": "norm", "attrs": {}},
            {
                "id": 1,
                "kind": "dense",
                "attrs": {"role": "qkv", "rows": 3072, "cols": 2048},
            },
        ],
        "program_sha256": "ssa",
    }
    report = dict(
        macro_count=2,
        instruction_count=23,
        plan_sha256="plan",
        timeline=dict(
            busy_us=12,
            span_us=12,
            idle_us=0,
            concurrent_kernel_us=4,
            pdl_edges=[dict(source=0, target=1, overlap_us=4)],
        ),
    )
    trace = "0\t8000\t0\t0\t0\t0/norm\t0\n4000\t12000\t0\t0\t0\t1/dense/qkv\t0"
    observed = observation(report, plan, trace)
    assert observed["attributed_us"] == {"norm": 6, "dense/qkv": 6}
    assert observed["exclusive_us"] == {"norm": 4, "dense/qkv": 4}
    catalog = json.loads((WF / "inst-approaches.json").read_text())
    proposals, trials = propose(catalog, observed, {}, [], 3)
    assert len(trials) == 3 and "incumbent" in proposals
    again, _ = propose(catalog, observed, {}, [{"trials": trials}], 3)
    assert not any(
        a == b for a in list(proposals.values())[1:] for b in list(again.values())[1:]
    )
    case = dict(
        passed=True,
        samples_ms=[1] * 7,
        median_ms=1,
        graph_edges={"pdl": 1},
        plan_sha256="p",
        execution_sha256="a",
        macros=2,
    )
    cases = dict(
        incumbent=case,
        same=case,
        wrong=dict(passed=False),
        faster=dict(case, execution_sha256="b", samples_ms=[0.98] * 7, median_ms=0.98),
    )
    scores = evaluate(dict(cases=cases, order_seed=12), 1)
    assert [key for key, score in scores.items() if score["qualified"]] == ["faster"]


def check_failed_reference():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        script = folder / "failed_reference.py"
        script.write_text(
            "from pathlib import Path\nimport sys\n"
            "Path(sys.argv[-1]).write_text('[{\"passed\": false}]')\nraise SystemExit(1)\n"
        )
        receipt = folder / "observe.json"
        assert run_stage(script, [], receipt, accept_failed_reference=True) == [
            {"passed": False}
        ]
        script.unlink()
        assert run_stage(script, [], receipt, accept_failed_reference=True) == [
            {"passed": False}
        ]


def check_fusion():
    cfg = dict(
        hidden_size=2048,
        intermediate_size=8192,
        num_hidden_layers=2,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=64,
        vocab_size=128256,
        rms_norm_eps=1e-5,
    )
    ir = llama_program(cfg, 1, 256)
    schedule = {
        "fuse_norm": {"*": {"ranks": 1, "credit_us": 12, "reduction": "each_warp"}}
    }

    def compile(prog):
        return compile_program(
            prog, sm=90, schedule_profile=profile(prog, schedule, 90)
        )

    def regions(plan, order):
        return {
            tuple(sorted(order[i] for i in d["instructions"]))
            for d in plan["decisions"]
            if "/norm-ranks" in d["choice"]
        }

    order = scattered_order(ir)
    plan = compile(ir)
    base = regions(plan, list(range(len(order))))
    assert base and base == regions(compile(transform(ir, order)), order)
    assert any(
        t["transport"] == "cta_shared_barrier" and t["mapping"] == "gather"
        for t in plan["transfers"]
    )
    checked = deepcopy(plan)
    round_norm_like_hf(checked)
    inline = [m for m in checked["macros"] if m["attrs"].get("norm_ranks")]
    assert inline and all(m["attrs"]["norm_round"] for m in inline)
    # Exposing a normalized row prevents the compiler from eliding its publication.
    external = deepcopy(ir)
    for op in external["instructions"]:
        if op["op"] == "norm_apply":
            output = op["outputs"][0]
            external["outputs"][output] = output
    assert not regions(compile(external), list(range(len(order))))


if __name__ == "__main__":
    check_selection()
    check_failed_reference()
    check_fusion()
