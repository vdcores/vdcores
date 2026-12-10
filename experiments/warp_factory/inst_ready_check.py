"""Exercise device-published work on changing, poisoned inputs and audit tile timestamps."""

import argparse
import json
from math import ceil
from pathlib import Path

import torch

from inst_compiler import compile_program
from inst_feedback import signature
from inst_graph import Graph
from inst_ir import llama_program
from inst_partition_check import edge, lane_program
from inst_runtime import CompiledProgram


def attention_program(batch, context):
    cfg = dict(
        hidden_size=2048,
        intermediate_size=8192,
        num_hidden_layers=1,
        num_attention_heads=32,
        num_key_value_heads=8,
        vocab_size=128256,
        rms_norm_eps=1e-5,
    )
    ir = llama_program(cfg, batch, context)
    start = next(i for i, inst in enumerate(ir["instructions"]) if inst["op"] == "rope_q")
    graph = Graph(ir)
    ids = range(start, start + 7)
    args, outputs = graph.boundary(ids)
    insts = [graph.ops[i] for i in ids]
    names = set(n for inst in insts for n in inst["inputs"] + inst["outputs"])
    ir.update(
        instructions=insts,
        values={n: ir["values"][n] for n in names},
        outputs={n: n for n in outputs},
    )
    for n in args:
        if ir["values"][n]["role"] == "temp":
            ir["values"][n]["role"] = "input"
    return ir


def trace_check(m, trace, batch, model, context):
    a, count = m["attrs"], len(m["stages"])
    if m["stages"][0]["kind"] == "pointwise":
        stride = ceil(batch * a["width"] / 1024)
        extents = [stride] * count
        deps = [
            (v * stride + t, [u * stride + t])
            for link in m["connections"]
            for u, v in [(link["source"], link["destination"])]
            for t in range(stride)
        ]
    else:
        groups = batch * model["heads"] // a["y"]
        chunks = ceil(context / (a["z"] * a["t"]))
        stride = groups * chunks
        extents = [stride] * (count - 1) + [groups]
        previous = (count - 2) * stride
        deps = [
            ((count - 1) * stride + g, [previous + g * chunks + i for i in range(chunks)])
            for g in range(groups)
        ]
        if count == 3:
            deps.extend((stride + t, [t]) for t in range(stride))
    rows = trace.cpu().tolist()
    active = [s * stride + t for s, n in enumerate(extents) for t in range(n)]
    assert all(0 < rows[j][0] <= rows[j][1] for j in active)
    last_end = [max(rows[s * stride + t][1] for t in range(n)) for s, n in enumerate(extents)]
    early, overlap, remote = set(), set(), set()
    for consumer, producers in deps:
        latest = max(producers, key=lambda j: rows[j][1])
        assert rows[latest][1] <= rows[consumer][0], (latest, consumer)
        if rows[consumer][0] < last_end[latest // stride]:
            early.add(consumer)
            stage = latest // stride
            start, end, sm = rows[consumer]
            if any(
                sm != other_sm and other_start < end and start < other_end
                for other_start, other_end, other_sm in rows[
                    stage * stride : stage * stride + extents[stage]
                ]
            ):
                overlap.add(consumer)
        if rows[consumer][2] != rows[latest][2]:
            remote.add(consumer)
    return dict(
        jobs=len(active),
        consumers=len({j for j, _ in deps}),
        early=len(early),
        concurrent_on_other_sm=len(overlap),
        cross_sm=len(remote),
        active_sms=len({rows[j][2] for j in active}),
    )


def runner(ir, policy, bindings):
    profile = dict(workloads=[dict(sm=90, signature=signature(ir), schedule=policy)])
    plan = compile_program(ir, schedule_profile=profile, allow_pdl=False)
    result = CompiledProgram(plan, bindings)
    result.capture()
    return result


@torch.inference_mode()
def compare(ir, schedule, offline, replays):
    bindings = {
        n: torch.randn(v["shape"], device="cuda", dtype=torch.bfloat16)
        for n, v in ir["values"].items()
        if v["role"] in ("input", "cache", "weight")
    }
    golden = runner(ir, offline, bindings)
    clone = {n: t.clone() for n, t in bindings.items()}
    queued = runner(ir, schedule, clone)
    assert len(queued.macros) == 1 and queued.macros[0]["kind"] == "ready_group"
    m = queued.macros[0]
    trace = queued.libraries["ready"].traces[m["id"]]
    records = []
    for i in range(replays):
        for n, t in bindings.items():
            t.normal_()
            if ir["values"][n]["role"] == "cache":
                t[:, :, -1].fill_(float("nan"))
            clone[n].copy_(t)
        for run in (golden, queued):
            for key, t in run.outputs.items():
                if "alias_of" not in ir["values"][ir["outputs"][key]]:
                    t.fill_(float("nan"))
        trace.zero_()
        golden.run()
        queued.run()
        for name, out in queued.outputs.items():
            assert torch.equal(out, golden.outputs[name]), (name, i)
        records.append(trace_check(m, trace, ir["batch"], ir["model"], ir["context"]))
    return dict(
        stages=[s["kind"] for s in m["stages"]],
        connections=m["connections"],
        records=records,
        bit_exact=True,
        plan_sha256=queued.plan_sha,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--replays", type=int, default=24)
    args = ap.parse_args()
    if args.replays < 1:
        ap.error("Require at least one checked replay")
    torch.manual_seed(751033)
    report = {}
    ir = lane_program(3, 65544, [edge(1, 2, "execute_after", "same_tile")])
    for group in (1, 2):
        for workers in (1, 32):
            rule = dict(workers=workers, banks=4, ops_per_stage=group, cost_us=0.01, trace=True)
            report[f"lane/{group}/{workers}"] = compare(ir, {"lane_queue": rule}, {}, args.replays)
    reversed_effect = lane_program(3, 65544, [edge(3, 1, "execute_after", "same_tile")])
    rule = dict(workers=16, banks=2, ops_per_stage=2, cost_us=0.01, trace=True)
    rule.update(home_bank="sm", producer_sm_residues=1)
    report["lane/reordered"] = compare(reversed_effect, {"lane_queue": rule}, {}, args.replays)
    ir = attention_program(2, 247)
    shared = {"attention": dict(x=16, y=2, z=8, t=4)}
    for cut, banks, workers in (("chunk", 1, 1), ("chunk", 4, 32), ("scores", 8, 32)):
        rule = dict(cut=cut, banks=banks, workers=workers, cost_us=0.01, trace=True)
        offline = shared | {"costs": {f"attention/fused/{cut}/t4/row": 0.01}}
        report[f"{cut}/{banks}/{workers}"] = compare(
            ir, shared | {"ready_queue": rule}, offline, args.replays
        )
    sm_rule = dict(
        cut="scores",
        banks=8,
        workers=32,
        home_bank="sm",
        producer_sm_residues=4,
        cost_us=0.01,
        trace=True,
    )
    report["scores/sm"] = compare(
        ir,
        shared | {"ready_queue": sm_rule},
        shared | {"costs": {"attention/fused/scores/t4/row": 0.01}},
        args.replays,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
