"""Check location-derived communication, bounded search and H100 replays."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from inst_compiler import compile_program
from inst_donors.fragments import vector_program
from inst_donors.lower import compile_many
from inst_donors.streams import contracts
from inst_evolve import save
from inst_fragments import Program, stages
from inst_joint import proposals, select
from inst_mapping import Instruction, compile_mapping
from inst_mapping_check import MIXED, SPLIT, compile_case, graph, rejects
from inst_resources import Variant, folded
from inst_runtime import CompiledProgram


def checks():
    ir = graph()
    schedule = compile_program(ir, strategy="joint")["schedule"]
    for i, op in enumerate(ir["instructions"]):
        op.update(source=f"random/{i}", kernel=i, role="ignored", warp=22)
    assert compile_program(ir, strategy="joint")["schedule"] == schedule
    rejects(lambda: compile_program(ir, strategy="joint", sm=80))
    edge = [Instruction((), 4), Instruction((0,), 4)]
    order = [edge[0], Instruction((), 4, after=(0,))]
    for warps, ranks, fabric, expected in [
        ([0, 0], [0, 0], "cluster", ["register", "order"]),
        ([0, 1], [0, 0], "cluster", ["shared", "cta"]),
        ([0, 0], [0, 1], "cluster", ["dsm", "cluster"]),
        ([1, 0], [1, 0], "grid", ["global", "grid"]),
    ]:
        d = dict(groups=[list(enumerate(warps))], ctas=ranks, fabrics=[fabric], links=[])
        for g, mode in zip([edge, order], expected, strict=True):
            layout = compile_mapping(g, d)
            assert layout["edges"][0]["transport"] == mode
            assert layout["stride"] == (128 if mode == "global" else 0)
    rejects(lambda: compile_mapping(edge, dict(d, ctas=[0, 2])))
    rejects(lambda: compile_mapping(edge, dict(d, fabrics=["other"])))
    nodes = [Instruction((), 4)] * 17
    rejects(
        lambda: compile_mapping(
            nodes, dict(groups=[list(enumerate([0] * 17))], ctas=list(range(17)), links=[])
        )
    )
    for link in ("pdl", "cuda"):
        d = dict(groups=[[[0, 0]], [[1, 0]]], links=[link])
        for g in [edge, order]:
            assert compile_mapping(g, d)["edges"][0]["transport"] == link
    op = Variant((), "v", (("fp32", 4),), 8, 12)
    state = dict(history=[], candidates={})
    pair = [op, replace(op, inputs=("v",))]
    choices, _ = proposals(edge, pair, [1, 1], state, 1, 8)
    assert len(choices) == 1
    assert next(iter(choices.values()))["schedule"]["groups"] == [[[0, 0], [1, 0]]]
    rejects(lambda: proposals(edge, pair, [1, 2], state, 1, 2))
    rejects(lambda: proposals(edge, [op, replace(pair[1], inputs=("other",))], [1, 1], state, 1, 2))
    # Linear graphs have just one useful placement regardless of the budget.
    chain = [Instruction((j - 1,) if j else (), 4) for j in range(1678)]
    linear, _ = proposals(chain, [op] + [pair[1]] * 1677, [32] * len(chain), state, 1, 6)
    assert len(linear) == 1 and not max(next(iter(linear.values()))["schedule"]["ctas"])
    # Different rank-local slots reuse the same offset. One publication
    # barrier can serve the two opposing reads.
    exchange = [edge[0], edge[0], edge[1], Instruction((1,), 4)]
    assignment = dict(groups=[[[i, 0] for i in range(4)]], ctas=[0, 1, 1, 0], links=[])
    layout = compile_mapping(exchange, assignment)["macros"][0]
    assert layout["shared_bytes"] == 128 and layout["remote_sync"] == [2]
    # A measured, high-stack loss suppresses the same footprint on restart.
    bad = dict(schedule=assignment, origin="a", rank=1, compiled=[dict(stack=2048)])
    good = dict(schedule=dict(assignment, ctas=[0] * 4), origin="b", rank=4)
    trial = dict(new=["bad"], measurements={1: dict(median_ms=dict(incumbent=1, bad=1.2))})
    pool = dict(slow=bad, other=good)
    accepted, _ = select(pool, dict(history=[trial], candidates=dict(bad=bad)), 2, 10)
    assert list(accepted) == ["other"]
    fan = [Instruction((), 4)] * 8 + [Instruction(tuple(range(8)), 4)]
    costs = [op] * 8 + [replace(op, inputs=("v",) * 8)]
    for epoch in range(4):
        args = (fan, costs, [1] * len(fan), state, epoch, 5)
        new, restart = proposals(*args)
        assert proposals(*args) == (new, restart)
        assert restart == bool(epoch)
        assert len(new) == 5 and not set(new) & state["candidates"].keys()
        state["candidates"].update(new)
        state["history"].append(
            dict(
                new=list(new), measurements={1: dict(median_ms=dict(incumbent=1, **dict.fromkeys(new, 1.03)))}
            )
        )
    assert any(max(v["schedule"]["ctas"]) for v in state["candidates"].values())
    print("Location, edge, locality, restart and trial-budget checks passed", flush=True)


def run(program, schedule, ports):
    assert len(ports) == len(program.ports)
    ms, size, plan = stages(program, schedule, list(range(len(ports))), "scratch")
    for i, m in enumerate(ms):
        m["id"] = i
    lib = compile_many(ms, {}, 1, 1)
    bindings = dict(enumerate(ports))
    bindings["scratch"] = torch.empty(size, device="cuda", dtype=torch.uint8)
    for m in ms:
        lib.run(m, bindings, torch.cuda.current_stream().cuda_stream)
    return plan


def scan(dim, x, z, t):
    cap = 4096
    splits = 16
    spec = dict(x=x, y=4, z=z, t=t, splits=splits, merge_warps=4)
    p = vector_program(cap, spec, dim)
    base = dict(groups=folded(p.graph, contracts(p), 1), execution=dict(slots=2, short=True), links=["pdl"])
    cut = len(base["groups"][0])
    # Move a live recurrence across a team, then publish the final value
    # from the other rank. Deliberately stress the slow path.
    lane = dict(
        groups=[[[i, i % 3] for i in range(cut)], base["groups"][1]],
        links=["pdl"],
        ctas=[i % 2 for i in range(cut)] + [0] * (len(p.graph) - cut),
        tiles=dict(lanes=True, parts=2),
    )
    schedules = [base, dict(lane, fabrics=["cluster", "cluster"]), dict(lane, fabrics=["grid", "cluster"])]
    if x == 8:
        a, b = lane["groups"]
        schedules.append(dict(lane, groups=[a[:-2], a[-2:], b], links=["cuda", "pdl"]))

    def rng(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    src = [rng(48, dim), rng(dim), rng(dim), rng(8, cap, dim), rng(8, cap, dim)]
    for pos in (0, z * t * 4 - 1, cap - 5):
        ref = None
        for d in schedules:
            k, v = [a.clone() for a in src[-2:]]
            o = torch.zeros((32, splits, dim), device="cuda")
            md = torch.zeros((32, splits, 2), device="cuda")
            md[..., 0].fill_(float("-inf"))
            result = rng(32, dim)
            run(
                p,
                d,
                [*src[:3], k, v, k, v, o, md, torch.tensor([pos], dtype=torch.int, device="cuda"), result],
            )
            actual = (k, v, o, md, result)
            if ref is not None:
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)
            else:
                ref = actual
    print(dim, x, "mixed-owner scans exact", flush=True)
    return dict(geometry=spec, dim=dim, exact=True, schedules=schedules)


@torch.inference_mode()
def gpu(path):
    torch.manual_seed(79)
    ir = graph()
    bindings = {k: torch.randn(ir["values"][k]["shape"], dtype=torch.bfloat16, device="cuda") for k in "xz"}
    old = CompiledProgram(compile_case(ir, {}), bindings)
    old.capture()
    schedules = [dict(MIXED, ctas=[0, 0, 1, 0, 1, 1], fabrics=[k]) for k in ("cluster", "grid")]
    schedules.append(
        dict(groups=SPLIT, ctas=[0, 1, 1, 1, 0, 0], links=["pdl"], fabrics=["cluster", "cluster"])
    )
    schedules.append(compile_program(ir, strategy="joint")["schedule"])
    for d in schedules:
        v = CompiledProgram(compile_program(ir, mapping=d), bindings)
        v.capture()
        for _ in range(5):
            bindings["x"].normal_()
            old.graph.replay()
            v.graph.replay()
            torch.testing.assert_close(v.outputs, old.outputs, rtol=0, atol=0)
    p = Program(["float*", "float*"], 2051)
    p.add("load", [], "float", 1, "RESULT.v[0]=p0[128*blockIdx.x+rank];", width=4)
    p.add("copy", [0], "float", 0, "p1[128*blockIdx.x+rank]=ARG0_.v[0];", width=4)
    x = torch.randn((p.blocks, 128), device="cuda")
    for fabric in ("grid", "cluster"):
        y = torch.empty_like(x)
        run(p, dict(groups=[[[0, 0], [1, 0]]], links=[], ctas=[0, 1], fabrics=[fabric]), [x, y])
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    # No data operand crosses this edge. The external store has to be
    # observable before the other CTA reads it, including the final wave.
    p = Program(["float*", "float*"], 8193)
    p.add("publish", [], "float", 0, "p0[blockIdx.x*32+lane]=float(blockIdx.x);")
    p.add("observe", [], "float", 0, "p1[blockIdx.x*32+lane]=p0[blockIdx.x*32+lane];", after=(0,))
    for fabric in ("grid", "cluster"):
        expected = (
            torch.arange(p.blocks, dtype=torch.float, device="cuda")[:, None].expand(-1, 32).contiguous()
        )
        tmp, y = torch.full_like(expected, -1), torch.empty_like(expected)
        run(p, dict(groups=[[[0, 0], [1, 0]]], links=[], ctas=[0, 1], fabrics=[fabric]), [tmp, y])
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
    print("Ragged teams, PDL and 128-thread collectives exact", flush=True)
    scans = [scan(*args) for args in [(64, 8, 4, 8), (64, 16, 8, 8), (128, 16, 2, 16)]]
    save(path, dict(scans=scans, graphs=schedules, exact=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=Path)
    args = parser.parse_args()
    checks()
    if args.gpu:
        gpu(args.gpu)
