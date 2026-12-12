"""Check reduction coverage, then optionally test lowered programs against FP64."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch
from inst_donors.fragments import vector_program
from inst_donors.lower import compile_many
from inst_donors.streams import contracts
from inst_evolve import save
from inst_fragments import stages
from inst_length import compile_regions, layout
from inst_range_tune import read
from inst_reduction import Reduction
from inst_resources import folded


def check_graph(program):
    """Every stripe reaches the root exactly once and reads disjoint splits."""
    cap, splits, stripes = program.extent
    levels = program.frontiers or (stripes,)
    first = len(program.graph) - sum(levels) - 3
    values = {}
    for j in range(stripes):
        leaf = program.graph[first + j]
        assert leaf.grid_after == (first - 1,)
        values[first + j] = list(range(j, splits, stripes))
    for i in range(first + stripes, len(program.graph) - 2):
        values[i] = [k for source in program.graph[i].inputs for k in values[source]]
    assert sorted(values[len(program.graph) - 3]) == list(range(splits))
    dim, x, z, t = program.geometry
    assert program.blocks == 8 * splits and program.steps == (cap + splits * z * t - 1) // (splits * z * t)
    readers = Counter(k for op in program.graph for k in op.inputs if k < 2 * z)
    assert readers == Counter({k: x // 8 for k in range(2 * z)})
    assert len(contracts(program)) == len(program.graph)


def cpu():
    cap = 131072
    for dim, key in [(64, "vecWide160"), (128, "long64")]:
        r = layout(key, dim)
        sizes = []
        for z, stripes, radix, rescale in [
            (4, 4, 0, False),
            (4, 8, 0, False),
            (8, 8, 0, False),
            (4, 16, 4, True),
            (4, 16, 2, False),
        ]:
            spec = Reduction(z, 8, 80, stripes, radix, rescale)
            p = vector_program(cap, spec.bind(r, dim, cap), dim)
            check_graph(p)
            d = dict(
                groups=folded(p.graph, contracts(p), 1),
                links=["pdl"],
                execution=dict(slots=2, short=True),
                reduction=asdict(spec),
            )
            sizes.append(len(p.graph))
            code, _, plan = stages(p, d, [], None)
            assert len(plan["macros"][1]["sync"]) == len(spec.levels())
            assert ("float scale=" in code[1]["code"]) == rescale
            policy = dict(dispatch="graph", regions=[[1, key]], mappings={key: d})
            model = dict(heads=32, kv_heads=8, head_dim=dim)
            restored = compile_regions(model, cap, policy)[1][0]
            assert vector_program(cap, restored, dim).graph == p.graph
        assert sizes[1] - sizes[0] == 4 and sizes[2] - sizes[1] == 8 + 12 * (r["x"] // 8)
        for spec in [
            dict(splits=79),
            dict(radix=1),
            dict(radix=3),
            dict(t=4),
            dict(z=34),
            dict(merge_warps=0),
        ]:
            try:
                Reduction(**dict(asdict(Reduction(4, 8, 80, 16)), **spec)).bind(r, dim, cap)
            except ValueError:
                continue
            raise AssertionError(spec)
    print("Reduction DAG, coverage, regrouping and replay checks passed", flush=True)


@torch.inference_mode()
def verify(report):
    """Use the donor check's FP64 GQA reference and tolerances on stale tiles."""
    assert report["transform"]
    cap = report["capacity"]
    dim = report["model"]["head_dim"]
    region = compile_regions(report["model"], cap, report["control"])[1][-1]
    candidates = report["sites"][0]["candidates"]
    chosen = [k for _, k in report["decisions"][0] if k in candidates]
    # Cover new arithmetic and tree levels even when the reference wins.
    for pred in (lambda s: s["radix"] > 0, lambda s: s.get("rescale"), lambda s: s["z"] == 8):
        k = next((k for k, v in candidates.items() if pred(v["schedule"]["reduction"])), None)
        if k:
            chosen.append(k)
    if not chosen:
        chosen.append(next(iter(candidates)))
    cases = {}
    macros = []
    for name in dict.fromkeys(chosen):
        d = candidates[name]["schedule"]
        spec = Reduction(**d["reduction"])
        p = vector_program(cap, spec.bind(region, dim, cap), dim)
        check_graph(p)
        pair, _, _ = stages(p, d, list(range(11)), None)
        for m in pair:
            m["id"] = len(macros)
            macros.append(m)
        cases[name] = (spec, pair)
    lib = compile_many(macros, report["model"], 1, cap)
    torch.manual_seed(71039)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    qkv = rand(48, dim)
    k, v = (rand(8, cap, dim) for _ in range(2))
    data = {
        0: qkv,
        1: torch.ones_like(qkv[0]),
        2: torch.zeros_like(qkv[0]),
        3: k,
        4: v,
        5: k,
        6: v,
        9: torch.zeros(1, dtype=torch.int32, device="cuda"),
        10: rand(32, dim),
    }
    records = {}
    for name, (spec, pair) in cases.items():
        tile = spec.z * spec.t
        span = spec.splits * tile
        data[7] = torch.zeros((32, spec.splits, dim), device="cuda")
        data[8] = torch.zeros((32, spec.splits, 2), device="cuda")
        history = {}
        for pos in sorted({0, tile - 1, tile, 8 * tile + 1, span - 1, span, 2 * span + 3, cap - 1}):
            if pos >= cap:
                continue
            data[7].zero_()
            data[8].zero_()
            data[8][..., 0].fill_(-torch.inf)
            data[9].fill_(pos)
            k[:, pos].fill_(torch.nan)
            v[:, pos].fill_(torch.nan)
            data[10].fill_(torch.nan)
            for m in pair:
                lib.run(m, data, torch.cuda.current_stream().cuda_stream)
            torch.testing.assert_close(k[:, pos], qkv[32:40], atol=0, rtol=0)
            torch.testing.assert_close(v[:, pos], qkv[40:], atol=0, rtol=0)
            q = qkv[:32].double().reshape(8, 4, dim)
            score = torch.einsum("ngd,nsd->ngs", q, k[:, : pos + 1].double()) / (dim**0.5)
            ref = torch.einsum("ngs,nsd->ngd", score.softmax(-1), v[:, : pos + 1].double()).reshape(32, dim)
            torch.testing.assert_close(data[10].double(), ref, rtol=0.004, atol=0.0002)
            history[pos] = (data[10].double() - ref).abs().max().item()
        records[name] = history
        print(name, "max abs against FP64", max(history.values()), flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cpu()
    if args.report:
        if not args.output or args.output == args.report:
            parser.error("Use a separate --output for the GPU checks")
        save(args.output, verify(read(args.report)))
