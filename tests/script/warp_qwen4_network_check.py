"""Check the complete lane graph, cache effects, mixed extents, ties and cursor."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experiments/warp_factory")
)
from inst_demand import assess, demand
from inst_evolve import save
from inst_mapping import Instruction
from inst_network import Access, Budget, Timeline, place, windows
from inst_schedule import Machine
from qwen4 import flow, lane_ops, network, runtime, search_graph, streams
from qwen4.prefix import shared_prefixes, slices
from qwen4.program import program, tile_dataflow
from qwen4.schedule import capture_calls
from warp_qwen4_greedy import FACTORY, LENGTHS, fingerprint, load, prompts, read


def structural():
    for indexed in (False, True):
        actions = tile_dataflow(*program(indexed))
        buf = defaultdict(lambda: SimpleNamespace(shape=(1,)))
        buf["head"] = SimpleNamespace(shape=(248320, 2048))
        sites = list(network.import_sites(SimpleNamespace(actions=actions, buf=buf)))
        indices = [i for b in sites for i in range(b.pc, b.end)]
        assert indices == list(range(len(actions["instructions"])))
        if indexed:
            assert len(indices) == 3504
    # Multiple views on one allocation and an unrelated write. Verify
    # write-after-read as well as read-after-write and write-after-write.
    t = Timeline()
    for j, (k, w) in enumerate(
        [(2, True), (2, False), (3, True), (2, True), (2, False)]
    ):
        a = Access((j,), frozenset() if w else {k}, {k} if w else frozenset(), 4)
        t.extend(
            [Instruction((), 0)],
            [SimpleNamespace(value=SimpleNamespace(service=()))],
            [a],
        )
    assert [op.grid_after for op in t.graph] == [(), (0,), (), (0, 1), (3,)]
    assert list(windows(t, Budget())) == [(0, 2), (1,), (3,), (4,)]
    assert len(list(windows(t, Budget(cross=True)))) == 1
    # Even distinct views of shared private storage must keep both
    # endpoints of the owning edge in the same replacement.
    actions = tile_dataflow(*program(True))
    scores = torch.empty(8)
    scratch = torch.empty(16)

    def make_call(a, b, *operands):
        return runtime.Call("test", None, 1, 32, a, b, operands=operands)

    for i in (308, 654, 3422):
        assert actions["instructions"][i]["op"] == "select.top512"
        calls = [
            make_call(0, i - 1),
            make_call(i - 1, i, scores, scratch[:8]),
            make_call(i, i + 1, scores, scratch[8:]),
            make_call(i + 1, 3504),
        ]
        assert set(
            search_graph.private_cuts(actions, {"group_scores": scores}, calls)
        ) == {i}
        calls[2] = make_call(i, i + 1, scores, scratch[8:].clone())
        assert not list(
            search_graph.private_cuts(actions, {"group_scores": scores}, calls)
        )
    resource_contract()
    print("Checked SSA coverage and aliased storage")


def resource_contract():
    hw = Machine()
    t = streams.Tile(1024, (), hw)
    # An asynchronous global-to-shared transfer consumes load/store
    # bandwidth and staging space. No tensor memory accelerator is issued.
    x = t.add(
        0,
        "uint4",
        "RESULT=load(a.get(0));",
        address="a.get(0)",
        traffic=512,
        lsu=1,
        latency=hw.dram,
    )
    t.add(1, "", "(void)@0;", (x,), alu=1)
    a = [
        Access((0,), frozenset({0}), frozenset(), t.tiles, True),
        Access((), frozenset(), frozenset(), t.tiles),
    ]
    pressure = demand(t.costs, a, hw, 2000)
    assert pressure["dominant"] == "hbm" and pressure["pending"] > 0
    plan = place(t.graph, t.costs, a, hw, copies=2, stages=3)
    plan["groups"] = [[[0, 0], [1, 1]]]
    stats = assess(t, plan, hw)
    grid = stats["grids"][0]
    assert grid["stage_bytes"] == 3072 and grid["async_bytes"] == 1024 * 512
    assert grid["local_exchange"] == 1024 * 512 and "tma" not in grid["pipes"]
    assert all(grid["issue_partitions"]) and stats["edges"] == {"shared": 1}
    actual = assess(t, plan, hw, [dict(registers=96, shared=4096, active=4, local=128)])
    assert actual["grids"][0]["spill"] == 128
    net = Timeline()
    net.extend(t.graph, t.costs, a)
    model = SimpleNamespace(actions=dict(edges=[]), buf={})
    stub = SimpleNamespace(
        model=model, net=net, expressions=[(e, ()) for e in t.expressions]
    )
    index = search_graph.Windows(stub, 2)
    assert index.points == [0, 2] and index[0, 2].ids == (0, 1)
    try:
        index[0, 1]
    except ValueError:
        pass
    else:
        raise AssertionError("Cut through an unmaterialized register")


def ties(m):
    hw = Machine()
    buf = m.buf

    def bind(t):
        p = place(
            t.graph,
            t.costs,
            [Access((), frozenset(), frozenset(), t.tiles)] * len(t.graph),
            hw,
            warps=4,
        )
        ks = list(streams.emit(t, p))
        flow.build(k.source for k in ks)
        return streams.bind(m, t, ks, 0, 1)[0].invoke

    stream = torch.cuda.current_stream().cuda_stream
    select = bind(
        lane_ops.select(
            hw, 0, [buf[k] for k in ("group_scores", "position", "selected")]
        )
    )
    logits = buf["logits"]
    sample = bind(lane_ops.sample(hw, 0, (logits, buf["token"])))
    select_cases = 0
    for n in sorted({512, 513, 777, buf["group_scores"].numel()}):
        buf["position"][0] = n * 4 - 1
        for bins in (1, 23, 1024):
            data = torch.randint(bins, (n,), device="cuda").float()
            buf["group_scores"][:n].copy_(data)
            buf["selected"].fill_(-1)
            select(stream)
            if n == 512:
                assert (buf["selected"] == -1).all()
            else:
                boundary = data.topk(512).values.min()
                expected = torch.cat(
                    [torch.where(data > boundary)[0], torch.where(data == boundary)[0]]
                )[:512]
                assert torch.equal(buf["selected"], expected.int())
            select_cases += 1
    for ids in ([0, 40], [256, 31, 999], [248319], []):
        logits.fill_(-float("inf"))
        logits[ids] = 1
        sample(stream)
        assert int(buf["token"]) == int(logits.argmax())
    print("Checked", select_cases, "cutoffs and four argmax ties")

    # The optimized producer exposes a second output to its native
    # consumer. Demonstrate why replacing only the consumer is unsafe.
    opts = {
        "index_lanes": 8,
        "index_rows": 2,
        "index_threads": 256,
        "index_tiles": 264,
        "hist_tiles": "cta",
        "score_ctas": 16,
    }
    calls = runtime.compile_graph(m, opts)
    cuts = set(search_graph.private_cuts(m.actions, m.buf, calls))
    selectors = [
        i
        for i, op in enumerate(m.actions["instructions"])
        if op["op"] == "select.top512"
    ]
    assert len(selectors) == 10 and set(selectors) <= cuts
    mapping = {i: c for c in calls for i in c.instructions()}
    first = selectors[0]
    score = mapping[first - 1]
    score.operands[0].normal_()
    score.operands[1][:1028].normal_()
    buf["position"][0] = 4095
    hist = buf["index_work"][:512]
    score.invoke(stream)
    assert int(hist.sum()) == 1024
    select(stream)
    chosen = buf["selected"].clone()
    assert int(hist.sum()) == 1024
    mapping[first].invoke(stream)
    assert int(hist.sum()) == 0 and torch.equal(chosen, buf["selected"])
    print("Checked private histogram publication and reset at all ten interfaces")


def verify_intermediate(m):
    ref = runtime.compile_graph(m, {"select_cta": True, "score_ctas": 16})

    def run(calls, pattern):
        m.reset([42, 127, 91, 12])
        poison(m, 0, pattern)
        m.buf["raw"].zero_()
        out = {}
        for c in calls:
            c.invoke(torch.cuda.current_stream().cuda_stream)
            for i in c.instructions():
                for name in m.actions["instructions"][i]["outputs"]:
                    key = name.split("@")[0]
                    if (
                        key in m.buf
                        and key != "selected"
                        and not key.endswith((".kv", ".index_cache"))
                    ):
                        out[i, key] = m.buf[key].clone()
        return out

    expected = run(ref, 0)
    for warps in (1, 4):
        actual = run(network.split_control(m, warps=warps), warps)
        assert expected.keys() == actual.keys()
        for k, x in expected.items():
            assert torch.equal(raw(x), raw(actual[k])), (warps, k)
        print("Intermediate outputs", len(actual), "warps", warps)


def raw(v):
    return v.contiguous().view(-1).view(torch.uint8)


def poison(m, start, pattern):
    # Never inherit a reference output in the trial. Keep indices in
    # bounds even if their producer were to disappear from the graph.
    for k in (
        "x",
        "h",
        "logits",
        "token",
        "context",
        "qkv",
        "ab",
        "prob",
        "partial",
        "normed",
        "gu",
        "down",
        "shared_y",
        "input8",
        "mid8",
        "query",
    ):
        raw(m.buf[k]).fill_(pattern)
    m.buf["ids"].fill_(pattern)
    m.buf["selected"].fill_(0)
    for _, v in slices(m.state, start, start + 4, rolling=False):
        raw(v).fill_(pattern)


def plan(j, t, access):
    return place(t.graph, t.costs, access, t.hw, warps=1 if t.tiles > 64 else 4)


@torch.no_grad()
def verify(args):
    torch.set_num_threads(4)
    torch.manual_seed(1729)
    weights = load(args.model)
    torch.cuda.empty_cache()
    full = bool(args.prefix_bank)
    m = runtime.Decoder(weights, runtime.MAX_CONTEXT if full else 4096)
    m.sms = torch.cuda.get_device_properties(0).multi_processor_count
    ties(m)
    if not full:
        verify_intermediate(m)
    graphs = {}
    report = {
        "programs": [],
        "results": [],
        "causal": full,
        "device": torch.cuda.get_device_name(),
    }
    for count, edge in [(1, "cuda"), (2, "pdl")]:
        p = network.Program(m, steps=count)
        calls = network.compile_program(p, Budget(), plan, edge=edge)
        info = {
            "steps": count,
            "edge": edge,
            "logical": p.actions * count,
            "expressions": len(p.net.graph),
            "forwarded": p.forwarded,
            "launches": len(calls),
        }
        assert sorted(pc for c in calls for pc in c.instructions()) == list(
            range(info["logical"])
        )
        print(info)
        report["programs"].append(info)
        graphs[count] = capture_calls(m, calls)
        del p
    if full:
        parent = read(FACTORY / "results" / "inst-qwen4-schedule-h100.json.gz")
        index = json.loads((args.model / "model.safetensors.index.json").read_text())
        report["checkpoint"] = fingerprint(index)
        assert parent["checkpoint"] == report["checkpoint"]
        m.install(parent["policy"])
        snaps = shared_prefixes(
            m,
            args.prefix_bank,
            prompts(args.model, LENGTHS),
            report["checkpoint"],
            4,
            offload=True,
        )
    else:
        m.capture({"select_cta": True, "score_ctas": 16})
        snaps = {n: None for n in (0, 2, 2049, 2050, 2051, 2052, 4092)}
    for n, snap in snaps.items():
        if not full:
            for k, v in m.state.items():
                if k.endswith((".index_cache", ".kv")):
                    v.normal_()

        def reset(pattern, snap=snap, n=n):
            if snap:
                snap.rewind(m)
            else:
                m.reset([42, 127, 91, 12])
                m.buf["position"][0] = m.pos = n
            poison(m, n, pattern)

        def values(n=n):
            out = dict(slices(m.state, n, n + 4))
            out.update(
                {
                    k: m.buf[k]
                    for k in (
                        "x",
                        "logits",
                        "token",
                        "position",
                        "history",
                        "context",
                        "ids",
                    )
                }
            )
            return out

        reset(0)
        expected = []
        for _ in range(4):
            m.run(1)
            expected.append(m.buf["logits"].cpu())
            assert torch.isfinite(expected[-1]).all() and int(
                expected[-1].argmax()
            ) == int(m.buf["token"])
        state = {k: raw(v).cpu() for k, v in values().items()}
        for count, g in graphs.items():
            reset(count)
            for j in range(count, 5, count):
                g.replay()
                assert torch.equal(raw(m.buf["logits"]).cpu(), raw(expected[j - 1])), (
                    n,
                    count,
                    j,
                )
            for k, v in values().items():
                assert torch.equal(raw(v).cpu(), state[k]), (n, count, k)
        record = {
            "prefix": n,
            "steps": 4,
            "ids": [int(x.argmax()) for x in expected],
            "logits": hashlib.sha256(
                raw(torch.stack(expected)).numpy().tobytes()
            ).hexdigest(),
            "state": hashlib.sha256(
                b"".join(state[k].numpy().tobytes() for k in sorted(state))
            ).hexdigest(),
        }
        print(record)
        report["results"].append(record)
    if args.output:
        save(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--prefix-bank", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    structural()
    if args.model:
        verify(args)
