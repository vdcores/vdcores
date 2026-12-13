"""Qwen4 schedule integrity, E4M3 fragments and sparse-selected attention."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

FACTORY = Path(__file__).resolve().parents[2] / "experiments/warp_factory"
sys.path.insert(0, str(FACTORY))
from inst_evolve import digest
from qwen4.cuda import Library
from qwen4.donors import manifest
from qwen4.placement import widths
from qwen4.program import program, tile_dataflow
from qwen4.runtime import Decoder, buffers, compile_graph, schedule_edges
from qwen4.tune import propose, read
from qwen4.validate import select
from qwen4.weights import pack, unpack


def shapes(capacity):
    """Resolve the real lowering and all candidate cuts without allocating weights."""
    ir, regions = program(capacity > 2051)
    b = defaultdict(lambda: None)
    for region in regions:
        if region.kind != "mv":
            continue
        weight, activation = region.reads
        y = region.writes[0]
        k = dict(normed=8192, coeff=256, context=4096, shared_x=512).get(activation, 2048)
        n = dict(
            low=256 if weight == "last.down" else 260,
            high=8192,
            logits=248320,
            scores=1281,
            raw=12352,
            raw_index=640,
            ple_kv=10240,
        ).get(y, 2048)
        if y == "raw" and int(weight.split(".")[0]) % 4 == 3:
            n = 9216
        b[weight] = torch.empty(n, k, device="meta")
    b["ple_kv"] = torch.empty(10240, device="meta")
    b["group_scores"] = torch.empty(capacity // 4, device="meta")
    lib = SimpleNamespace(bind=lambda *a, **kw: None)
    return SimpleNamespace(
        ir=ir, actions=tile_dataflow(ir, regions), regions=regions, capacity=capacity, buf=b, lib=lib
    )


def audit(report):
    assert len(manifest()) > 20
    model = shapes(2048)
    base = compile_graph(model, {})
    assert len(base) == len(model.regions)
    try:
        schedule_edges(model.actions, base[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("Missing token publication")
    assert 32 not in widths(12352, 80, 0, 132)
    ops = model.actions["instructions"]
    load = next(i for i, op in enumerate(ops) if op["op"] == "state.load")
    assert ops[load]["inputs"] == ["0.state"]
    assert ops[load + 1]["inputs"][1].startswith("ab@")
    # Repeated shapes reuse one graph and switches occur at device positions.
    events = []

    def capture(policy):
        return SimpleNamespace(replay=lambda: events.append(policy.get("tile_warps", {})))

    dummy = SimpleNamespace(capture=capture, capacity=8, pos=0, buf={"history": torch.zeros(11)})
    shape = {"12352x2048": 4}
    table = Decoder.install(dummy, [[0, {}], [2, {"tile_warps": shape}], [5, {}]])
    dummy.graph = table[-1][1]
    assert table[0][1] is table[-1][1]
    Decoder.run(dummy, 7)
    assert events == [{}, {}, shape, shape, shape, {}, {}]
    torch.manual_seed(8)
    x = torch.randn(2, 32, 128).to(torch.float8_e4m3fn)
    assert torch.equal(unpack(pack(x)).view(torch.uint8), x.view(torch.uint8))
    toy = {n: dict(median_ms=dict(incumbent=10, a=a, b=b)) for n, a, b in [(1, 2, 8), (9, 9, 2)]}
    assert select(toy, dict(a={"gu": 2}, b={"gu": 8})) == [[0, {"gu": 2}], [5, {"gu": 8}]]
    if not report:
        return
    rows = read(report)
    assert rows["donors"] == manifest()
    assert rows["dataflow"] == digest(model.actions)
    assert rows["ir"] == digest(model.ir)
    validation = rows["validation"]
    assert all(
        r["exact_logits"]["selected"] and r["matching_tokens"]["selected"] == validation["steps"]
        for r in validation["measurements"].values()
    )
    assert rows["instructions"] == len(model.ir["instructions"])
    assert len(rows["arms"]) == sum(len(epoch["arms"]) for epoch in rows["history"])
    for policy in rows["arms"].values():
        compile_graph(model, policy)
    indexed = shapes(16384)
    for _, policy in validation["policy"]:
        assert len(compile_graph(model, policy)) <= len(base) + 20
        compile_graph(indexed, policy)
    fresh = propose(rows, 6, 919)
    assert fresh and not set(fresh).intersection(rows["arms"] | rows.get("rejected", {}))


def fp8(call):
    for n, k in [(1024, 2048), (2048, 512)]:
        w = torch.randn(8, n, k, device="cuda").to(torch.float8_e4m3fn)
        p = pack(w)
        scale = torch.rand(8, n // 128, k // 128, device="cuda")
        x = torch.randn(1 if n == 1024 else 8, k, dtype=torch.bfloat16, device="cuda")
        ids = torch.randperm(8, device="cuda", dtype=torch.int)
        q = torch.empty_like(x, dtype=w.dtype)
        sx = torch.empty(x.numel() // 128, device="cuda")
        call("quant", sx.numel() // 4, 128, x, q, sx, n=sx.numel())
        blocks = x.float().view(-1, 128)
        torch.testing.assert_close(sx, blocks.abs().amax(1) / 448)
        expected = (blocks / sx[:, None]).to(q.dtype)
        assert torch.equal(q.float().view_as(expected), expected.float())
        dot = (w.float()[ids].view(8, n, -1, 128) * q.float().view(-1, 1, k // 128, 128)).sum(-1)
        ref = (dot * scale[ids].repeat_interleave(128, 1) * sx.view(-1, 1, k // 128)).sum(-1).bfloat16()
        out = torch.empty_like(ref)
        previous = None
        for s in [2, 4, 8, 16] if n == 1024 else [1, 2, 4]:
            call(("gu" if n == 1024 else "dn") + str(s), 8 * n // 16, 32 * s, p, scale, q, sx, ids, out)
            torch.testing.assert_close(out, ref, atol=0.12, rtol=0.01)
            if previous is not None:
                assert torch.equal(out, previous)
            previous = out.clone()


def sparse(call):
    b, _ = buffers(4096)
    pos = b["position"]
    cache = b["3.index_cache"]
    gamma = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    raw = b["raw_index"]

    def normalize(x, p):
        v = x.float()
        v = (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1.0e-6) * (1 + gamma.float())).bfloat16()
        c, s = b["trig"][p].chunk(2)
        u, w = v[..., :64].chunk(2, -1)
        return torch.cat((u * c - w * s, w * c + u * s, v[..., 64:]), -1)

    tail = []
    for p in range(2048, 2052):
        pos[0] = p
        raw.normal_()
        tail.append(raw[-128:].float())
        call("pool", 5, 128, raw, gamma, gamma, cache, pos, b["trig"], b["index_q"])
    torch.testing.assert_close(cache[516], normalize(torch.stack(tail).mean(0).bfloat16(), 2048))
    query = b["index_q"].reshape(4, 128)
    torch.testing.assert_close(query, normalize(raw[:512].reshape(4, 128), 2051))
    cache[4:516].normal_()
    call("group_scores", 256, 128, query, cache, pos, b["group_scores"], n=1024)
    ref = (query.float() @ cache[4:517].float().T).relu().sum(0) / (128**0.5)
    torch.testing.assert_close(b["group_scores"][:513], ref, atol=2e-5, rtol=2e-5)
    assert b["group_scores"][513:].isneginf().all()
    for key in ["query", "3.kv", "raw"]:
        b[key].normal_()
    for length in (1, 63, 64, 2048, 2051, 2052, 2055, 4096):
        pos[0] = length - 1
        if length > 2051:
            b["selected"].copy_(torch.randperm(length // 4, device="cuda")[:512])
        ports = [
            b[k]
            for k in ("query", "3.kv", "raw", "position", "context", "partial", "selected", "packed_values")
        ]
        call("scan", 16, 256, *ports, s=1)
        expected = b["context"].clone()
        for score, pv in (("scores_pack", "packed_values"), ("scores", "index_values"), ("scores", "values")):
            call(score, 256 + (4 * 257 if score == "scores_pack" else 0), 128, *ports, n=256)
            call("softmax", 16, 256, *ports)
            call(pv, 128, 32, *ports)
            assert torch.equal(b["context"], expected), (pv, length)
        ids = torch.arange(length, device="cuda")
        if length > 2051:
            groups = (b["selected"][:, None] * 4 + ids[:4]).flatten()
            ids = torch.cat((groups, ids[length // 4 * 4 :]))
        kv = b["3.kv"][ids].reshape(-1, 2, 2, 256)
        q = b["query"].reshape(16, 256)
        k, v = (a.transpose(0, 1).repeat_interleave(8, 0).float() for a in kv.unbind(1))
        s = (q.float()[:, None, :] * k).sum(-1).bfloat16().float() / 16
        gated = (v * s.softmax(-1).bfloat16().float().unsqueeze(-1)).sum(1).bfloat16() * b["raw"][
            :8192
        ].reshape(16, 512)[:, 256:].sigmoid()
        torch.testing.assert_close(expected, gated.flatten(), rtol=0.02, atol=0.003)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--report", type=Path, default=FACTORY / "results/inst-qwen4-fp8-h100.json.gz")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()
    audit(None if args.no_report else args.report)
    if args.gpu:
        lib = Library()

        def run(*args, **kw):
            lib.bind(*args, **kw)(torch.cuda.current_stream().cuda_stream)

        fp8(run)
        sparse(run)
    print("Qwen4 checks passed")
