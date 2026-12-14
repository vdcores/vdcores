"""Validate the anonymous scheduler and its CUDA transports against split arithmetic."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experiments/warp_factory")
)
from inst_schedule import Machine, arrange, partition
from qwen4 import flow, fragments, streams
from qwen4.cuda import Library


def verify():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    m = SimpleNamespace(
        sms=torch.cuda.get_device_properties(0).multi_processor_count, lib=Library()
    )
    hw = Machine()
    mats = []
    cases = []

    def check(t, expected, result, n=4):
        group = [[i, 0] for i in range(len(t.graph))]

        def test(tag, plan):
            kernels = list(streams.emit(t, plan))
            assert kernels
            cases.append((tag, t, plan, expected, result, kernels))

        base = partition(t.graph, group, [0] * len(group))
        test("direct", dict(base, copies=n))
        g, r = arrange(t.graph, t.costs, hw, warps=3, pressure=0.1)
        test("mixed", dict(partition(t.graph, g, r), copies=2, barrier="named"))
        if any(v.address for v in t.expressions):
            test("async", dict(partition(t.graph, g, r), copies=2, stages=3))
        if mats:
            return
        mats.append(t)
        for mode in ("rank", "resident", "claim", "queue", "hybrid", "static"):
            test(
                mode,
                dict(
                    base,
                    mode=mode,
                    copies=2,
                    workers=m.sms,
                    queues=5 if mode in ("queue", "hybrid") else 0,
                ),
            )
        g, r = arrange(t.graph, t.costs, hw, warps=2, ranks=2, pressure=0.01)
        for fabric in ("cluster", "grid"):
            test(fabric, partition(t.graph, g, r, fabric=fabric))
        for edge in ("cuda", "pdl"):
            test(
                edge, partition(t.graph, group, [0] * len(group), cuts=(6,), edge=edge)
            )

    def buf(*dims):
        return torch.randn(dims, device="cuda", dtype=torch.bfloat16)

    for n in (2048, 4096):
        w, x, y = buf(1024, n), buf(n), buf(1024)
        if n == 2048:
            m.lib.bind("mv2048", 256, 128, w, x, y, n=1024)(
                torch.cuda.current_stream().cuda_stream
            )
            check(fragments.project(hw, 0, (w, x, y)), y.clone(), y)
            packet = flow.encoded(m, w, 110)
            check(
                fragments.project(hw, 0, (w, x, y, *packet), packet=True, band=110),
                y.clone(),
                y,
            )
        else:
            h, coeff = buf(8192), buf(260)
            a = h.clone()
            m.lib.bind("mv4096x2", 128, 512, w, x, y, a, coeff, n=1024, s=2)(
                torch.cuda.current_stream().cuda_stream
            )
            packet = flow.encoded(m, w, 110)
            # Test injected projection separately below for repeated restores.
            check(
                fragments.project(
                    hw,
                    0,
                    (w, x, y, h, coeff, *packet),
                    packet=True,
                    band=110,
                    inject=True,
                ),
                (a, h.clone()),
                h,
            )
    for G in (4, 16):
        R = 2048 if G == 4 else 1024
        w = (torch.rand(8, R, G * 128, device="cuda") * 0.25).to(torch.float8_e4m3fn)
        sc = torch.randn(8, R // 128, G, device="cuda")
        x = buf(8, G * 128).float().to(torch.float8_e4m3fn)
        xs = torch.randn(8, G, device="cuda")
        ids = torch.randperm(8, device="cuda", dtype=torch.int)
        y = buf(8, R)
        ports = (w, sc, x, xs, ids, y)
        m.lib.bind("gu16" if G == 16 else "dn4", 8 * R // 16, G * 32, *ports)(
            torch.cuda.current_stream().cuda_stream
        )
        check(fragments.expert(hw, 0, ports, groups=G), y.clone(), y, 1)
    x, w, y, z = buf(4096), buf(128), buf(12352), buf(4096)
    m.lib.bind("gate_stage", 8, 128, x, w, y, z)(
        torch.cuda.current_stream().cuda_stream
    )
    check(fragments.gated(hw, 0, (x, w, y, z)), z.clone(), z)
    # Cover every row exactly once. Repeated writes of the same value could
    # otherwise hide a duplicate owner in a physical placement or ticket queue.
    counts = torch.zeros(4099, device="cuda", dtype=torch.int32)
    events = streams.Tile(len(counts), (counts,), hw)
    events.add(0, "", "if(!lane)atomicAdd(a.get<int>(0)+row,1);", atomic=1)
    for mode in ("direct", "rank", "resident", "claim", "static", "queue", "hybrid"):
        plan = dict(
            partition(events.graph, [[0, 0]], [0]),
            copies=3,
            mode=mode,
            workers=m.sms,
            queues=7 if mode in ("queue", "hybrid") else 0,
        )
        cases.append(
            (
                mode,
                events,
                plan,
                torch.ones_like(counts),
                counts,
                list(streams.emit(events, plan)),
            )
        )
    stream = torch.cuda.current_stream().cuda_stream
    h, w, y = buf(8192), buf(8192), buf(2048)
    m.lib.bind("mix", 8, 256, h, w, y)(stream)
    check(fragments.pointwise(hw, 0, (w, h, y)), y.clone(), y)
    d, p, sh, y = buf(8, 2048), buf(9), buf(2048), buf(2048)
    m.lib.bind("combine", 8, 256, d, p, sh, y)(stream)
    check(fragments.combine(hw, 0, (d, p, sh, y)), y.clone(), y)
    coef = buf(260)
    h = buf(8192)
    start = h.clone()
    m.lib.bind("inject", 32, 256, h, y, coef)(stream)
    check(fragments.inject(hw, 0, (h, y, coef)), (h.clone(), start), h)
    joined = streams.splice(
        fragments.combine(hw, 0, (d, p, sh, y)), fragments.inject(hw, 2, (h, y, coef))
    )
    assert len(joined.graph) == 48 and not any(op.grid_after for op in joined.graph)
    check(joined, (h.clone(), start), h)
    # Different row extents require a grid boundary, but independent reads
    # of the matrix can move into the preceding launch.
    w2, x2, z2 = buf(1024, 2048), buf(2048), buf(1024)
    inputs = (buf(8192), buf(8192), x2)
    m.lib.bind("mix", 8, 256, *inputs)(stream)
    m.lib.bind("mv2048", 256, 128, w2, x2, z2, n=1024)(stream)
    t = streams.splice(
        fragments.pointwise(hw, 0, (inputs[1], inputs[0], x2)),
        fragments.project(hw, 2, (w2, x2, z2)),
    )
    g, r = arrange(t.graph, t.costs, hw, warps=2, pressure=0.1)
    # Force at least one early load across this particular cut.
    g.sort(key=lambda pair: 0 if t.expressions[pair[0]].pc == 2 else 1)
    for edge in ("cuda", "pdl"):
        plan = dict(partition(t.graph, g, r, edge=edge), copies=2)
        assert len(plan["groups"]) == 2
        cases.append((edge, t, plan, z2.clone(), z2, list(streams.emit(t, plan))))
    x2.zero_()
    for pair, n in ((0, 16), (1, 32)):
        x = buf(128 * n * (1 + pair))
        y = torch.empty(32 * n, device="cuda", dtype=torch.int)
        scales = torch.empty(n, device="cuda")
        m.lib.bind("quant", n // 4, 128, x, y, scales, n=n, s=pair)(stream)
        t = fragments.quantize(hw, 0, (x, y, scales))
        check(t, y.clone(), y)
        check(t, scales.clone(), scales)
    state = buf(4096, 128).float()
    start = state.clone()
    qkv = torch.randn(8192, device="cuda") / 8
    ab = torch.rand(64, device="cuda")
    y = buf(4096)
    m.lib.bind("delta", 512, 256, state, qkv, ab, y)(stream)
    t = fragments.delta(hw, 0, (state, qkv, ab, y))
    check(t, (state.clone(), start), state)
    # Every configuration must see the same unmodified recurrent input.
    expected_delta = y.clone()
    check(t, expected_delta, y)
    # The decoded n-gram ID can fit an int while its byte offset overflows.
    # Exercise the first row just beyond the signed 32-bit address boundary.
    row = (1 << 24) + 1
    history = torch.tensor([0, 0, 0], dtype=torch.int32, device="cuda")
    position = torch.zeros(2, dtype=torch.int32, device="cuda")
    meta = torch.tensor([1] * 19 + [row] * 16, dtype=torch.int64, device="cuda")
    table = torch.empty((row + 1) * 128, device="cuda", dtype=torch.float8_e4m3fn)
    table[-128:].copy_(torch.arange(128, device="cuda").float())
    scale = torch.tensor([0.25], device="cuda", dtype=torch.bfloat16)
    embedding = buf(2048)
    hidden, out = buf(8192), buf(2048)
    ports = history, position, embedding, hidden, meta, table, scale, out
    t = fragments.embedding(hw, 0, ports)
    check(t, (table[-128:].float() * 0.25).bfloat16().repeat(16), out)
    check(t, embedding.repeat(4), hidden)
    print("building", len(cases))
    # One warp can issue loads for several different row extents. Both
    # guards are true on the first 32 rows. Their buffers must not alias.
    src = [torch.full((64, 128), i, device="cuda", dtype=torch.int) for i in (10, 666)]
    dst = torch.zeros((2, 64, 128), device="cuda", dtype=torch.int)
    expected = torch.stack(src)
    expected[1, 32:].zero_()
    t = streams.Tile(64, (*src, *dst), hw)
    for i in range(2):
        address = f"a.get<uint4>({i})+row*32+lane"
        t.add(i, "uint4", f"RESULT=*({address});", address=address)
    for i in range(2):
        t.add(i, "", f"a.get<uint4>({2 + i})[row*32+lane]=@0;", (i,))
    for i in (1, 3):
        t.expressions[i] = replace(t.expressions[i], extent=32)
    base = partition(t.graph, [[i, 0] for i in range(4)], [0] * 4)
    for depth in (1, 2, 8):
        plan = dict(base, stages=depth, copies=3)
        cases.append(
            ("mixed extents", t, plan, expected, dst, list(streams.emit(t, plan)))
        )
    flow.build(k.source for *_, ks in cases for k in ks)
    for tag, t, _plan, expected, result, ks in cases:
        calls = streams.bind(m, t, ks, 3, 7)
        backup = None
        if type(expected) == tuple:
            expected, backup = expected
        for _ in range(3):
            if expected is expected_delta:
                state.copy_(start)
            if backup is not None:
                result.copy_(backup)
            else:
                result.zero_()
            for c in calls:
                c.invoke(torch.cuda.current_stream().cuda_stream)
            if not torch.equal(expected, result):
                print(
                    "mismatches",
                    torch.sum(expected != result),
                    expected.flatten()[:4],
                    result.flatten()[:4],
                )
                raise AssertionError(tag)
        if tag in ("claim", "rank", "resident"):
            c = calls[0]
            rows = m.ownership[3, 0, c.grid, tag]
            assert sorted(rows[c.grid : 2 * c.grid].tolist()) == list(range(c.grid))
            print("sms", rows[: c.grid].unique().numel())
        print(tag, len(t.graph), [(c.grid, c.threads) for c in calls])


if __name__ == "__main__":
    verify()
