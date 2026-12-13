"""Check greedy lowering, stored search decisions and optional SM90 stress cases."""

import argparse
import ctypes as C
import hashlib
import sys
from dataclasses import replace
from statistics import median

import torch
from warp_qwen4_greedy import FACTORY, LENGTHS, contrasts, controls, name

sys.path.insert(0, str(FACTORY))

from inst_evolve import digest
from qwen4 import flow, greedy, repair
from qwen4.compare import compare
from qwen4.converge import confirmed, ratio
from qwen4.cuda import Args, flow_version
from qwen4.greedy import Placement
from qwen4.program import program
from qwen4.tune import read


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Invalid schedule was accepted")


def structural():
    _, regions = program(indexed=True)
    projection, sample, step = greedy.projection(regions)
    assert projection.writes == sample.reads == ["logits"]
    assert sample.writes == step.reads[2:]
    rejected(lambda: greedy.projection(regions[:-1]))
    rejected(lambda: greedy.projection([projection, replace(sample, reads=["x"]), step]))
    rejected(lambda: Placement(tail="queue", blocks=132, queues=8, tail_warps=1))
    rejected(lambda: Placement(rows=3))
    rejected(lambda: repair.Placement(one="global/linear/98"))
    rejected(lambda: repair.Placement(two="bad/paired/64"))
    assert "repair" in repair.header()
    rejected(lambda: list(greedy.lower(15, Placement())))
    for p in controls():
        ops = list(greedy.lower(248320, p))
        assert p == Placement(**p.record())
        assert ops[0].flags == 2 * int(p.pdl) and ops[1].flags == int(p.pdl)
        assert ops[1].blocks * p.warps * p.rows == 248320
        assert len(ops) == 5 + int(p.tail == "queue")
    torch.manual_seed(123)
    w = torch.randn(39, 2048).bfloat16()
    for bits in (3, 4):
        data, meta = greedy.encode(w, bits)
        assert data.shape == (len(w), 256 * bits)
        assert (meta[:, 1] > 0).all() and (meta[:, 2] >= meta[:, 3]).all()
    rejected(lambda: greedy.encode(w, 8))
    w[0, 0] = float("nan")
    rejected(lambda: greedy.encode(w, 4))


def checked(rows, lengths, repeats, steps=64):
    assert list(rows) == list(map(str, lengths))
    for r in rows.values():
        assert r["matching_ids"] == steps
        assert set(r["checks"]) == set(r["samples"]) - {"incumbent"}
        for k, times in r["samples"].items():
            assert len(times) == repeats and min(times) > 0 and median(times) == r["median_ms"][k]
        for check in r["checks"].values():
            assert check["scores"] == 248320 * steps and len(check["contenders"]) == steps
            assert not check["violations"] and not check["activation_mismatches"]


def archive(prefix, plan_type):
    def load(key):
        return read(FACTORY / "results" / f"inst-qwen4-{key}-h100.json.gz")

    parent, selection = load("flow"), load(prefix)
    seed = [None] * len(selection["states"])
    if plan_type == repair.Placement:
        previous = load("greedy")
        assert selection["config"]["predecessor"] == digest(previous)
        assert selection["config"]["repair"] == repair.version()
        seed = [plan_type(**p).record() for p in previous["validation"]["placements"]]
    cfg = selection["config"]
    validation = selection["validation"]
    assert cfg["selector"] == greedy.version() and cfg["backend"] == flow_version()
    assert cfg["parent"] == digest(parent) and selection["checkpoint"] == parent["checkpoint"]
    assert validation["policy"] == selection["policy"] == parent["validation"]["policy"]
    assert [n for g in cfg["groups"] for n in g] == LENGTHS
    trials = wins = 0
    for group, state, final, best in zip(
        cfg["groups"], selection["states"], validation["placements"], seed, strict=True
    ):
        assert state["stop"] == "plateau" and state["stale"] == cfg["patience"]
        assert len(state["rounds"]) - state["restarts"][-1] >= cfg["patience"]
        assert not any(r["promotion"] for r in state["rounds"][-cfg["patience"] :])
        if best is None:
            assert set(state["rounds"][0]["plans"]) == set(map(name, controls()))
        for r in state["rounds"]:
            assert r["incumbent"] == best
            for k, record in r["plans"].items():
                assert name(plan_type(**record)) == k
            for row in r["screen"].values():
                assert row["matching_ids"] == cfg["steps"]
                assert set(row["samples"]) == (set(r["plans"]) - state["rejected"].keys()) | {"incumbent"}
            trials += len(r["plans"])
            scores = r["confirmation"]
            checked(scores, group, cfg["confirm"])
            keys = next(iter(scores.values()))["checks"]
            chosen = min(
                (k for k in keys if confirmed(scores, k, cfg["gain"])),
                key=lambda k: ratio(scores, k),
                default=None,
            )
            assert chosen == r["promotion"]
            if chosen:
                wins += 1
                best = r["plans"][chosen]
        assert state["best"] == best == final
    checked(validation["rows"], LENGTHS, cfg["confirm"])
    deployed = validation["placements"]
    if plan_type == Placement:
        check_counts(load("greedy-controls"), selection)
    else:
        deployed = check_transfer(selection)
    for key in ("full-window", "holdout"):
        baseline = load(key)
        data = load(prefix + "-" + key)
        warp = data["warp"]
        assert warp["uuid"] == cfg["uuid"] and warp["selector"] == cfg["selector"]
        assert warp["selection"] == deployed and warp["policy"] == validation["policy"]
        assert warp["checkpoint"] == selection["checkpoint"]
        assert warp.get("repair") == cfg.get("repair")
        if plan_type == repair.Placement and key == "full-window":
            check_index_costs(load("index-cutoff"), warp, cfg["groups"][-1])
        for engine, rows in data["summary"].items():
            assert data[engine] == baseline[engine]
            assert compare(warp, data[engine]) == rows
        for new, old in zip(warp["results"], baseline["warp"]["results"], strict=True):
            assert new["consistent"] and new["prompt_sha256"] == old["prompt_sha256"]
            assert new["sequences"] == old["sequences"]
    print(f"Checked {trials} proposals, {wins} promotions and both synchronized comparison archives")


def check_index_costs(costs, warp, positions):
    """Verify the negative control against the deployed parent and the same prefixes."""
    parent = FACTORY / "results/inst-qwen4-repair-h100.json.gz"
    assert costs["parent"] == parent.name and costs["checkpoint"] == warp["checkpoint"]
    assert costs["parent_sha256"] == hashlib.sha256(parent.read_bytes()).hexdigest()
    probe, decoder = costs["isolated"], costs["decoder"]
    assert probe["samples"].keys() == set(probe["plans"]) | {probe["reference"]}
    assert all(len(v) == probe["blocks"] for v in probe["samples"].values())
    for key, plan in probe["plans"].items():
        if plan["cutoff"] == "warp":
            assert probe["plans"]["b" + key[1:]] == dict(plan, cutoff="separate")
    hashes = {str(row["prompt"]): row["prompt_sha256"] for row in warp["results"]}
    assert decoder["positions"].keys() == set(map(str, positions))
    assert costs["decision"] == "reject" and decoder["all_finals_equal_ids_and_recurrent_state"]
    for n, case in decoder["positions"].items():
        assert case["prompt_sha256"] == hashes[n]
        rows = case["samples"]
        direct = rows[decoder["reference"]]
        assert len(direct) == decoder["blocks"] and len(rows) > 1
        for key, samples in rows.items():
            if key != decoder["reference"]:
                assert key in probe["plans"]
                assert all(x > y > 0 for x, y in zip(samples, direct, strict=True))


def check_transfer(report):
    import warp_qwen4_greedy_transfer as transfer

    review = report["qualification"]
    cfg = report["config"]
    policy = report["validation"]["placements"]
    assert review["parent"] == digest({k: v for k, v in report.items() if k != "qualification"})
    plans = transfer.contrasts(repair.Placement(**policy[-1]))
    assert review["plans"] == {k: p.record() for k, p in plans.items()}
    group = cfg["groups"][-1]
    cases = review["samples"]
    assert len(review["endings"]) == 5
    assert [(c["prefix"], c["ending"]) for c in cases] == [
        (n, ids)
        for n in group
        for ids in ([[], *review["endings"]] if n in (group[0], group[-1]) else [[]])
    ]
    for c in cases:
        steps = 32 if c["ending"] else 64
        assert len(c["tokens"]) == steps + 1 and c["steps"] == steps
        n = c["prefix"] + len(c["ending"])
        assert n + steps <= 1048576
        checked({str(n): c["row"]}, [n], cfg["confirm"], steps)
        assert set(c["row"]["checks"]) == set(plans)
        for key, p in plans.items():
            check_counters(p, c["row"]["checks"][key]["counters"], steps)
    pick = transfer.decide(cases, cfg["gain"])
    assert review["selected"] == pick
    assert review["placements"] == policy[:-1] + [plans[pick].record()]
    return review["placements"]


def check_counts(costs, selection):
    cfg, validation = selection["config"], selection["validation"]
    assert costs["search"] == digest(selection)
    for group, plan, trial in zip(cfg["groups"], validation["placements"], costs["trials"], strict=True):
        checked(trial["rows"], group, costs["repeats"])
        variants = contrasts(Placement(**plan))
        assert trial["plans"] == {k: p.record() for k, p in variants.items()}
        for row in trial["rows"].values():
            assert row["checks"].keys() == variants.keys()
            for k, p in variants.items():
                counters = row["checks"][k]["counters"]
                check_counters(p, counters, 64)


def check_counters(p, counters, steps):
    assert len(counters) == steps
    for step in counters:
        assert len(step) == 16 and min(step) >= 0 and sum(step[:8]) <= 248320
        for q, (count, head) in enumerate(zip(step[:8], step[8:], strict=True)):
            if p.tail != "queue" or q >= p.queues:
                assert count == head == 0
            else:
                workers = p.blocks * p.tail_warps // p.queues
                spill = count - workers * p.prefix
                assert head == (spill + workers if spill > 0 else 0)


REFERENCE = """
__global__ void ENTRY(Args a) {
    int i = blockIdx.x * 4 + warp;
    float score = inner<2048>(a.get(0) + 2048 * i, a.get(1));
    if (!lane) a.get(2)[i] = B(score);
}
"""


def repair_stress():
    from qwen4 import packets, repair

    v = torch.randn(256, 2048, dtype=torch.bfloat16, device="cuda") * 0.01
    v[:64, ::8] = 0
    v[64:128, 3::8] = 128
    v[128:192, 5::8] = 2**-40
    x = torch.randn_like(v[0])
    ref, out = (v.new_empty(len(v)) for _ in range(2))
    data, fixes = packets.encode(v, 110)
    assert len(fixes) > 1
    codes = [
        repair.header()
        + f"""
__global__ void ENTRY(Args a) {{
    repair::packet_dot<{mode}, {order}, 1, {packets.constant(110)}u, true>(a);
}}
"""
        for mode in range(3)
        for order in range(2)
    ]
    flow.build([REFERENCE, *codes])

    def run(code, dst):
        mod, fn = flow._MODULES[code]
        a = Args((C.c_void_p * 12)(v.data_ptr(), x.data_ptr(), dst.data_ptr()), len(v), 0, 0, 0)
        a.p[9], a.p[10] = data.data_ptr(), fixes.data_ptr()
        params = (C.c_void_p * 1)(C.addressof(a))
        rc = mod.issue(fn, len(v) // 4, 128, 0, 0, params, torch.cuda.current_stream().cuda_stream, None)
        assert rc == 0

    run(REFERENCE, ref)
    for code in codes:
        out.fill_(float("nan"))
        run(code, out)
        assert torch.equal(ref, out)
    print("Checked six packet schedules against direct BF16 loads")


@torch.inference_mode()
def stress():
    torch.manual_seed(864)
    repair_stress()
    n = 4224
    w = torch.randn(n, 2048, dtype=torch.bfloat16, device="cuda")
    w[0].zero_()
    w[2].copy_(w[-1])
    w[1, 0] = -1024
    w[1, 1] = 1024
    x = torch.empty_like(w[0])
    exact = w.new_empty(n)
    token = torch.empty(1, device="cuda", dtype=torch.long)
    pos = torch.tensor([0, 1], device="cuda", dtype=torch.int)
    ids = torch.full((64,), -1, device="cuda", dtype=torch.int)
    plans = [
        Placement(span=4, rows=4, digits=1, advance=False),
        Placement(bits=3, tail="warp", span=128, pdl=True),
        Placement(bits=3, tail="local", tail_warps=16),
        Placement(tail="local", tail_warps=2),
        Placement(bits=3, tail="queue", prefix=0, queues=8),
        Placement(tail="queue", prefix=1, queues=1, pdl=True),
        Placement(tail="queue", prefix=2, queues=8, blocks=528),
    ]
    greedy.build(n, plans)
    flow.build([REFERENCE])
    mod, fn = flow._MODULES[REFERENCE]
    abi = Args((C.c_void_p * 12)(w.data_ptr(), x.data_ptr(), exact.data_ptr()), n, 0, 0, 0)
    params = (C.c_void_p * 1)(C.addressof(abi))
    encoded = {b: greedy.encode(w, b) for b in (3, 4)}
    scratch = greedy.workspace(n, "cuda")
    cases = [
        w[-1],
        torch.randn_like(x),
        torch.zeros_like(x),
        torch.full_like(x, 2**-125),
        torch.full_like(x, 2**32),
        torch.full_like(x, 2**34),
        torch.full_like(x, float("inf")),
        torch.full_like(x, float("nan")),
    ]
    stream = torch.cuda.current_stream().cuda_stream
    for p in plans:
        ops = greedy.bind((w, x, token, *encoded[p.bits], *scratch, pos, ids), p)
        for i, value in enumerate(cases + cases[:2]):
            x.copy_(value)
            assert mod.issue(fn, n // 4, 128, 0, 0, params, stream, None) == 0
            pos[0], pos[1] = i, 2
            ids.fill_(-1)
            for op in ops:
                op.invoke(stream)
            expected = exact.float().argmax()
            assert token.item() == expected.item(), (p, i)
            if i == 0:
                assert token.item() == 2
            if i == 2:
                assert token.item() == 0
            if i in (5, 6, 7):
                assert torch.isposinf(scratch[3]).all()
            else:
                assert (scratch[3] >= exact).all()
            assert pos[0].item() == i + int(p.advance)
            if p.advance and i:
                assert ids[i + 3].item() == token.item()
                ids[i + 3] = -1
            assert (ids == -1).all()
    print(f"Checked {len(plans)} device placements with ties, exhaustive tails and reused queues")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    structural()
    if args.archive:
        archive("greedy", Placement)
        archive("repair", repair.Placement)
    if args.gpu:
        stress()
