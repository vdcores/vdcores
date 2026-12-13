"""CPU layout/selection checks and optional GPU checks at live KV dispatch boundaries."""

import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM

from warp_generation_check import GenerationSession, numerical, prompt
from inst_length import HERE, LAYOUTS, compile_regions, load_policy, propose, resolve_policy
from inst_length_tune import combine_placements, refine_suffix, rewind, select, select_connections, select_placement, variant
from inst_partition_check import MODEL


def fixture(measurements):
    return dict(median_ms=measurements, relative_mae=dict.fromkeys(measurements, 0.),
                attention_mae=dict.fromkeys(measurements, 0.))


def check_compiler():
    short = fixture(dict(uniform=1., pairs=0.8, long64=1.2))
    long = fixture(dict(uniform=2., pairs=3., long64=1.4))
    screen, mix = {224: short, 8192: long}, {224: 1., 8192: 1.}
    paths = propose(screen, mix, 2, "graph")
    assert paths["flexible"] == [[1, "long64"]]
    assert paths["regional"] == [[1, "pairs"], [8193, "long64"]]
    assert propose(screen, mix, 2, "kernel")["regional"] == [[1, "pairs"], [8193, "uniform"]]
    incumbent = dict(dispatch="graph", regions=[[1, "uniform"], [257, "pairs"]])
    guard = {n: fixture(row["median_ms"]) for n, row in screen.items()}
    guard[8192]["relative_mae"]["long64"] = 0.026
    refined = refine_suffix(incumbent, screen, mix, 2, guard)
    assert refined["regional"]["regions"] == [[1, "uniform"], [225, "pairs"], [8193, "uniform"]]
    assert refined["incumbent"] == incumbent
    guard[8192]["relative_mae"] = dict.fromkeys(long["median_ms"], 0.026)
    assert refine_suffix(incumbent, screen, mix, 2, guard) == {"incumbent": incumbent}
    meta = dict(checkpoint="test", gpu="test", capacity=8193)
    comparison = dict(meta, schedules={"pdl": {}, "pdl_merge": {}}, kv_regions=compile_regions(MODEL, 8193, incumbent)[1],
                      results={128: dict(exact=True, median_ms=dict(pdl=1., pdl_merge=0.999))})
    profile = dict(meta, model=MODEL, selection=dict(policy=incumbent))
    assert select_connections(profile, comparison)["connection_selection"]["winner"] == "pdl"
    comparison["results"][128]["median_ms"]["pdl_merge"] = 0.99
    assert select_connections(profile, comparison)["selection"]["policy"]["attention_link"] == "pdl_merge"
    assert propose(screen, {224: 8., 8192: 1.}, 1, "graph")["flexible"] == [[1, "pairs"]]
    long["relative_mae"]["long64"] = 1.
    assert propose(screen, mix, 2, "graph")["regional"][-1] == [8193, "uniform"]
    for variants in (dict(a=.9969, b=.995), dict(b=.995, a=.9969)):
        peers = dict(incumbent=1., **variants)
        assert select_placement({1: fixture(peers)}, {1: 1.}, peers)["winner"] == "b"
    arm = fixture(dict(uniform=1., flexible=0.9, graph=0.8999))
    assert select({1: arm}, {1: 1.}, arm["median_ms"])["winner"] == "flexible"
    assert compile_regions(MODEL, 256, "auto")[1] == []
    old = load_policy(HERE / "results/inst-length-1b-h100.json.gz", MODEL)
    assert old["regions"][-1][1] == "long128"
    assert compile_regions(MODEL, 131072, "auto")[1][-1]["stages"] > 1
    control = resolve_policy(MODEL, 131072, "auto", worker_owned=True)
    policy = resolve_policy(MODEL, 131072, "auto", use_range=False)
    assert policy["regions"] == control["regions"] and "composition" not in control
    assert compile_regions(MODEL, 131072, policy)[1][2]["placement"]["producer_warps"] == 1
    assert resolve_policy(MODEL, 16384, "auto") == policy
    for size, shape in (("1b", MODEL), ("8b", dict(MODEL, hidden=4096, intermediate=14336, layers=32, head_dim=128))):
        selected = load_policy(HERE / f"results/inst-cycle-{size}-h100.json.gz", shape)
        assert resolve_policy(shape, 131072, "auto") == selected
        assert "region_mappings" in selected
    # Separate sites can choose different owners even when neither wins the whole sweep.
    rows = {1: fixture(dict(incumbent=1., a=.9, b=1.)), 2: fixture(dict(incumbent=1., a=1., b=.8))}
    sites = {1: [dict(key="x")], 2: [dict(key="y")]}
    trials = {name: dict(patch=dict(composition={key: dict(producer_warps=i)}))
              for i, (name, key) in enumerate((("a", "x"), ("b", "y")))}
    candidates = {"incumbent": {}, **{name: t["patch"] for name, t in trials.items()}}
    joint, parts = combine_placements(rows, {1: 1., 2: 1.}, sites, candidates, trials)
    assert parts == {"x": "a", "y": "b"} and joint["composition"]["y"]["producer_warps"] == 1
    try:
        compile_regions(MODEL, 4096, dict(dispatch="kernel", regions=[[1, "slim64"], [257, "vecPipe64"]]))
    except ValueError:
        pass
    else:
        raise AssertionError("Captured block accepted different subgroup widths")
    mode, regions = compile_regions(MODEL, 8193, paths["regional"])
    assert mode == "graph" and len(regions) == 2
    assert len(compile_regions(MODEL, 8192, paths["regional"])[1]) == 1
    for invalid in [[], [[2, "pairs"]], [[1, "pairs"], [1, "uniform"]], [[1, "unknown"]],
                    dict(dispatch="kernel", regions=paths["regional"]), "wide", "vecPipe64", "pipeDeep"]:
        try:
            compile_regions(dict(MODEL, head_dim=128), 131072, invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)
    print("KV selection, workload weighting, numerical gates and region validation passed", flush=True)


@torch.inference_mode()
def check_staging(model):
    """Isolate KV movement from changes in reduction order, including stale append data."""
    control = GenerationSession(model, kv_policy="vec64", attention_link="pdl_merge", replay_block=1)
    arms = [control, *(variant(control, n) for n in ("vecPipe64", "ring64", "ringFar64"))]
    sync = dict(LAYOUTS["vecWide160"], stages=1)
    with patch.dict(LAYOUTS, sync=sync):
        wide = [variant(control, n) for n in ("sync", "vecWide160")]
    for method in ("async", "bulk"):
        for producers in (1, 2):
            placement = dict(slots=2, producer_warps=producers, copy=method)
            wide.append(variant(control, dict(dispatch="graph", regions=[[1, "vecWide160"]],
                                              composition={"vecWide160": placement})))
    # Exercise physical changes independently of data and reduction order.
    # The last two cases require opt-in shared memory on the H100.
    for cut, issue, barrier, producers, slots, consumers in (
            ("publish", "early", "cta", 0, 2, 4),
            ("publish", "late", "mbarrier", 1, 3, 2),
            ("local", "early", "named", 3, 2, 1),
            ("publish", "early", "named", 4, 7, 4),
            ("local", "early", "mbarrier", 8, 12, 4)):
        placement = dict(slots=slots, producer_warps=producers, copy="async", compute_warps=consumers,
                         cut=cut, issue=issue, barrier=barrier)
        arm = variant(control, dict(dispatch="graph", regions=[[1, "vecWide160"]],
                                    composition={"vecWide160": placement}))
        assert sum(m["kind"] == "rope" for m in arm.program.macros) == (16 if cut == "publish" else 0)
        wide.append(arm)
    ids = prompt(control.capacity).cuda()
    control.reset(ids)
    # Descending positions preserve the shared causal prefix. Cross the
    # tile, split, ring wrap and last-position boundaries with stale KV.
    for start in (control.capacity-3, 32767, 12287, 6143, 4095, 2047, 31, 0):
        for group in (arms, wide):
            for i, session in enumerate(group):
                for tensor in session.cache.values():
                    tensor[:, :, start:start+3].fill_(float("nan"))
                rewind(session, start, ids[start:start+1])
                tokens = session.decode(3, copy=True)
                logits = session.program.outputs["logits"]
                cache = torch.stack([t[:, :, start:start+3] for t in session.cache.values()])
                if i == 0:
                    expected = (tokens, logits.clone(), cache)
                else:
                    torch.testing.assert_close((tokens, logits, cache), expected, atol=0, rtol=0)
    print("Synchronous and staged logits, IDs and appended KV agree bitwise", flush=True)


@torch.inference_mode()
def check_replay(model, policy, token_link="auto"):
    gc.collect()
    s = GenerationSession(model, 4096, kv_policy=policy, token_link=token_link, eos_token_ids=[128002])
    bodies = tuple(body.graph.raw_cuda_graph_exec() for _, body, _ in s._bodies)
    for edge in (1024, 256):
        numerical(s, edge-1, 4)
        ids = prompt(edge-9)
        first = s.prefill(ids).clone()
        full = s.decode(21, copy=True)
        logits = s.program.outputs["logits"].clone()
        torch.testing.assert_close(s.prefill(ids), first)
        torch.testing.assert_close(s.decode_until_eos(21), full)
        torch.testing.assert_close(s.program.outputs["logits"], logits, rtol=0, atol=0)
        s.prefill(ids)
        split = torch.cat((s.decode(8), s.decode(1), s.decode_until_eos(1), s.decode(11)))
        torch.testing.assert_close(split, full)
        # Stop exactly at the boundary. A subsequent graph body must not
        # execute even when its interval intersects the original count.
        s.prefill(prompt(edge-1))
        expected = s.decode(1, copy=True)
        s.prefill(prompt(edge-1))
        assert s.tokens.item() != expected.item()
        s._stop[2].copy_(expected[0])
        torch.testing.assert_close(s.decode_until_eos(21), expected)
        assert s.next_position == edge and not s.decode_until_eos(1).numel()
        s._stop[2].fill_(128002)
    s.prefill(prompt(4095))
    assert s.decode_until_eos().numel() == 1
    s.prefill(prompt(2))
    assert s.decode_until_eos(3).numel() == 3
    assert bodies == tuple(body.graph.raw_cuda_graph_exec() for _, body, _ in s._bodies)
    print("Replay, split requests, boundary EOS, final position and reuse passed", policy, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--check-staging", action="store_true", help="Check 1B KV staging through capacity")
    args = parser.parse_args()
    check_compiler()
    if args.model:
        checkpoint = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
        ).eval()
        supports_vec8 = checkpoint.config.hidden_size == 2048
        if args.check_staging and not supports_vec8:
            parser.error("--check-staging requires the 1B checkpoint")
        if args.check_staging:
            check_staging(checkpoint)
            # Rebind the physical calls in both directions with a recurrent PDL edge.
            split = dict(slots=2, producer_warps=1, copy="bulk", cut="publish", compute_warps=2)
            check_replay(checkpoint, dict(dispatch="graph", attention_link="pdl_merge",
                                          regions=[[1, "vecPipe64"], [257, "parallel"], [1025, "vecPipe64"]],
                                          composition={"vecPipe64": split}), token_link="pdl")
        check_replay(checkpoint, [[1, "parallel"], [257, "long64"], [1025, "uniform"]])
        check_replay(checkpoint, dict(dispatch="kernel", regions=[[1, "pairs"], [257, "parallel"],
                                                                  [1025, "compact"]]))
        if supports_vec8:
            check_replay(checkpoint, dict(dispatch="kernel", regions=[[1, "vecPipe64"], [257, "ring64"],
                                                                      [1025, "ringFar64"]]))
        gc.collect()
        with torch.inference_mode():
            default = GenerationSession(checkpoint, eos_token_ids=[128002])
            for region in default.plan["generation"]["kv_regions"][1:]:
                numerical(default, region["start"]-2, 4)
