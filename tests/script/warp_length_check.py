"""CPU layout/selection checks and optional GPU checks at live KV dispatch boundaries."""

import argparse
import gc
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from warp_generation_check import GenerationSession, numerical, prompt
from inst_length import compile_regions, propose
from inst_length_tune import select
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
    assert propose(screen, {224: 8., 8192: 1.}, 1, "graph")["flexible"] == [[1, "pairs"]]
    long["relative_mae"]["long64"] = 1.
    assert propose(screen, mix, 2, "graph")["regional"][-1] == [8193, "uniform"]
    arm = fixture(dict(uniform=1., flexible=0.9, graph=0.8999))
    assert select({1: arm}, {1: 1.}, arm["median_ms"])["winner"] == "flexible"
    assert compile_regions(MODEL, 256, "auto")[1] == []
    mode, regions = compile_regions(MODEL, 8193, paths["regional"])
    assert mode == "graph" and len(regions) == 2
    assert len(compile_regions(MODEL, 8192, paths["regional"])[1]) == 1
    for invalid in [[], [[2, "pairs"]], [[1, "pairs"], [1, "uniform"]], [[1, "unknown"]],
                    dict(dispatch="kernel", regions=paths["regional"]), "wide"]:
        try:
            compile_regions(dict(MODEL, head_dim=128), 131072, invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)
    print("KV selection, workload weighting, numerical gates and region validation passed", flush=True)


@torch.inference_mode()
def check_replay(model, policy):
    gc.collect()
    s = GenerationSession(model, 4096, kv_policy=policy, eos_token_ids=[128002])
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
    args = parser.parse_args()
    check_compiler()
    if args.model:
        checkpoint = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
        ).eval()
        check_replay(checkpoint, [[1, "parallel"], [257, "long64"], [1025, "uniform"]])
        check_replay(checkpoint, dict(dispatch="kernel", regions=[[1, "pairs"], [257, "parallel"],
                                                                  [1025, "compact"]]))
        gc.collect()
        with torch.inference_mode():
            default = GenerationSession(checkpoint, eos_token_ids=[128002])
            for region in default.plan["generation"]["kv_regions"][1:]:
                numerical(default, region["start"]-2, 4)
