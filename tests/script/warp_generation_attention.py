"""Interleave CUDA, PDL and a sharded attention queue with identical live KV and token links."""

import argparse
from pathlib import Path
import random
import statistics

import torch
from transformers import AutoModelForCausalLM

from warp_generation_check import GenerationSession, prompt
from inst_generation import ATTENTION_PDL
from inst_ir import model_shape
from inst_length import resolve_policy
from inst_evolve import save
from inst_length_tune import rewind, select_connections
from inst_tune import read_json


@torch.inference_mode()
def main(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    ).eval()
    # Use the same feasible placement on every arm of a connection-only test.
    policy = resolve_policy(model_shape(model.config.to_dict()), args.capacity, args.kv_policy,
                            worker_owned="queue" in args.links, use_range=False)
    sessions = {link: GenerationSession(model, args.capacity, attention_link=link, token_link=args.token_link,
                                        kv_policy=policy,
                                        replay_block=1, eos_token_ids=[128002])
                for link in args.links}
    control = next(iter(sessions.values()))
    report = dict(checkpoint=args.model.name, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  capacity=args.capacity, steps=args.steps, rounds=args.rounds,
                  token_link=control.plan["generation"]["token_link"],
                  kv_regions=control.plan["generation"]["kv_regions"], results={}, schedules={})
    for name, s in sessions.items():
        assert s.plan["generation"]["kv_regions"] == report["kv_regions"]
        assert s.plan["generation"]["token_link"] == report["token_link"]
        report["schedules"][name] = dict(edges=s.program.captured_edges, launches=len(s.program.calls),
                                         bodies=[p.captured_edges for _, p, _ in s._bodies])
    if {"pdl", "pdl_merge"} <= sessions.keys():
        for (_, p, _), (_, m, _) in zip(sessions["pdl"]._bodies, sessions["pdl_merge"]._bodies, strict=True):
            assert m.captured_edges["pdl"] - p.captured_edges["pdl"] == control.plan["model"]["layers"]
    print(report, flush=True)
    events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
    names = list(sessions)
    rng = random.Random(452)
    for length in args.lengths:
        ids = prompt(length)
        first = control.prefill(ids).clone()
        reference = control.decode(args.steps, copy=True)
        logits = control.program.outputs["logits"].clone()
        for s in list(sessions.values())[1:]:
            for key, cache in control.cache.items():
                s.cache[key][:, :, :length].copy_(cache[:, :, :length])
            s._stop[1].fill_(length-1)
        samples = {link: [] for link in sessions}
        for iteration in range(args.rounds+2):
            rng.shuffle(names)
            for link in names:
                s = sessions[link]
                rewind(s, length, first)
                torch.cuda.synchronize()
                tokens = s.decode_until_eos(args.steps, timing_events=events)
                assert s.next_position == length + args.steps
                torch.testing.assert_close(tokens, reference)
                torch.testing.assert_close(s.program.outputs["logits"], logits, rtol=0, atol=0)
                if iteration >= 2:
                    samples[link].append(events[0].elapsed_time(events[1])/args.steps)
        for s in list(sessions.values())[1:]:
            for key, cache in control.cache.items():
                torch.testing.assert_close(s.cache[key][:, :, length:length+args.steps],
                                           cache[:, :, length:length+args.steps], rtol=0, atol=0)
        median = {k: statistics.median(v) for k, v in samples.items()}
        print(length, median, flush=True)
        report["results"][length] = dict(median_ms=median, samples=samples, exact=True)
        save(args.output, report)
    if args.policy_output:
        tuned = select_connections(read_json(Path(args.kv_policy)), report)
        print(tuned["connection_selection"], flush=True)
        save(args.policy_output, tuned)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-link", default="auto")
    parser.add_argument("--kv-policy", default="auto")
    parser.add_argument("--policy-output", type=Path,
                        help="Save the input layout profile with a measured connection. First link is the incumbent.")
    parser.add_argument("--links", nargs="+", choices=(*ATTENTION_PDL, "queue"),
                        default=["cuda", "pdl", "queue"])
    parser.add_argument("--capacity", type=int, default=16384)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--lengths", type=int, nargs="+", default=[224, 512, 1024, 2032, 4096, 8192, 16352, 32])
    args = parser.parse_args()
    if args.policy_output and not Path(args.kv_policy).is_file():
        parser.error("Connection selection requires a measured --kv-policy file")
    if len(args.links) != len(set(args.links)) or len(args.lengths) != len(set(args.lengths)):
        parser.error("Use distinct links and prompt lengths")
    if min(*args.lengths, args.steps, args.rounds) < 1 or max(args.lengths)+args.steps > args.capacity:
        parser.error("Expected positive measurements within KV capacity")
    main(args)
