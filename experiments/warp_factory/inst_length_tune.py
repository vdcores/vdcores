"""Measure live KV layouts, compile length regions and remeasure the resulting decoder."""

import argparse
import copy
import math
from pathlib import Path
import random
import statistics

import torch
from transformers import AutoModelForCausalLM

from inst_evolve import save
from inst_fixture import errors
from inst_generation import GenerationSession, compile_generation
from inst_length import CATALOG, LAYOUTS, layout, propose, qualified


def variant(control, policy):
    """Capture another layout with the same weight packets, KV, cursor and activation buffers.

    Benchmark arms run serially. Only partial states and graph executables
    are private. Rewind the cursor and reseed before every measured run.
    """
    session = copy.copy(control)
    session.plan = plan = compile_generation(control.model.config.to_dict(), control.capacity, kv_policy=policy)
    session._neutral = []
    session.program = session._variant_program(plan)
    session._capture(1, [128002])
    return session


def rewind(session, length, token):
    session.cursor.fill_(length)
    session.tokens.copy_(token)
    session.rotary_row.copy_(session.rotary[length])
    session.next_position = length
    session._clear_partials()
    session.program.seed_cycle()


def measure(sessions, lengths, steps, rounds, seed):
    control = sessions["uniform"]
    rng = random.Random(seed)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    names = list(sessions)
    results = {}
    # One real causal prefill supplies all shorter prefixes. Descending order
    # keeps appended rows outside every subsequent prefix.
    ids = torch.randint(32, 10000, (max(lengths)+1,), generator=torch.Generator().manual_seed(seed))
    ids[0] = 128000
    control.reset(ids)
    ids = ids.cuda()
    for length in sorted(lengths, reverse=True):
        # Finish prefill through the first sample with one common decoder.
        rewind(control, length-1, ids[length-1:length])
        first = control.decode(1, copy=True)
        relative_mae, attention_mae, top1 = {}, {}, {}
        for name, session in sessions.items():
            rewind(session, length, first)
            token = session.decode(1).item()
            merge = next(m for m in session.plan["macros"] if m["kind"] == "attn_merge")
            attention = session.program.buffers[merge["outputs"][0]]
            logits = session.program.outputs["logits"]
            if name == "uniform":
                reference = logits.clone()
                first_attention = attention.clone()
            error = errors(logits, reference)[0]
            attention_mae[name] = errors(attention, first_attention)[0]
            top1[name] = token
            if not math.isfinite(error + attention_mae[name]):
                raise AssertionError(f"Nonfinite output from {name} after {length} tokens")
            relative_mae[name] = error
        expected = {}
        samples = {k: [] for k in sessions}
        for iteration in range(rounds + 1):
            rng.shuffle(names)
            for name in names:
                s = sessions[name]
                rewind(s, length, first)
                torch.cuda.synchronize()
                tokens = s.decode_until_eos(steps, timing_events=events)
                assert len(tokens) == steps and s.next_position == length+steps
                if not iteration:
                    expected[name] = tokens.clone()
                else:
                    torch.testing.assert_close(tokens, expected[name])
                    samples[name].append(events[0].elapsed_time(events[1])/steps)
        medians = {k: statistics.median(v) for k, v in samples.items()}
        print(length, {k: round(v, 4) for k, v in medians.items()}, flush=True)
        results[length] = dict(samples=samples, median_ms=medians, relative_mae=relative_mae,
                               attention_mae=attention_mae, top1=top1)
    return results


def proposals(screen, weights, max_regions):
    candidates = {"uniform": "uniform"}
    for dispatch in ("kernel", "graph"):
        paths = propose(screen, weights, max_regions, dispatch)
        single = paths["flexible"][0][1]
        if single != "uniform":
            candidates["flexible"] = single
        if len(paths["regional"]) > 1:
            candidates[dispatch] = dict(dispatch=dispatch, regions=paths["regional"])
    return candidates


def select(holdout, weights, candidates):
    scores = {}
    winner = "uniform"
    for name in candidates:
        if not all(qualified(row, name) for row in holdout.values()):
            continue
        scores[name] = sum(w * holdout[n]["median_ms"][name] / holdout[n]["median_ms"]["uniform"]
                           for n, w in weights.items()) / sum(weights.values())
        # Prefer the simpler deployment when the held-out margin is tiny.
        if scores[name] < scores[winner] * 0.998:
            winner = name
    return dict(scores=scores, winner=winner, policy=candidates[winner])


@torch.inference_mode()
def main(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    ).eval()
    control = GenerationSession(model, args.max_context, kv_policy="uniform", replay_block=1, eos_token_ids=[128002])
    lengths = [n for n in args.lengths if n+args.steps <= control.capacity]
    if not lengths or len(set(lengths)) != len(lengths) or min(lengths) < 1:
        raise ValueError("Expected distinct positive prompt lengths within the requested KV capacity")
    if args.weights is None:
        weights = {n: 1. for n in lengths}
    else:
        weights = dict(zip(lengths, args.weights, strict=True))
        if not all(math.isfinite(w) and w > 0 for w in weights.values()):
            raise ValueError("Supply a positive finite weight per measured prefix")
    sessions = {"uniform": control}
    for name in args.layouts or LAYOUTS:
        if name in sessions:
            continue
        try:
            layout(name, control.plan["model"]["head_dim"])
        except ValueError:
            if args.layouts:
                raise
            continue
        sessions[name] = variant(control, name)
    report = dict(model=control.plan["model"], checkpoint=args.model.name, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, capacity=control.capacity, steps=args.steps, seed=args.seed,
                  regions={k: s.plan["generation"]["kv_regions"] for k, s in sessions.items()})
    report.update(catalog=CATALOG, weights=weights, max_regions=args.max_regions)
    screen = measure(sessions, lengths, args.steps, args.rounds, args.seed)
    candidates = proposals(screen, weights, args.max_regions)
    report.update(screen=screen, candidates=candidates)
    save(args.output, report)
    print("Comparing", candidates, flush=True)
    sessions = {"uniform": control}
    for name, policy in candidates.items():
        if name != "uniform":
            sessions[name] = variant(control, policy)
    # Include transitions inside a single graph submission on an independent
    # prefix. Keep extra probes outside the workload histogram.
    checks = set(lengths)
    for policy in candidates.values():
        if isinstance(policy, dict):
            for start, _ in policy["regions"][1:]:
                checks.add(max(1, start-1-args.steps//2))
    holdout = measure(sessions, checks, args.steps, args.confirm, args.seed+1)
    selection = select(holdout, weights, candidates)
    report.update(holdout=holdout, selection=selection)
    save(args.output, report)
    print(selection, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layouts", nargs="+", choices=LAYOUTS)
    parser.add_argument("--max-context", type=int)
    parser.add_argument("--lengths", type=int, nargs="+",
                        default=[32, 128, 224, 384, 512, 768, 1024, 1536, 2048, 4096, 8192, 16384, 32768, 65536, 131056])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=17041)
    parser.add_argument("--confirm", type=int, default=9)
    parser.add_argument("--max-regions", type=int, default=3)
    parser.add_argument("--weights", type=float, nargs="+",
                        help="Relative importance of latency at each measured length, equal by default")
    args = parser.parse_args()
    if min(args.rounds, args.confirm, args.max_regions, args.steps) < 1:
        parser.error("Round counts, region limit and step count must be positive")
    main(args)
