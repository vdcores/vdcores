"""Measure live KV layouts, compile length regions and remeasure the resulting decoder."""

import argparse
import copy
import math
from pathlib import Path
import random
import statistics

import torch
from transformers import AutoModelForCausalLM

from inst_evolve import propose as compose, save
from inst_tune import patch_schedule, read_json
from inst_fixture import errors
from inst_generation import GenerationSession, compile_generation
from inst_ir import model_shape
from inst_length import CATALOG, LAYOUTS, compile_regions, layout, load_policy, propose, qualified


def variant(control, policy):
    """Capture another layout with the same weight packets, KV, cursor and activation buffers.

    Benchmark arms run serially. Only partial states and graph executables
    are private. Rewind the cursor and reseed before every measured run.
    """
    session = copy.copy(control)
    session.plan = plan = compile_generation(control.model.config.to_dict(), control.capacity, kv_policy=policy,
                                             attention_link=control.plan["generation"]["attention_link"])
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


def forced_errors(sessions, length, first, expected):
    """Replay common IDs outside the timer to isolate reassociation drift.

    Keep each decoder's own appended state. Replacing a sampled token also
    requires reseeding the sampler-to-embedding shortcut.
    """
    baseline = next(iter(sessions))
    ids = expected[baseline]
    result = {}
    for name, session in sessions.items():
        rewind(session, length, first)
        outputs = []
        for i in range(len(ids)):
            if i:
                session.tokens.copy_(ids[i - 1 : i])
                session.program.seed_cycle()
            session.decode(1)
            outputs.append(session.program.outputs["logits"].clone())
        logits = torch.cat(outputs).reshape(len(ids), -1)
        cache = torch.stack(
            [
                session.cache[f"{kind}.{i}"][:, :, length : length + len(ids)]
                for i in range(session.plan["model"]["layers"])
                for kind in ("k", "v")
            ]
        )
        if name == baseline:
            reference, saved = logits, cache
            torch.testing.assert_close(logits.argmax(1), ids, rtol=0, atol=0)
        torch.testing.assert_close(cache[:2], saved[:2], rtol=0, atol=0)
        drift, kv = errors(logits, reference), errors(cache, saved)
        if not all(math.isfinite(v) for v in (*drift, *kv)):
            raise AssertionError("Non-finite reassociated state")
        result[name] = dict(
            max_logits=max(drift),
            max_kv=max(kv),
            top1_equal=int((logits.argmax(1) == ids).sum().item()),
            tokens_equal=int((expected[name] == ids).sum().item()),
            steps=len(ids),
            bitwise=torch.equal(logits, reference)
            and torch.equal(cache, saved)
            and torch.equal(expected[name], ids),
        )
    return result


def measure(sessions, lengths, steps, rounds, seed, *, exact=False, prefix=None, check_cache=False):
    baseline = next(iter(sessions))
    control = sessions[baseline]
    rng = random.Random(seed)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    names = list(sessions)
    results = {}
    # One real causal prefill supplies all shorter prefixes. Descending order
    # keeps appended rows outside every subsequent prefix.
    if prefix is None:
        ids = torch.randint(32, 10000, (max(lengths)+1,), generator=torch.Generator().manual_seed(seed))
        ids[0] = 128000
        control.reset(ids)
    else:
        ids = prefix.restore(control, lengths, steps)
    # Different weight layouts may require private decoder sessions.
    # Copy the common causal prefix before the timed section in that case.
    for session in sessions.values():
        if session.cache is not control.cache:
            for key, target in session.cache.items():
                target[:, :, :max(lengths)].copy_(control.cache[key][:, :, :max(lengths)])
    ids = ids.cuda()
    for length in sorted(lengths, reverse=True):
        # Finish prefill through the first sample with one common decoder.
        rewind(control, length-1, ids[length-1:length])
        first = control.decode(1, copy=True)
        # The common first-token replay replaces the last prefill row with
        # decoder arithmetic. Replicate that row in private cache layouts.
        for session in sessions.values():
            if session.cache is not control.cache:
                for key, target in session.cache.items():
                    target[:, :, length-1].copy_(control.cache[key][:, :, length-1])
        relative_mae, attention_mae, top1 = {}, {}, {}
        for name, session in sessions.items():
            rewind(session, length, first)
            token = session.decode(1).item()
            merge = next(m for m in session.plan["macros"] if m["kind"] in ("attn_merge", "ready_group") or "partials" in m)
            attention = session.program.buffers[merge["outputs"][-1]]
            logits = session.program.outputs["logits"]
            if name == baseline:
                reference = logits.clone()
                first_attention = attention.clone()
            error = errors(logits, reference)[0]
            attention_mae[name] = errors(attention, first_attention)[0]
            top1[name] = token
            if not math.isfinite(error + attention_mae[name]):
                raise AssertionError(f"Nonfinite output from {name} after {length} tokens")
            relative_mae[name] = error
            if exact:
                torch.testing.assert_close(logits, reference, rtol=0, atol=0)
                torch.testing.assert_close(attention, first_attention, rtol=0, atol=0)
        if not rounds:
            results[length] = dict(relative_mae=relative_mae, attention_mae=attention_mae, top1=top1)
            continue
        expected = {}
        final = {}
        cache = {}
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
                    if exact:
                        final[name] = s.program.outputs["logits"].clone()
                        if check_cache:
                            cache[name] = torch.stack([v[:, :, length:length+steps] for v in s.cache.values()])
                else:
                    torch.testing.assert_close(tokens, expected[name])
                    samples[name].append(events[0].elapsed_time(events[1])/steps)
        if exact:
            for name in names:
                torch.testing.assert_close(expected[name], expected[baseline])
                if check_cache:
                    torch.testing.assert_close(cache[name], cache[baseline], atol=0, rtol=0)
                torch.testing.assert_close(final[name], final[baseline], atol=0, rtol=0,
                                           msg=lambda detail: f"{name} at length {length}: {detail}")
        medians = {k: statistics.median(v) for k, v in samples.items()}
        print(length, {k: round(v, 4) for k, v in medians.items()}, flush=True)
        results[length] = dict(samples=samples, median_ms=medians, relative_mae=relative_mae,
                               attention_mae=attention_mae, top1=top1)
        if check_cache and not exact:
            results[length]["forced"] = forced_errors(sessions, length, first, expected)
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


def refine_suffix(incumbent, screen, weights, max_regions, guard=None):
    """Preserve the incumbent through the shortest prompt and search the remaining live positions."""
    if isinstance(incumbent, dict):
        if incumbent["dispatch"] != "graph":
            raise ValueError("Refining a suffix requires a graph policy or one layout")
        old = incumbent["regions"]
    else:
        old = [[1, incumbent]] if isinstance(incumbent, str) else incumbent
    start = min(screen)+1
    prefix = [r for r in old if r[0] < start]
    candidates = {"incumbent": incumbent}
    for name, regions in propose(screen, weights, max_regions, "graph", guard).items():
        suffix = [[start, regions[0][1]], *regions[1:]]
        if prefix[-1][1] == suffix[0][1]:
            suffix.pop(0)
        policy = dict(dispatch="graph", regions=prefix+suffix)
        if isinstance(incumbent, dict) and "attention_link" in incumbent:
            policy["attention_link"] = incumbent["attention_link"]
        if isinstance(incumbent, dict) and incumbent.get("composition"):
            policy["composition"] = {n: incumbent["composition"][n] for _, n in prefix
                                     if n in incumbent["composition"]}
        if policy not in candidates.values():
            candidates[name] = policy
    return candidates


def relative_scores(holdout, weights, candidates, baseline):
    """Use all probes for correctness, and only weighted prompts for timing."""
    scores = {}
    for name in candidates:
        if all(qualified(row, name) for row in holdout.values()):
            scores[name] = sum(w * holdout[n]["median_ms"][name] / holdout[n]["median_ms"][baseline]
                               for n, w in weights.items()) / sum(weights.values())
    if baseline not in scores:
        raise ValueError("The incumbent failed numerical qualification")
    return scores


def select(holdout, weights, candidates):
    winner = next(iter(candidates))
    scores = relative_scores(holdout, weights, candidates, winner)
    # Geometry proposals are ordered by increasing deployment complexity.
    for name in scores:
        if scores[name] < scores[winner] * 0.998:
            winner = name
    return dict(scores=scores, winner=winner, policy=candidates[winner])


def select_placement(measured, weights, candidates):
    """Apply the margin once against deployment. Peers have no complexity order."""
    scores = relative_scores(measured, weights, candidates, "incumbent")
    best = min(scores, key=lambda k: (scores[k], k))
    if scores[best] >= 0.998 * scores["incumbent"]:
        best = "incumbent"
    return dict(scores=scores, winner=best, policy=candidates[best])


def combine_placements(screen, weights, evidence, candidates, trials):
    """Select independently on the prefixes that execute each body, then remeasure their union."""
    result = candidates["incumbent"]
    selected = {}
    for key in sorted({site["key"] for sites in evidence.values() for site in sites}):
        subset = {n: weights[n] for n, sites in evidence.items() if any(s["key"] == key for s in sites)}
        choices = {"incumbent": candidates["incumbent"]}
        choices.update({n: candidates[n] for n, t in trials.items() if key in t["patch"]["composition"]})
        winner = select_placement(screen, subset, choices)["winner"]
        if winner != "incumbent":
            result = patch_schedule(result, trials[winner]["patch"])
            selected[key] = winner
    return result, selected


def tune_placement(args, control, incumbent, weights, trace):
    """Feed measured tile stalls to the ordinary schedule proposer at fixed geometry."""
    generation = control.plan["generation"]
    if (trace["checkpoint"] != args.model.name or trace["gpu"] != torch.cuda.get_device_name()
            or trace["generation"] != generation):
        raise ValueError("Profile the same checkpoint, device and schedule before tuning placement")
    if not isinstance(incumbent, dict):
        incumbent = dict(dispatch="graph", regions=[[1, incumbent]] if isinstance(incumbent, str) else incumbent)
    if generation["attention_link"] != "auto":
        incumbent = dict(incumbent, attention_link=generation["attention_link"])
    candidates, trials, evidence = {"incumbent": incumbent}, {}, {}
    for length in sorted(weights, reverse=True):
        if "observation" not in trace["results"].get(str(length), {}):
            raise ValueError(f"Need --tile-waits measurements at {length}")
        obs = trace["results"][str(length)]["observation"]
        if args.pair_cuts and any("cuts" not in s for s in obs["tile_loops"]):
            raise ValueError("Collect a trace with legal cuts before pairing partitions")
        obs = dict(obs, placement_seed=args.placement_seed, explore=args.explore,
                   tile_loops=[dict(s, pair_cuts=args.pair_cuts) for s in obs["tile_loops"]])
        evidence[length] = obs["tile_loops"]
        # The same loop can be hot at several lengths. History prevents
        # compiling a placement twice when probing the same physical body.
        choices, new = compose([], obs, incumbent, [dict(trials=trials)], args.width)
        candidates.update(choices)
        trials.update(new)
    report = dict(model=control.plan["model"], checkpoint=args.model.name, gpu=trace["gpu"],
                  capacity=control.capacity, catalog=CATALOG, weights=weights, seed=args.seed,
                  steps=args.steps, candidates=candidates, trials=trials, evidence=evidence,
                  placement_seed=args.placement_seed, explore=args.explore, width=args.width)
    save(args.output, report)
    sessions = {"incumbent": control}
    for name in trials:
        print("Capturing", name, flush=True)
        sessions[name] = variant(control, candidates[name])
    screen = measure(sessions, weights, args.steps, args.rounds, args.seed, exact=True)
    selected = select_placement(screen, weights, candidates)
    joint, parts = combine_placements(screen, weights, evidence, candidates, trials)
    report.update(screen=screen, proposal=selected, selected_by_site=parts)
    save(args.output, report)
    # Always validate the proposal. If it lost to the incumbent, probe the
    # closest challenger for evidence without promoting it on that run.
    keep = {"incumbent": incumbent}
    if trials:
        best = selected["winner"]
        if best == "incumbent":
            best = min(trials, key=selected["scores"].get)
        keep[best] = candidates[best]
    if args.confirm_all:
        keep.update(candidates)
    if len(parts) > 1:
        keep["joint"] = joint
        sessions["joint"] = variant(control, joint)
    checks = set(weights)
    for r in generation["kv_regions"][1:]:
        checks.add(max(1, r["start"]-1-args.steps//2))
    held = measure({n: sessions[n] for n in keep}, checks, args.steps, args.confirm, args.seed+1, exact=True)
    selection = select_placement(held, weights, keep)
    if selection["winner"] not in ("joint", selected["winner"]):
        selection.update(winner="incumbent", policy=incumbent)
    physical = {}
    for name, session in sessions.items():
        bodies = []
        for end, runner, _ in session._bodies:
            macro = next(m for m in runner.macros if m.get("tile_loops"))
            plan = macro["tile_loops"][0]["plan"]
            bodies.append(dict(until=end, macros=len(runner.plan["macros"]), edges=runner.captured_edges,
                               choice=plan["choice"], threads=plan["threads"], shared_bytes=plan["shared_bytes"],
                               copy_owners=[plan["insts"][m]["warps"] for m in plan["moves"]]))
        physical[name] = bodies
    report.update(holdout=held, selection=selection, exact=True, physical=physical)
    save(args.output, report)
    print(selection, flush=True)


def select_connections(profile, comparison):
    """Apply a measured connection to a complete layout policy, with the first arm as incumbent."""
    for key in ("checkpoint", "gpu", "capacity"):
        if profile[key] != comparison[key]:
            raise ValueError(f"Mismatch in connection benchmark {key}")
    policy = profile["selection"]["policy"]
    _, regions = compile_regions(profile["model"], profile["capacity"], policy)
    if comparison["kv_regions"] != regions:
        raise ValueError("Connection benchmark used different layout regions")
    rows = comparison["results"].values()
    if not rows or not all(r["exact"] for r in rows):
        raise ValueError("Connection selection requires identical replay results")
    names = comparison["schedules"]
    baseline = next(iter(names))
    ratios = {name: statistics.mean(r["median_ms"][name]/r["median_ms"][baseline] for r in rows)
              for name in names}
    selected = min(ratios, key=ratios.get)
    if ratios[selected] >= 0.998:
        selected = baseline
    if not isinstance(policy, dict):
        policy = dict(dispatch="graph", regions=[[1, policy]] if isinstance(policy, str) else policy)
    return dict(profile, connection_comparison=comparison,
                connection_selection=dict(scores=ratios, winner=selected),
                selection=dict(profile["selection"], policy=dict(policy, attention_link=selected)))


@torch.inference_mode()
def main(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    ).eval()
    incumbent = load_policy(args.refine_from, model_shape(model.config.to_dict())) if args.refine_from else None
    trace = read_json(args.compose_profile) if args.compose_profile else None
    if trace and not incumbent:
        incumbent = trace["policy"]
    if trace:
        args.max_context = args.max_context or trace["generation"]["capacity"]
        args.lengths = args.lengths or sorted(map(int, trace["results"]))
    elif not args.lengths:
        args.lengths = [32, 128, 224, 384, 512, 768, 1024, 1536, 2048, 4096, 8192, 16384, 32768, 65536, 131056]
    link = incumbent.get("attention_link", "auto") if isinstance(incumbent, dict) else "auto"
    if trace:
        link = trace["generation"]["attention_link"]
    control = GenerationSession(model, args.max_context, kv_policy=incumbent if args.compose_profile else "uniform", replay_block=1,
                                eos_token_ids=[128002], attention_link=link)
    lengths = [n for n in args.lengths if n+args.steps <= control.capacity]
    if not lengths or len(set(lengths)) != len(lengths) or min(lengths) < 1:
        raise ValueError("Expected distinct positive prompt lengths within the requested KV capacity")
    if args.weights is None:
        weights = {n: 1. for n in lengths}
    else:
        weights = dict(zip(lengths, args.weights, strict=True))
        if not all(math.isfinite(w) and w > 0 for w in weights.values()):
            raise ValueError("Supply a positive finite weight per measured prefix")
    if args.compose_profile:
        return tune_placement(args, control, incumbent, weights, trace)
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
    if args.refine_from:
        # A candidate close to the uniform control can still disagree with
        # the deployed policy. Screen both before spending a third seed on
        # the complete compiled decoder, including boundary crossings.
        guard = measure({"incumbent": variant(control, incumbent), **sessions},
                        lengths, args.steps, 0, args.seed+1)
        report.update(guard=guard)
        candidates = refine_suffix(incumbent, screen, weights, args.max_regions, guard)
    else:
        candidates = proposals(screen, weights, args.max_regions)
    report.update(screen=screen, candidates=candidates)
    save(args.output, report)
    print("Comparing", candidates, flush=True)
    sessions = {name: control if policy == "uniform" else variant(control, policy)
                for name, policy in candidates.items()}
    # Include transitions inside a single graph submission on an independent
    # prefix. Keep extra probes outside the workload histogram.
    checks = set(lengths)
    for policy in candidates.values():
        if isinstance(policy, dict):
            for start, _ in policy["regions"][1:]:
                checks.add(max(1, start-1-args.steps//2))
    report["holdout_seed"] = args.seed + (2 if args.refine_from else 1)
    holdout = measure(sessions, checks, args.steps, args.confirm, report["holdout_seed"])
    selection = select(holdout, weights, candidates)
    report.update(holdout=holdout, selection=selection)
    save(args.output, report)
    print(selection, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layouts", nargs="+", choices=LAYOUTS)
    parser.add_argument("--compose-profile", type=Path, help="Recompose the measured tile instructions at fixed geometry")
    parser.add_argument("--width", type=int, default=16, help="Number of placement probes per observation")
    parser.add_argument("--refine-from", type=Path,
                        help="Keep this profile through the shortest prompt and tune up to --max-regions after it")
    parser.add_argument("--max-context", type=int)
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=17041)
    parser.add_argument("--confirm", type=int, default=9)
    parser.add_argument("--placement-seed", type=int, default=1, help="Seed for sampling joint schedules")
    parser.add_argument("--explore", action="store_true", help="Probe legal placements even for low-wait regions")
    parser.add_argument("--pair-cuts", action="store_true",
                        help="Compare each warp layout across every legal cut at fixed issue timing")
    parser.add_argument("--confirm-all", action="store_true",
                        help="Remeasure every composition on the independent prompt")
    parser.add_argument("--max-regions", type=int, default=3)
    parser.add_argument("--weights", type=float, nargs="+",
                        help="Relative importance of latency at each measured length, equal by default")
    args = parser.parse_args()
    if min(args.rounds, args.confirm, args.max_regions, args.steps, args.width) < 1:
        parser.error("Round counts, region limit and step count must be positive")
    main(args)
