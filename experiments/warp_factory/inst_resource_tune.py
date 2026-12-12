"""Reproducible hardware-guided placement and independent paired validation."""

import argparse
import gc
import gzip
import json
import re
import statistics
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch
from inst_donors.fragments import bind
from inst_donors.streams import contracts, max_depth
from inst_evolve import digest, save
from inst_generation import GenerationSession
from inst_ir import llama_program, model_shape
from inst_length import CATALOG, load_policy
from inst_length_tune import measure, variant
from inst_mapping_tune import alternate_links, export_candidate, policy
from inst_resources import Device, analyze, colocate, direct, frontiers, predict
from transformers import AutoModelForCausalLM

RESULTS = Path(__file__).resolve().parent / "results"


def compiled(body):
    library = body.libraries["donor"]
    dump = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(library.so)], text=True)
    actual = []
    for m in body.macros:
        if m["kind"] != "fragment":
            continue
        symbol = library.symbols[m["id"]]
        match = re.search(
            r"Function \S*" + symbol + r"(?!\d)\S*:\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", dump
        )
        if not match:
            raise ValueError(f"Missing resource usage for {symbol}")
        r, stack, s, local = map(int, match.groups())
        actual.append(
            {
                "registers": r,
                "shared": max(0, s - 1024) + body.plan["fragment_layout"]["macros"][len(actual)].get("dynamic_bytes", 0),
                "stack": stack,
                "local": local,
                "threads": m["attrs"]["threads"],
            }
        )
        if "partials" in m:
            break
    return actual


def projection_frontier():
    """Use measured alternatives with the same interfaces as the original program."""
    with gzip.open(RESULTS / "inst-warpgroup-h100.json.gz") as f:
        studies = json.load(f)["studies"]
    candidates = {}
    for study in studies.values():
        base = study["cases"]["incumbent"]
        for row in study["cases"].values():
            if not row.get("passed"):
                continue
            changed = {k for k, v in row["schedule"].items() if base["schedule"].get(k) != v}
            if changed - {"dense", "projection"} or "dense" not in changed:
                continue
            patch = {
                k: {s: v for s, v in row["schedule"][k].items() if v != base["schedule"].get(k, {}).get(s)}
                for k in sorted(changed)
            }
            if len(patch["dense"]) != 1:
                continue
            shape, spec = next(iter(patch["dense"].items()))
            if set(spec) - {
                "atom",
                "b_producer",
                "a_stages",
                "a_prefill",
                "issue_group",
                "prefetch",
                "tile_stripes",
                "parallel_columns",
            }:
                continue
            if set(patch.get("projection", {})) - {shape}:
                continue
            # Separate new atom implementations from placement-only changes.
            width = {"mma": 1, "wgmma_rs": 4, None: 0}.get(spec.get("atom"))
            if width is None:
                continue
            ratio = row["median_ms"] / base["median_ms"]
            if width not in candidates or ratio < candidates[width]["prior_ratio"]:
                candidates[width] = {"prior_ratio": ratio, "collective_warps": width or 1, "patch": patch}
    return list(candidates.values())


def comparison(measured, weights, name):
    ratios = [measured[n]["median_ms"][name] / measured[n]["median_ms"]["incumbent"] for n in weights]
    return statistics.mean(ratios)


def exact(measured, name):
    return all(
        row["attention_mae"][name] == 0
        and row["relative_mae"][name] == 0
        and row["top1"][name] == row["top1"]["incumbent"]
        for row in measured.values()
    )


def specialize(base, key, candidates, rows, period, tile, capacity):
    """Learn a policy for the fraction of live CTAs in the last iteration.

    Pool equal remainders across different absolute lengths, then quantize
    each partial wave to the nearest measured one. The control still owns
    every unprofiled region. Runtime switches are CUDA graph conditions.
    """
    scores = {}
    for n, row in rows.items():
        phase = n % period
        for name, time in row["median_ms"].items():
            scores.setdefault(phase, {}).setdefault(name, []).append(time / row["median_ms"]["incumbent"])
    best = {}
    for phase, arms in scores.items():
        best[phase] = min(arms, key=lambda name: statistics.mean(arms[name]))

    def choose(pos):
        def delta(phase):
            return abs(phase - pos % period)

        return best[min(sorted(best), key=lambda phase: min(delta(phase), period - delta(phase)))]

    ranges = []
    mappings = {}
    trace = []
    for j, (start, layout) in enumerate(base["regions"]):
        if layout != key:
            ranges.append([start, layout])
            continue
        end = base["regions"][j + 1][0] - 1 if j + 1 < len(base["regions"]) else capacity
        stop = min(end, capacity)
        previous = None
        for first in range(start, stop + 1, tile):
            name = choose(first - 1)
            if previous == name:
                continue
            ranges.append([first, layout])
            if name != "incumbent":
                mappings[str(first)] = candidates[name]["schedule"]
            trace.append([first, name])
            previous = name
        if stop < end and previous != "incumbent":
            ranges.append([stop + 1, layout])
    return dict(base, regions=ranges, region_mappings=mappings), {
        "period": period,
        "tile": tile,
        "scores": scores,
        "best": best,
        "ranges": trace,
    }


def model_sessions(model, capacity, policy):
    return GenerationSession(model, capacity, kv_policy=policy, replay_block=1, eos_token_ids=[128002])


@torch.inference_mode()
def run(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    ).eval()
    config = model.config.to_dict()
    shape = model_shape(config)
    base = load_policy(args.reference, shape)
    control = model_sessions(model, args.capacity, base)
    regions = control.plan["generation"]["kv_regions"]
    target = [next(r for r in reversed(regions) if r["start"] <= n + 1) for n in args.lengths]
    region = target[0]
    if any(r != region for r in target):
        raise ValueError("Select a single live region")
    key = region["name"]
    index = regions.index(region)
    program, _ = bind(llama_program(config, 1, 256), args.capacity, region)
    graph = program.graph
    costs = contracts(program)
    lane = contracts(program, False)
    props = torch.cuda.get_device_properties(0)
    device = Device(sms=props.multi_processor_count, shared=props.shared_memory_per_multiprocessor)
    blocks = [program.blocks, 32]
    iterations = [max(1, round(statistics.mean(args.lengths) / (32 * region["splits"]))), 1]
    report = {
        "checkpoint": args.model.name,
        "model": shape,
        "gpu": props.name,
        "device": asdict(device),
        "capacity": args.capacity,
        "catalog": CATALOG,
        "control": base,
        "site": key,
        "seed": args.seed,
        "steps": args.steps,
        "lengths": args.lengths,
        "graph": [asdict(n) for n in graph],
        "operations": [x["op"] for x in program.actions],
        "costs": [asdict(v) for v in costs],
        "direct_costs": [asdict(v) for v in lane],
        "parallel": analyze(graph, [[v] for v in costs]),
        "candidates": {},
        "history": [],
    }

    def evaluate(proposals, stage, repeats=args.repeats, lengths=args.lengths):
        sessions = {"incumbent": control}
        for d in proposals:
            name = digest(d)[:12]
            if name in sessions:
                continue
            costs_used = costs if "execution" in d else lane
            est = predict(graph, costs_used, d, blocks, iterations, device)
            sessions[name] = v = variant(control, policy(base, key, d))
            body = v._bodies[index][1]
            actual = compiled(body)
            revised = predict(graph, costs_used, d, blocks, iterations, device, actual)
            report["candidates"][name] = {
                "schedule": d,
                "estimate": est,
                "compiled": actual,
                "corrected": revised,
            }
            print(
                stage,
                name,
                [(x["warps"], x["resident"], x["registers"]) for x in revised],
                d.get("execution"),
                flush=True,
            )
        rows = measure(sessions, lengths, args.steps, repeats, args.seed + len(report["history"]), exact=True)
        scores = {k: comparison(rows, lengths, k) for k in sessions}
        best = min((k for k in sessions if k != "incumbent"), key=scores.get)
        report["history"].append({"stage": stage, "scores": scores, "winner": best, "measurements": rows})
        save(args.output, report)
        return report["candidates"][best]["schedule"]

    # Keep distinct overlap strategies even if their roofline bounds tie.
    ranked = frontiers(graph, costs, blocks, iterations, max_depth(program), device)
    chosen = {}
    for _, extra, affine, d in ranked:
        if (extra, affine) in chosen:
            continue
        d["execution"].update(flat=True, bounded=True, short=True)
        chosen[extra, affine] = d
    best = evaluate([direct(graph, lane, device), *chosen.values()], "placement")
    gc.collect()
    # Try neighboring buffer depths and independently change publication
    # and retirement timing. Keep the measured winner in the next round.
    probes = [best]
    for d in [best, *chosen.values()]:
        if "execution" not in d:
            continue
        current = d["execution"]
        for depth in (current["slots"] - 1, current["slots"] + 1):
            if 1 <= depth <= max_depth(program):
                probes.append(dict(d, execution=dict(current, slots=depth)))
    best = evaluate(probes, "storage")
    gc.collect()
    probes = list(alternate_links(best))
    if "execution" in best:
        x = best["execution"]
        for option in ("last_use", "late", "collective", "bounded", "short"):
            probes.append(dict(best, execution=dict(x, **{option: not x.get(option)})))
    # Where all readers of two values have a common upstream issue
    # lane, test a shared publication event. Reconsider different depths
    # and warp permutations as long as they fit the measured wave budget.
    past = report["candidates"]
    waves = past[digest(best)[:12]]["corrected"][0]["waves"]
    for item in list(past.values()):
        d = item["schedule"]
        if "execution" not in d or item["corrected"][0]["waves"] > waves:
            continue
        other = colocate(graph, costs, d)
        if other != d and d["execution"]["slots"] >= best.get("execution", {}).get("slots", 1):
            probes.append(other)
    best = evaluate(probes, "handoffs")
    gc.collect()
    # Short screens can mistake jitter for a faster connection. Recheck
    # both links for the leading frontier of each measured round.
    finals = []
    for h in report["history"]:
        leaders = sorted((n for n in h["scores"] if n != "incumbent"), key=h["scores"].get)
        for n in leaders[:2]:
            finals.extend(alternate_links(past[n]["schedule"]))
        for row in h["measurements"].values():
            leader = min(leaders, key=row["median_ms"].get)
            finals.extend(alternate_links(past[leader]["schedule"]))
    tile = region["z"] * region["t"]
    period = region["splits"] * tile
    training = sorted(
        set(
            args.lengths
            + [
                n + delta
                for n in args.lengths
                for delta in (-period // 8, period // 8)
                if min(args.lengths) <= n + delta <= max(args.lengths)
            ]
        )
    )
    evaluate(finals, "connections", args.confirm, training)
    gc.collect()
    challenge, split = specialize(
        base, key, past, report["history"][-1]["measurements"], period, tile, args.capacity
    )
    report["dispatch"] = split
    name = digest(challenge)[:12]
    print("Dispatch", name, split["ranges"], flush=True)
    report["best_mapping"] = name
    dense = {"incumbent": control, name: variant(control, challenge)}
    policies = {name: challenge}
    alternatives = {}
    for item in projection_frontier():
        patch = item["patch"]
        k = digest(patch)[:12]
        policies[k] = dict(challenge, projection_choices=patch)
        dense[k] = model_sessions(model, args.capacity, policies[k])
        alternatives[k] = item
        print("projection", k, patch, flush=True)
    sample = measure(dense, args.lengths, args.steps, args.confirm, args.seed + 4)
    exact_names = [k for k in policies if exact(sample, k)]
    if not exact_names:
        raise ValueError("No exact challenger")
    winner = min(exact_names, key=lambda k: comparison(sample, args.lengths, k))
    report["projection"] = {
        "alternatives": alternatives,
        "measurements": sample,
        "exact": exact_names,
        "best": winner,
    }
    report["best_policy"] = policies[winner]
    sessions = {"incumbent": control, name: dense[winner]}
    del dense
    gc.collect()
    checks = sorted(set(args.lengths + args.checks))
    trials = []
    for j in range(args.trials):
        held = measure(sessions, checks, args.steps, args.confirm, args.seed + 5 + j, exact=True)
        trials.append(held)
    # Confirmation compares fresh prompts against the historical control.
    ratios = {n: statistics.median(comparison(t, [n], name) for t in trials) for n in checks}
    win = (
        statistics.mean(ratios[n] for n in args.lengths) < 0.998
        and all(ratios[n] < 1 for n in args.lengths)
        and max(ratios.values()) <= 1.002
    )
    report.update(
        holdouts=trials,
        ratios=ratios,
        exact=True,
        selection={"policy": policies[winner] if win else base, "winner": name if win else "incumbent"},
    )
    save(args.output, report)
    if args.candidate_output:
        export_candidate(report, args.candidate_output)
    print("Selection", report["selection"]["winner"], ratios, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=RESULTS / "inst-frontiers-1b-h100.json.gz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-output", type=Path)
    parser.add_argument("--capacity", type=int, default=8448)
    parser.add_argument("--lengths", type=int, nargs="+", default=[5120, 6144, 7168, 8192])
    parser.add_argument("--checks", type=int, nargs="*", default=[4096, 4608, 5632, 6656, 7680, 8320])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--confirm", type=int, default=21)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=47041)
    args = parser.parse_args()
    if (
        min(*args.lengths, *args.checks, args.steps, args.repeats, args.confirm, args.trials) < 1
        or max(args.lengths + args.checks) + args.steps > args.capacity
    ):
        parser.error("Positive lengths and enough capacity for all decode steps are required")
    if args.output == args.candidate_output:
        parser.error("Export the challenger to a separate file")
    run(args)
