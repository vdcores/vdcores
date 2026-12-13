"""Evolve and validate length-dependent instruction schedules on full decode graphs."""

import argparse
import gc
import gzip
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
from inst_donors import lower
from inst_donors.fragments import vector_program
from inst_donors.streams import contracts, max_depth
from inst_evolve import digest, save
from inst_generation import compile_generation, macro_provider
from inst_ir import model_shape
from inst_joint_tune import candidates as joint_candidates
from inst_joint_tune import cost as joint_cost
from inst_joint_tune import learn_regressions
from inst_length import CATALOG, compile_regions, load_policy, qualified
from inst_length_tune import measure, variant
from inst_population import access_costs, progress, propose, scores, specialists
from inst_reduction_policy import (
    accuracy,
    champion_policy,
    safe,
    scope_choice,
    scope_regions,
    scoped_policy,
    shortest_path,
)
from inst_reduction_search import domain, program_for, propose_graphs
from inst_resource_tune import RESULTS, compiled, model_sessions
from inst_resources import Device, predict
from transformers import AutoModelForCausalLM


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return json.load(f)


def reference(shape, transform=False):
    if transform:
        size = {64: "1b", 128: "8b"}[shape["head_dim"]]
        return load_policy(RESULTS / f"inst-range-{size}-h100.json.gz", shape)
    tag = {64: "inst-resources-1b-h100", 128: "inst-length-8b-h100"}[shape["head_dim"]]
    p = load_policy(RESULTS / (tag + ".json.gz"), shape)
    return dict(dispatch="graph", regions=[[1, p]]) if isinstance(p, str) else p


def points(capacity, steps):
    """Stratify on a log scale and include live tail and full-pass cases."""
    grid = [
        1,
        64,
        256,
        512,
        1024,
        1536,
        2048,
        2560,
        3072,
        4096,
        5120,
        6144,
        7168,
        8192,
        10240,
        12288,
        16384,
        24576,
        32768,
        49152,
        65536,
        98304,
        capacity - steps,
    ]
    return sorted({n for n in grid if 0 < n <= capacity - steps})


def domains(shape, capacity, base, lengths, steps, transform=False, joint=False):
    if transform:
        return [domain(shape, capacity, base, lengths)]
    _, regions = compile_regions(shape, capacity, base)
    groups = []
    for i, r in enumerate(regions):
        left = r["start"] - 1
        right = regions[i + 1]["start"] - 1 if i + 1 < len(regions) else capacity
        dims = tuple(r[k] for k in ("x", "y", "z", "t", "splits", "merge_warps"))
        if groups and groups[-1]["dims"] == dims:
            groups[-1].update(right=right, region=r)
        else:
            groups.append(dict(left=left, right=right, region=r, dims=dims))
    for group in groups:
        if joint:
            group["prior"] = next(
                (
                    r["mapping"]
                    for r in reversed(regions)
                    if group["left"] < r["start"] <= group["right"] and "mapping" in r
                ),
                None,
            )
        lo, hi = group["left"], group["right"]
        if hi - max(1, lo) < steps:
            raise ValueError("Requested step count does not fit a geometry")
        group["lengths"] = sorted({max(1, lo), hi - steps, *[n for n in lengths if lo <= n <= hi - steps]})
    return groups


class Prefix:
    """One causal prefill, with a snapshot of every row the search can overwrite."""

    def __init__(self, control, lengths, steps, seed):
        self.cache = control.cache
        self.steps = steps
        self.lengths = set(lengths)
        ids = torch.randint(
            32,
            10000,
            (max(lengths) + 1,),
            generator=torch.Generator().manual_seed(seed),
        )
        ids[0] = 128000
        control.reset(ids)
        self.ids = ids.cuda()
        # Graph capture warms position zero. Common first sample warms n-1.
        touched = {0}
        for n in lengths:
            touched.update(range(n - 1, min(n + steps, max(lengths))))
        self.indices = torch.tensor(sorted(touched), device="cuda")
        self.saved = {k: v.index_select(2, self.indices) for k, v in self.cache.items()}
        torch.cuda.synchronize()

    def restore(self, control, lengths, steps):
        if control.cache is not self.cache or not self.lengths.issuperset(lengths) or steps > self.steps:
            raise ValueError("Trial exceeds saved causal prefix")
        for k, v in self.cache.items():
            v.index_copy_(2, self.indices, self.saved[k])
        return self.ids


def arm(base, site, mapping):
    key = site["region"]["name"]
    p = dict(dispatch="graph", regions=[[1, key]], mappings={key: mapping})
    for k in ("attention_link", "projection_choices"):
        if k in base:
            p[k] = base[k]
    return p


def precompile(control, policies, workers):
    cfg = control.model.config.to_dict()

    def build(policy):
        plan = compile_generation(
            cfg,
            control.capacity,
            kv_policy=policy,
            attention_link=control.plan["generation"]["attention_link"],
        )
        macros = [m for m in plan["macros"] if macro_provider(m) == "donor"]
        lower.compile_many(macros, plan["model"], 1, control.capacity)

    # Compile independent translation units concurrently. CUDA graph
    # capture and all measurements stay serial on the same device.
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(build, policies))


def trials(control, site, candidates, report, prefix, lengths, rounds, seed, workers, *, forced=False):
    policies = {k: arm(report["control"], site, d["schedule"]) for k, d in candidates.items()}
    precompile(control, policies.values(), workers)
    sessions = {"incumbent": control}
    for name, p in policies.items():
        sessions[name] = v = variant(control, p)
        item = candidates[name]
        item["compiled"] = compiled(v.program)
    rows = measure(
        sessions,
        lengths,
        report["steps"],
        rounds,
        seed,
        exact=not report.get("transform"),
        prefix=prefix,
        check_cache=forced or not report.get("transform"),
    )
    return rows


def evolve(control, report, sites, args, target):
    device = Device(**report["device"])
    prefix = Prefix(control, {n for s in sites for n in s["lengths"]}, args.steps, args.seed)
    print("Common prefill ready", flush=True)
    for epoch in range(target):
        for i, (site, state) in enumerate(zip(sites, report["sites"], strict=True)):
            if len(state["history"]) > epoch:
                continue
            seed = args.seed + epoch * 100 + i
            program = vector_program(args.capacity, site["region"], report["model"]["head_dim"])
            costs = contracts(program)
            blocks = [program.blocks, 32]
            span = site["region"]["splits"] * site["region"]["z"] * site["region"]["t"]
            steps = [min(5, (max(site["lengths"]) // span) + 1), 1]
            # Reuse placements after a compiler or runtime change, never
            # the old timings. New epochs see only the rescored population.
            pending = state.get("reprofile", [])
            if pending:
                batch = pending.pop(0)
                new, restart = batch["candidates"], batch["restart"]
                if not pending:
                    state.pop("reprofile")
            elif args.joint:
                new, restart = joint_candidates(
                    site, args.capacity, report["model"]["head_dim"], state, device, seed, args.width
                )
            elif args.transform:
                new, restart = propose_graphs(
                    site, report["model"]["head_dim"], state, device, seed, args.width
                )
            else:
                new, restart = propose(
                    program.graph,
                    costs,
                    blocks,
                    steps,
                    max_depth(program),
                    device,
                    state,
                    seed,
                    args.width,
                )
            if not new:
                raise ValueError("No unseen legal layouts in sampled population")
            parents = specialists(state["history"])
            replay = {k: state["candidates"][k] for k in parents[:2]}
            print(
                "Round",
                epoch,
                "domain",
                i,
                "restart",
                restart,
                "new",
                [(k, v["origin"]) for k, v in new.items()],
                flush=True,
            )
            rows = trials(
                control,
                site,
                {**replay, **new},
                report,
                prefix,
                site["lengths"],
                args.repeats,
                seed,
                args.jobs,
            )
            for v in new.values():
                if args.joint:
                    v["model"] = joint_cost(program, v["schedule"], device, v["compiled"])
                    continue
                if args.transform:
                    program = program_for(site, args.capacity, report["model"]["head_dim"], v["schedule"])
                    costs = contracts(program)
                    blocks, steps = [program.blocks, 32], [min(5, program.steps), 1]
                plans = predict(
                    program.graph,
                    access_costs(costs, v["schedule"]),
                    v["schedule"],
                    blocks,
                    steps,
                    device,
                    v["compiled"],
                )
                v["model"] = [{k: a for k, a in plan.items() if k != "timeline"} for plan in plans]
            state["candidates"].update(new)
            state["history"].append(
                dict(
                    seed=seed,
                    round=epoch,
                    restart=restart,
                    new=list(new),
                    parents=parents,
                    measurements=rows,
                )
            )
            state["history"][-1]["score"] = progress(state["history"])
            save(args.output, report)
            gc.collect()
    for i, (site, state) in enumerate(zip(sites, report["sites"], strict=True)):
        if state.get("finals", {}).get("rounds") == target:
            continue
        leaders = specialists(state["history"])
        seed = args.seed + target * 100 + 50 + i
        print("Remeasuring specialists", i, leaders, flush=True)
        rows = trials(
            control,
            site,
            {k: state["candidates"][k] for k in leaders},
            report,
            prefix,
            site["lengths"],
            args.confirm,
            seed,
            args.jobs,
        )
        state["finals"] = dict(seed=seed, rounds=target, measurements=rows)
        save(args.output, report)
        gc.collect()


def segments(site, state, penalty=0.004, margin=0.001):
    """Shortest path over the observed length axis with a cost for each switch.

    Choosing the control incurs no uncertainty penalty. Charge a switch
    only when the chosen physical mapping changes, including a return to
    a prior mapping. A large single-length regression is never averaged out.
    """
    final = state["finals"]
    if final["rounds"] != len(state["history"]):
        raise ValueError("Remeasure the population before dispatch")
    finals = {int(n): v for n, v in final["measurements"].items()}
    prior = scores(state["history"])
    costs = {}
    for n in sorted(finals):
        row = finals[n]["median_ms"]
        costs[n] = {}
        for name, time in row.items():
            ratio = time / row["incumbent"]
            if name in state.get("excluded", {}).get(str(n), []):
                continue
            if name != "incumbent" and (ratio > 1.003 or not qualified(finals[n], name)):
                continue
            costs[n][name] = 0.75 * ratio + 0.25 * prior[n].get(name, ratio) + margin * (name != "incumbent")
    return shortest_path(costs, site["left"], penalty)


def dispatch(base, sites, states, decisions):
    """Intersect new length intervals with the old control's dispatch."""
    regions = []
    arm_at = {}
    for site, state, ranges in zip(sites, states, decisions, strict=True):
        for i, (left, name) in enumerate(ranges):
            right = site["right"] if i + 1 == len(ranges) else ranges[i + 1][0]
            if name == "incumbent":
                old = base["regions"]
                for j, (start, layout) in enumerate(old):
                    stop = old[j + 1][0] - 1 if j + 1 < len(old) else right
                    if max(left, start - 1) >= min(right, stop):
                        continue
                    first = max(left + 1, start)
                    regions.append([first, layout])
                    original = base.get("region_mappings", {}).get(str(start))
                    if original:
                        arm_at[str(first)] = original
            else:
                regions.append([left + 1, site["region"]["name"]])
                arm_at[str(left + 1)] = state["candidates"][name]["schedule"]
    return dict(base, regions=regions, region_mappings=arm_at)


def validation_lengths(sites, decision, capacity, steps):
    points = {n for s in sites for n in s["lengths"]}
    points.update(
        (a + b) // 2 for s in sites for a, b in zip(s["lengths"][:-1], s["lengths"][1:], strict=True)
    )
    for choices in decision:
        for n, _ in choices:
            points.add(n - steps // 2)
    return sorted({min(capacity - steps, n) for n in points if n >= 1})


def compare(trials, challenger, baseline):
    return {
        n: statistics.median(
            trial[n]["median_ms"][challenger] / trial[n]["median_ms"][baseline] for trial in trials
        )
        for n in trials[0]
    }


def feedback(control, report, site, state, args):
    """Turn failed validations into training cases for the next dispatch.

    Retest runners-up on the same causal prefixes. A numerical miss removes
    that arithmetic from the nearest measured interval. New prompts still
    have to approve the complete dispatch with the original thresholds.
    """
    failed = [v for v in report.get("previous", []) if not safe(v["accuracy"]["candidate"])]
    if not failed:
        return
    board = scores(state["history"])

    def benefit(k):
        return sum(max(0.0, 1.0 - row.get(k, 1.0)) for row in board.values())

    candidates = {}
    tried = set()
    for k in sorted(state["candidates"], key=benefit, reverse=True):
        v = state["candidates"][k]
        spec = digest(v["schedule"]["reduction"])
        if spec in tried:
            continue
        candidates[k] = v
        tried.add(spec)
        if len(candidates) == 4:
            break
    if not state["finals"].get("feedback"):
        state.setdefault("remeasurements", []).append(state["finals"])
    evidence = state.setdefault("feedback", [])
    lengths = site["lengths"]
    excluded = state.setdefault("excluded", {})
    for old in failed:
        failed_stats = old["accuracy"]["candidate"]
        check_ids = failed_stats["top1_equal"] < 0.99 * failed_stats["steps"]
        for seed, trial in zip(old["validation_seeds"], old["holdouts"], strict=True):
            tested = {k for batch in evidence if batch["seed"] == seed for k in batch["arms"]}
            arms = {k: v for k, v in candidates.items() if k not in tested}
            if not arms:
                continue
            points = sorted(int(n) for n in trial if int(n) <= args.capacity - args.steps)
            prefix = Prefix(control, [*points, args.capacity - 1], args.steps, seed)
            print("Retest rejected prompt", seed, list(arms), flush=True)
            rows = trials(control, site, arms, report, prefix, points, 3, seed, args.jobs, forced=True)
            evidence.append(dict(seed=seed, arms=list(arms), measurements=rows))
            for n, row in rows.items():
                bucket = str(min(lengths, key=lambda j: (abs(n - j), -j)))
                for k in arms:
                    a = row["forced"][k]
                    if (
                        not qualified(row, k)
                        or a["max_logits"] >= 0.025
                        or a["max_kv"] >= 0.1
                        or (check_ids and a["top1_equal"] != a["steps"])
                    ):
                        if k not in excluded.setdefault(bucket, []):
                            excluded[bucket].append(k)
            save(args.output, report)
    finalists = {}
    for n in lengths:
        rows = [b["measurements"].get(n, b["measurements"].get(str(n))) for b in evidence]
        values = {k: [] for k in ["incumbent", *candidates]}
        for row in rows:
            for k in values:
                if k in row["samples"]:
                    values[k].extend(row["samples"][k])
        finalists[n] = dict(
            median_ms={k: statistics.median(v) for k, v in values.items()},
            **{
                f: {k: max(r[f][k] for r in rows if k in r[f]) for k in values}
                for f in ("relative_mae", "attention_mae")
            },
        )
    state["finals"] = dict(rounds=len(state["history"]), measurements=finalists, feedback=True)


def decision(holdouts, sites, lengths, base, candidate, champion):
    """Keep the validated winner on a tie or a small, unconfirmed gain."""
    ratios = compare(holdouts, "candidate", "incumbent")
    fields = dict(ratios=ratios)
    arms = next(iter(holdouts[0].values()))["median_ms"]
    if "deployed" in arms:
        fields["deployed_ratios"] = compare(holdouts, "candidate", "deployed")

    # Only multi-step measurements enter the gate. Include transitions in
    # the regression guard and weight each search point once in the mean.
    targets = [n for s in sites for n in s["lengths"]]

    def stats(values):
        return statistics.mean(values[n] for n in targets), max(values[n] for n in lengths)

    objective, worst = stats(ratios)
    win = objective < 0.998 and worst <= 1.01
    if champion != base and champion != candidate:
        fields["champion_ratios"] = compare(holdouts, "candidate", "champion")
        average, peak = stats(fields["champion_ratios"])
        win = win and average < 0.998 and peak <= 1.01
    if "forced" in next(iter(holdouts[0].values())):
        a = accuracy(holdouts, "candidate")
        win = win and safe(a)
    fallback = "champion" if champion != base else "incumbent"
    fields["selection"] = dict(
        winner="candidate" if win else fallback,
        policy=candidate if win else champion,
        objective=objective,
        worst=worst,
    )
    return fields


def scope_search(control, report, args):
    """Protect a prefix of the model when early rounding errors amplify."""
    indices = [i for i, p in enumerate(report.get("previous", [])) if "scope" not in p]
    if not indices:
        raise ValueError("Layer search needs a completed dispatch comparison")
    source = min(indices, key=lambda i: report["previous"][i]["selection"]["objective"])
    old = report["previous"][source]
    depth = report["model"]["layers"]
    cuts = [depth * k // 8 for k in (1, 2, 3, 4, 5, 6)]
    sessions = {"incumbent": control}
    for count in cuts:
        sessions[str(count)] = variant(control, scoped_policy(report, source, count))
    samples = []
    lengths = report["search"][0]["lengths"]
    for seed, trial in zip(old["validation_seeds"], old["holdouts"], strict=True):
        # Include the previously observed worst case as well as the timing grid.
        bad = [
            int(n)
            for n, r in trial.items()
            if int(n) <= args.capacity - args.steps
            and (
                r["forced"]["candidate"]["max_logits"] >= 0.0125
                or r["forced"]["candidate"]["top1_equal"] != args.steps
            )
        ]
        points = sorted(set(lengths + bad))
        prefix = Prefix(control, [*points, args.capacity - 1], args.steps, seed)
        rows = measure(sessions, points, args.steps, args.repeats, seed, prefix=prefix, check_cache=True)
        samples.append(rows)
        print("Layer cuts", {k: accuracy(samples, k) for k in sessions}, flush=True)
    layers = scope_choice(samples, lengths)
    report["scope"] = dict(source=source, layers=layers, samples=samples)
    print("Preserving original order in first", layers, "layers", flush=True)
    return old["decisions"], scoped_policy(report, source, layers)


def validate(control, report, sites, args, target):
    base = report["control"]
    if args.scope_regions:
        index = next(
            (
                i
                for i in reversed(range(len(report.get("previous", []))))
                if "samples" in report["previous"][i].get("scope", {})
            ),
            None,
        )
        if index is None:
            raise ValueError("First run --scope-layers on this search")
        scope = report["scope"] = scope_regions(report, index)
        decisions = report["previous"][scope["source"]]["decisions"]
        candidate = scoped_policy(report, scope["source"], scope["layers"])
        print("Layer cuts by active length", scope["layers"], flush=True)
    elif args.scope_layers:
        decisions, candidate = scope_search(control, report, args)
    else:
        if args.transform:
            feedback(control, report, sites[0], report["sites"][0], args)
        if args.joint:
            learn_regressions(report, sites)
        decisions = [segments(site, state) for site, state in zip(sites, report["sites"], strict=True)]
        candidate = dispatch(base, sites, report["sites"], decisions)
    print("Dispatch", decisions, flush=True)
    report.update(decisions=decisions, candidate=candidate)
    sessions = {"incumbent": control, "candidate": variant(control, candidate)}
    champion = champion_policy(report)
    if champion != base and champion != candidate:
        sessions["champion"] = variant(control, champion)
    if report["model"]["head_dim"] == 64 and not (args.transform or args.joint):
        # The previous experimental best also changes a projection. Keep
        # the deployed auto policy in the comparison as an independent arm.
        deployed = load_policy(RESULTS / "inst-frontiers-1b-h100.json.gz", report["model"])
        sessions["deployed"] = model_sessions(control.model, args.capacity, deployed)
    lengths = validation_lengths(sites, decisions, args.capacity, args.steps)
    for p in (base, candidate, champion):
        for first, _ in p["regions"][1:]:
            start = first - 1 - args.steps // 2
            if 0 < start <= args.capacity - args.steps:
                lengths.append(start)
    lengths = sorted(set(lengths))
    holdouts = []
    seeds = []
    end = args.capacity - 1
    for j in range(args.trials):
        seed = args.seed + 1000000 + target * 100 + j + len(report.get("previous", [])) * 10000000
        seeds.append(seed)
        prefix = Prefix(control, [*lengths, end], args.steps, seed)
        print("Validation", j, flush=True)
        rows = measure(
            sessions,
            lengths,
            args.steps,
            args.confirm,
            seed,
            exact=not args.transform,
            prefix=prefix,
            check_cache=True,
        )
        if end not in rows:
            rows.update(
                measure(
                    sessions,
                    [end],
                    1,
                    args.confirm,
                    seed + 50000,
                    exact=not args.transform,
                    prefix=prefix,
                    check_cache=True,
                )
            )
        holdouts.append(rows)
        report.update(holdouts=holdouts, validation_seeds=seeds)
        save(args.output, report)
    report.update(**decision(holdouts, sites, lengths, base, candidate, champion))
    report["exact"] = True
    if args.transform:
        report["accuracy"] = {k: accuracy(holdouts, k) for k in sessions}
        winner = report["selection"]["winner"]
        report["exact"] = report["accuracy"][winner if winner in sessions else "candidate"]["bitwise"]
        print("Accuracy", report["accuracy"], flush=True)
    objective, worst = report["selection"]["objective"], report["selection"]["worst"]
    print(
        "Selection",
        report["selection"]["winner"],
        "ratio",
        objective,
        "worst",
        worst,
        flush=True,
    )
    save(args.output, report)


def advance(report):
    """Archive completed validation, leaving placements and timing history intact."""
    keys = (
        "selection",
        "holdouts",
        "decisions",
        "candidate",
        "ratios",
        "exact",
        "validation_seeds",
        "accuracy",
        "deployed_ratios",
        "champion_ratios",
        "long_replay",
        "scope",
        "fp64",
        "exploratory_replay",
    )
    previous = {k: report.pop(k) for k in keys if k in report}
    if "selection" in previous:
        previous["rounds"] = [len(s["history"]) for s in report["sites"]]
        report.setdefault("previous", []).append(previous)


def checkpoints(counts, end, interval):
    """Finish a partially measured round before advancing the next window."""
    if interval:
        yield from range((min(counts) // interval + 1) * interval, end, interval)
    yield end


@torch.inference_mode()
def run(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        attn_implementation="sdpa",
    ).eval()
    shape = model_shape(model.config.to_dict())
    base = reference(shape, args.transform or args.joint)
    props = torch.cuda.get_device_properties(0)
    dev = Device(sms=props.multi_processor_count, shared=props.shared_memory_per_multiprocessor)
    sites = domains(
        shape, args.capacity, base, points(args.capacity, args.steps), args.steps, args.transform, args.joint
    )
    config = dict(
        checkpoint=args.model.name,
        model=shape,
        device=asdict(dev),
        gpu=props.name,
        control=base,
        capacity=args.capacity,
        seed=args.seed,
        steps=args.steps,
        catalog=CATALOG,
        search=[
            dict(
                left=s["left"],
                right=s["right"],
                geometry=list(s["dims"]),
                lengths=s["lengths"],
            )
            for s in sites
        ],
    )
    if args.joint:
        config["joint"] = True
    if args.transform:
        config["transform"] = True
    if args.resume:
        report = read(args.output)
        if args.replay_feedback:
            replay = read(args.replay_feedback)
            if (
                "sweep" not in report.get("scope", {})
                or replay["policy"] != digest(report["candidate"])
                or replay["steps"] <= args.steps
                or replay["accuracy"] != accuracy([replay["measurements"]], "selected")
            ):
                raise ValueError("Expected a longer replay of the latest layer-region candidate")
            report["long_replay"] = replay
        counts = [len(s["history"]) for s in report["sites"]]
        if args.extend:
            args.rounds = max(counts) + args.extend
        elif args.rounds is None:
            args.rounds = max(max(counts), report.get("budget", {}).get("rounds", 0))
        if args.validate_only and any(n != args.rounds for n in counts):
            raise ValueError("Complete all requested rounds before validation")
        if (
            bool(report.get("joint")) != args.joint
            or bool(report.get("transform")) != args.transform
            or any(report.get(k) != v for k, v in config.items())
        ):
            raise ValueError("Checkpoint has incompatible settings")
        if any(len(s["history"]) > args.rounds for s in report["sites"]):
            raise ValueError("Use the same or a larger total round budget")
    else:
        report = dict(**config, sites=[dict(candidates={}, history=[]) for _ in sites])
        if args.reprofile:
            source = read(args.reprofile)
            for k in ("model", "search", "capacity", "steps", "transform", "joint"):
                if source.get(k) != report.get(k):
                    raise ValueError("Incompatible reprofile input")
            report["reprofile_source"] = digest(source)
            for old, site in zip(source["sites"], report["sites"], strict=True):
                site["reprofile"] = [
                    dict(
                        restart=epoch["restart"],
                        candidates={
                            k: {
                                key: v
                                for key, v in old["candidates"][k].items()
                                if key in ("schedule", "origin", "recipe", "instructions")
                            }
                            for k in epoch["new"]
                        },
                    )
                    for epoch in old["history"]
                ]
            complete = max(len(s["reprofile"]) for s in report["sites"])
            if args.rounds is not None and args.rounds < complete:
                raise ValueError("Budget must cover the saved population")
            args.rounds = args.rounds or complete
        args.rounds = args.rounds or 4
    report["budget"] = {k: getattr(args, k) for k in ("rounds", "width", "repeats", "confirm", "trials")}
    control = model_sessions(model, args.capacity, base)
    counts = [len(s["history"]) for s in report["sites"]]
    for target in checkpoints(counts, args.rounds, args.validate_every):
        advance(report)
        if not args.validate_only:
            evolve(control, report, sites, args, target)
        if not args.search_only:
            validate(control, report, sites, args, target)
        gc.collect()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--capacity", type=int, default=131072)
    p.add_argument("--steps", type=int, default=4)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument(
        "--rounds",
        type=int,
        help="Total epochs including a resumed checkpoint (default 4)",
    )
    budget.add_argument("--extend", type=int, help="Add epochs to a resumed population")
    p.add_argument(
        "--reprofile",
        type=Path,
        help="Warm start from schedules alone, discarding all old timings",
    )
    p.add_argument("--width", type=int, default=5)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--seed", type=int, default=62470)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--confirm", type=int, default=11)
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--joint", action="store_true", help="Joint warp, CTA and launch placement preserving arithmetic"
    )
    p.add_argument(
        "--transform", action="store_true", help="Rewrite reduction graphs and profile new placements"
    )
    p.add_argument(
        "--replay-feedback", type=Path, help="Incorporate a longer replay of the last region proposal"
    )
    layer_mode = p.add_mutually_exclusive_group()
    layer_mode.add_argument("--scope-regions", action="store_true", help="Use saved layer profiles by length")
    layer_mode.add_argument(
        "--scope-layers",
        action="store_true",
        help="Profile restricted applications of a saved transformation",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--search-only", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    p.add_argument(
        "--validate-every",
        type=int,
        help="Challenge the validated champion every K epochs",
    )
    args = p.parse_args()
    if args.validate_every is not None and (
        args.validate_every < 1 or args.validate_only or args.search_only
    ):
        p.error("--validate-every needs a positive interval and both search and validation")
    if (
        min(args.trials, args.steps, args.jobs, args.repeats, args.confirm) < 1
        or any(v is not None and v < 1 for v in (args.rounds, args.extend))
        or args.width < 2
        or args.capacity <= args.steps
    ):
        p.error("Positive budgets, capacity above steps and a population of at least two required")
    if args.extend and (not args.resume or args.validate_only):
        p.error("--extend needs --resume and an active search")
    if args.reprofile and args.resume:
        p.error("Reprofile into a new report or resume an existing one")
    if args.joint and args.transform:
        p.error("Use --joint for fixed association or --transform to explore reassociation")
    if args.replay_feedback and not args.scope_regions:
        p.error("Long replay feedback needs --scope-regions")
    if (args.scope_layers or args.scope_regions) and not (args.transform and args.validate_only):
        p.error("Layer search needs --transform --resume --validate-only")
    if args.validate_only and not args.resume:
        p.error("Validation needs --resume")
    if args.output.exists() and not args.resume:
        p.error("Choose a new path or resume the checkpoint")
    run(args)


if __name__ == "__main__":
    main()
