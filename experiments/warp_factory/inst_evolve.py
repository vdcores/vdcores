"""Observe a live warp-instruction schedule, recompile alternatives and confirm measured gains."""

import argparse
import fcntl
import gzip
import hashlib
import json
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from inst_feedback import select, signature
from inst_ir import llama_program
from inst_tune import patch_schedule, profile, read_json

HERE = Path(__file__).resolve().parent
CATALOG = HERE / "inst-approaches.json"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)
    tmp.replace(path)


def movement_profile(plan, resources):
    """Describe the compiled load placements alongside measured role timings."""
    placements = {}
    for macro in plan["macros"]:
        if "insts" not in macro:  # Older timing summaries omit physical placement.
            continue
        boundaries = [
            dict(action=i["op"], event=key, **i[key])
            for i in macro["insts"] for key in ("order_wait", "order_arrive") if key in i
        ]
        if macro["kind"].startswith("attn") and boundaries:
            record = dict(role=macro["kind"], warp_order=boundaries)
            placements.setdefault(digest(record), dict(record, macro_ids=[]))["macro_ids"].append(macro["id"])
        if macro["kind"] != "dense":
            continue
        a = macro["attrs"]
        ops = macro["insts"]
        acquire = next((j for j, op in enumerate(ops) if op["op"] == "pdl.acquire"), 0)
        moves = {}
        for pos, inst in enumerate(ops):
            op = inst["op"]
            if op.startswith(("load.", "packet.", "preload.", "weight.", "activation.", "wgmma.",
                              "mma.", "warpgroup.", "pdl.", "successor.", "copy.")):
                moves.setdefault(op, {"execution": inst.get("execution"), "before_acquire": pos < acquire})
        record = dict(role=a["role"], atom=a.get("atom", "mma"), k_partitions=a["splits"],
                      tiles_per_cta=4 if a.get("atom") == "wgmma_rs" else a.get("tiles_per_cta", 1),
                      actions=moves, resources=resources.get(str(macro["id"]), {}))
        if boundaries:
            record["warp_order"] = boundaries
        if a.get("packet_order"):
            record["packet_admission"] = next(i["admission"] for i in ops if "admission" in i)
        if record["atom"] == "wgmma_rs":
            record.update(packet_stripes=a["warps"], compute_groups=a.get("compute_groups", a["warps"]))
        if a.get("a_prefill"):
            groups = record.get("compute_groups", a["warps"])
            record.update(prefill_at=a.get("a_prefill_at", "entry"),
                          prefill_bytes_per_cta=1536 * groups * record["tiles_per_cta"] * a["a_prefill"])
        elif a.get("preload_warps"):
            record.update(prefill_at=a.get("a_prefill_at", "entry"),
                          prefill_bytes_per_cta=1536 * a["preload_warps"])
        elif "load.weight.prefetch" in moves:
            record.update(prefetch=a.get("prefetch", "l2"), prefill_at=a.get("a_prefill_at", "entry"))
        entry = placements.setdefault(digest(record), dict(record, macro_ids=[]))
        entry["macro_ids"].append(macro["id"])
    return list(placements.values())


def observation(report, plan, trace):
    """Attribute each busy interval once, equally among the concurrently running kernels."""
    events = defaultdict(Counter)
    for line in trace.splitlines():
        a, b, _, _, _, label, _ = line.split("\t")
        role = label.split("/", 1)[1]
        events[int(a)][role] += 1
        events[int(b)][role] -= 1
    active = Counter()
    attributed, exclusive = Counter(), Counter()
    previous = min(events)
    for timestamp, changes in sorted(events.items()):
        us = (timestamp - previous) / 1000
        n = active.total()
        if n:
            for role, count in active.items():
                attributed[role] += us * count / n
            if n == 1:
                exclusive.update({next(iter(active)): us})
        active.update(changes)
        active = +active
        previous = timestamp
    timeline = report["timeline"]
    if abs(sum(attributed.values()) - timeline["busy_us"]) > 0.01:
        raise ValueError(
            "CUPTI interval accounting differs from measured GPU busy time"
        )
    geometry = {}
    for m in plan["macros"]:
        if m["kind"] == "dense":
            a = m["attrs"]
            geometry[a["role"]] = f"{a['rows']}x{a['cols']}"
    edges = timeline["pdl_edges"]
    pairs = defaultdict(list)
    for e in edges:
        source, target = (plan["macros"][e[k]] for k in ("source", "target"))

        def role(m):
            return m["kind"] + (
                "/" + m["attrs"]["role"] if m["kind"] == "dense" else ""
            )

        pairs[role(source) + " -> " + role(target)].append(e["overlap_us"])
    overlap_by_connection = {
        pair: dict(
            count=len(samples),
            overlapping=sum(x > 0 for x in samples),
            median_overlap_us=statistics.median(samples),
        )
        for pair, samples in pairs.items()
    }
    sites = []
    for macro in plan["macros"]:
        if "tile_site" in macro:
            site = macro["tile_site"]
            role = macro["kind"]
            sites.append(dict(key=site["key"], role=role, loop=site["loop"],
                              current=macro["tile_loops"][0]["plan"]["choice"] if "tile_loops" in macro else None,
                              profile=dict(tiles_per_cta=site["tiles_per_cta"],
                                           exclusive_fraction=exclusive[role]/max(attributed[role], 1e-9))))
    return dict(
        tile_loops=sites,
        geometry=geometry,
        warp_placements=movement_profile(plan, report.get("dense_resources", {})),
        attributed_us=dict(attributed),
        exclusive_us=dict(exclusive),
        span_us=timeline["span_us"],
        busy_us=timeline["busy_us"],
        idle_us=timeline["idle_us"],
        overlap_us=timeline["concurrent_kernel_us"],
        pdl_edges=len(edges),
        passed=report.get("passed", True),
        overlap_by_connection=overlap_by_connection,
        overlapping_pdl_edges=sum(e["overlap_us"] > 0 for e in edges),
        macro_count=report["macro_count"],
        instruction_count=report["instruction_count"],
        plan_sha256=report["plan_sha256"],
        program_sha256=plan["program_sha256"],
    )


def bind_shapes(patch, geometry):
    if not isinstance(patch, dict):
        return patch
    return {
        geometry[key[1:]] if key.startswith("$") else key: bind_shapes(value, geometry)
        for key, value in patch.items()
    }


def propose(catalog, observed, incumbent, history, width):
    # Explore every applicable family before revisiting one. Within that budget
    # prioritize total measured time attributable to the affected instruction roles.
    visits = Counter(
        trial["family"] for step in history for trial in step["trials"].values()
    )
    tried = {
        trial["schedule_sha"] for step in history for trial in step["trials"].values()
    }
    variants = Counter(name for step in history for name in step["trials"])
    tried.add(digest(incumbent))
    ranked = []
    from inst_composition import proposals as placement_proposals
    for group in [*catalog, *placement_proposals(observed, width, len(history))]:
        us = sum(observed["attributed_us"].get(k, 0) for k in group["roles"])
        if us:
            ranked.append((visits[group["id"]], -us, group))
    proposals, trials = {"incumbent": incumbent}, {}
    while len(trials) < width and ranked:
        ranked.sort(key=lambda item: (item[0], item[1], item[2]["id"]))
        count, neg_us, group = ranked.pop(0)
        ordered = sorted(
            group["variants"], key=lambda v: variants[group["id"] + "/" + v]
        )
        for variant in ordered:
            try:
                patch = bind_shapes(group["variants"][variant], observed["geometry"])
            except KeyError:
                continue
            candidate = patch_schedule(incumbent, patch)
            key = digest(candidate)
            if key in tried:
                continue
            name = group["id"] + "/" + variant
            proposals[name] = candidate
            trials[name] = dict(
                family=group["id"],
                signal=group["signal"],
                approach=group["approach"],
                tradeoff=group["tradeoff"],
                affected_us=-neg_us,
                patch=patch,
                schedule_sha=key,
            )
            tried.add(key)
            ranked.append((count + 1, neg_us, group))
            break
    return proposals, trials


def evaluate(report, gain_us):
    """Use paired replay differences. Lower bound is a one-sided bootstrap median percentile."""
    control = report["cases"]["incumbent"]
    if not control["passed"]:
        raise ValueError("Incumbent failed numerical qualification")
    scores = {}
    for name, case in report["cases"].items():
        if name == "incumbent":
            continue
        if not case["passed"]:
            scores[name] = dict(
                qualified=False, reason=case.get("rejected", "numerical check failed")
            )
            continue
        if (
            case.get("execution_sha256")
            and case["execution_sha256"] == control["execution_sha256"]
        ):
            scores[name] = dict(
                qualified=False,
                reason="Same emitted macro instructions and connections",
                median_ms=case["median_ms"],
                macros=case["macros"],
            )
            continue
        deltas = [
            1000 * (a - b)
            for a, b in zip(control["samples_ms"], case["samples_ms"], strict=True)
        ]
        rng = random.Random(report["order_seed"])
        lower = sorted(
            statistics.median(rng.choices(deltas, k=len(deltas))) for _ in range(1500)
        )[74]
        gain = statistics.median(deltas)
        scores[name] = dict(
            median_ms=case["median_ms"],
            gain_us=gain,
            lower95_us=lower,
            qualified=gain >= gain_us and lower > 0,
            macros=case["macros"],
            pdl_edges=case["graph_edges"]["pdl"],
            plan_sha256=case["plan_sha256"],
        )
    return scores


def run_stage(script, arguments, path, *, accept_failed_reference=False):
    if path.exists():  # Only atomically published successful stages are resumable.
        return read_json(path)
    tmp = path.with_name("pending-" + path.name)
    tmp.unlink(missing_ok=True)
    with path.with_name(path.name + ".log").open("w") as log:
        result = subprocess.run(
            [
                sys.executable,
                str(HERE / script),
                *map(str, arguments),
                "--output",
                str(tmp),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode and not (
        accept_failed_reference and result.returncode == 1 and tmp.exists()
    ):
        raise RuntimeError(
            f"{script} exited with code {result.returncode}. See {log.name}"
        )
    report = read_json(tmp)
    if result.returncode and not (
        len(report) == 1 and report[0].get("passed") is False
    ):
        raise RuntimeError(f"Incomplete reference check. See {log.name}")
    tmp.replace(path)
    return report


def bench(args, directory, selected, ir, sm, seed, *, accept_failed_reference=False):
    directory.mkdir(parents=True, exist_ok=True)
    schedule = directory / "schedule.json"
    save(schedule, profile(ir, selected, sm))
    report = run_stage(
        "inst_bench.py",
        [
            "--model",
            args.model,
            "--batches",
            args.batch,
            "--context",
            args.context,
            "--schedule-profile",
            schedule,
            "--trace-dir",
            directory,
            "--plans",
            directory,
            "--prefix-cache-dir",
            args.prefix_cache_dir,
            "--full-reference",
            "--fixture-seed",
            seed,
            "--repeats",
            3,
            "--warmup",
            2,
        ],
        directory / "observe.json",
        accept_failed_reference=accept_failed_reference,
    )[0]
    plan = read_json(directory / f"{args.model.name}-{args.batch}.json")
    return observation(
        report, plan, (directory / f"{args.model.name}-B{args.batch}.tsv").read_text()
    )


def measure(args, directory, stage, proposals, seed, order, rounds):
    schedule = directory / (stage + "-proposals.json")
    save(schedule, proposals)
    return run_stage(
        "inst_tune.py",
        [
            "--model",
            args.model,
            "--batch",
            args.batch,
            "--context",
            args.context,
            "--prefix-cache-dir",
            args.prefix_cache_dir,
            "--proposals",
            schedule,
            "--rounds",
            rounds,
            "--warmup",
            args.warmup,
            "--order-seed",
            order,
            "--fixture-seed",
            seed,
        ],
        directory / (stage + ".json.gz"),
    )


def source_fingerprint():
    files = [
        p for p in HERE.rglob("*") if p.is_file() and p.suffix in (".py", ".cu", ".cuh")
    ]
    calibrations = sorted((HERE / "results").glob("inst-dense-costs-*-h100.json.gz"))
    calibrations += sorted((HERE / "results").glob("inst-dense-wide-*-h100.json.gz"))
    return digest(
        {
            str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files) + calibrations
        }
    )


def register(catalog, groups):
    for group in groups:
        key = group["id"]
        if key in catalog and catalog[key] != group:
            raise ValueError(f"Use a new approach ID for a changed strategy: {key}")
        if (
            not group["roles"]
            or not group["variants"]
            or not all(
                isinstance(group[field], str) and group[field]
                for field in ("id", "signal", "approach", "tradeoff")
            )
        ):
            raise ValueError(f"Incomplete proposal family {key}")
        catalog[key] = group


def call_proposer(args, directory, state, observed, ir):
    path = directory / "suggestions.json"
    if not path.exists():
        program = args.run_dir / "program.json"
        if not program.exists():
            save(program, ir)
        request = directory / "proposer-input.json"
        save(
            request,
            dict(
                observation=observed,
                incumbent=state["selected"],
                history=state["iterations"],
                catalog=state["catalog"],
                program=str(program.resolve()),
                plan=str(
                    (directory / f"{args.model.name}-{args.batch}.json").resolve()
                ),
                trace=str(
                    (directory / f"{args.model.name}-B{args.batch}.tsv").resolve()
                ),
            ),
        )
        with (directory / "proposer.log").open("w") as log:
            result = subprocess.run(
                [str(args.proposer.resolve()), str(request.resolve())],
                stdout=subprocess.PIPE,
                stderr=log,
                check=True,
                text=True,
            )
        groups = json.loads(result.stdout)
        register(dict(state["catalog"]), groups)
        save(path, groups)
    register(state["catalog"], read_json(path))


def evolve(args):
    import torch

    gpu = torch.cuda.get_device_properties(0)
    sm = gpu.major * 10 + gpu.minor
    ir = llama_program(read_json(args.model / "config.json"), args.batch, args.context)
    catalog = [g for file in [args.base_catalog, *args.catalog] for g in read_json(file)]
    if len({g["id"] for g in catalog}) != len(catalog):
        raise ValueError("Approach IDs must be unique across catalogs")
    path = args.run_dir / "history.json"
    state = read_json(path) if path.exists() else {}
    # Pin the initial profile at creation so installing a winner cannot change a resumed run.
    initial = (
        select(ir, args.start_profile, sm)
        if args.start_profile or not state
        else state["initial"]
    )
    config = dict(
        model=str(args.model.resolve()),
        signature=signature(ir),
        sm=sm,
        gpu=gpu.name,
        memory_bytes=gpu.total_memory,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        seed=args.seed,
        order_seed=args.order_seed,
        screen=args.screen,
        confirm=args.confirm,
        holdout=args.holdout,
        warmup=args.warmup,
        minimum_gain_us=args.minimum_gain_us,
        width=args.width,
        source=source_fingerprint(),
        initial_sha=digest(initial),
        proposer_sha=hashlib.sha256(args.proposer.read_bytes()).hexdigest()
        if args.proposer
        else None,
    )
    if state and state["config"] != config:
        raise ValueError(
            "Run configuration or compiler changed. Start a new run directory."
        )
    if not state:
        state = dict(
            config=config, initial=initial, selected=initial, iterations=[], catalog={}
        )
    if str(gpu.uuid) not in state.setdefault("devices", []):
        state["devices"].append(str(gpu.uuid))
    register(state["catalog"], catalog)
    save(path, state)
    for index in range(len(state["iterations"]), args.iterations):
        directory = args.run_dir / f"round-{index + 1:03}"
        seed, order = args.seed + 2 * index, args.order_seed + 2 * index
        selected = state["selected"]
        observed = bench(args, directory, selected, ir, sm, seed)
        if args.proposer:
            call_proposer(args, directory, state, observed, ir)
            save(path, state)
        context = directory / "context.json"
        if context.exists():
            pending = read_json(context)
            proposals, trials = pending["proposals"], pending["trials"]
        else:
            proposals, trials = propose(
                list(state["catalog"].values()),
                observed,
                selected,
                state["iterations"],
                args.width,
            )
            save(
                context,
                dict(
                    observation=observed,
                    incumbent=selected,
                    trials=trials,
                    proposals=proposals,
                ),
            )
        if not trials:
            break
        print(
            f"Round {index + 1} observed {observed['macro_count']} nodes. Screening {list(trials)}.",
            flush=True,
        )
        report = measure(args, directory, "screen", proposals, seed, order, args.screen)
        scores = evaluate(report, args.minimum_gain_us)
        eligible = [name for name, score in scores.items() if score["qualified"]]
        winner = max(eligible, key=lambda n: scores[n]["gain_us"]) if eligible else None
        confirm = {}
        if winner:
            report2 = measure(
                args,
                directory,
                "confirm",
                {n: proposals[n] for n in ("incumbent", winner)},
                seed + 1,
                order + 1,
                args.confirm,
            )
            confirm = evaluate(report2, args.minimum_gain_us)
            if confirm[winner]["qualified"]:
                state["selected"] = proposals[winner]
        promoted = winner if winner and confirm[winner]["qualified"] else None
        state["iterations"].append(
            dict(
                round=index + 1,
                observation=observed,
                trials=trials,
                screen=scores,
                confirm=confirm,
                promoted=promoted,
                incumbent_ms=report["cases"]["incumbent"]["median_ms"],
            )
        )
        save(path, state)
        print(f"Round {index + 1} confirmed {promoted}.", flush=True)
    previous = state.get("accepted", initial)
    if state.get("qualification") and state["selected"] == previous:
        save(args.run_dir / "profile.json", profile(ir, previous, sm))
        publish(args.run_dir, state)
        return
    comparison = digest([previous, state["selected"]])[:12]
    directory = args.run_dir / ("qualification-" + comparison)
    directory.mkdir(parents=True, exist_ok=True)
    checks = {}
    for holdout in range(2):
        # Keep held-out prompts and replay orders disjoint from all search rounds.
        seed = args.seed + 1000000 + holdout
        order = args.order_seed + 1000000 + holdout
        proposals = {"incumbent": previous, "selected": state["selected"]}
        report = measure(
            args, directory, f"holdout-{holdout}", proposals, seed, order, args.holdout
        )
        checks[str(holdout)] = dict(
            seed=seed,
            order_seed=order,
            control_ms=report["cases"]["incumbent"]["median_ms"],
            gpu_uuid=report["gpu_uuid"],
            **evaluate(report, args.minimum_gain_us)["selected"],
        )
    final = bench(
        args,
        directory,
        state["selected"],
        ir,
        sm,
        args.seed + 1000000,
        accept_failed_reference=True,
    )
    improved = final["passed"] and all(c["qualified"] for c in checks.values())
    accepted = state["selected"] if improved else previous
    state["qualification"] = dict(
        control=previous,
        tested=state["selected"],
        holdouts=checks,
        observed=final,
        confirmed_improvement=improved,
        accepted_sha=digest(accepted),
        directory=directory.name,
    )
    state["accepted"] = state["selected"] = accepted
    save(path, state)
    save(args.run_dir / "profile.json", profile(ir, accepted, sm))
    publish(args.run_dir, state)
    print(json.dumps(state["qualification"]["holdouts"], indent=2), flush=True)


def publish(directory, state):
    """Keep raw observations and correctness/timing samples with the decision ledger."""
    paths = [directory / f"round-{step['round']:03}" for step in state["iterations"]]
    paths.append(directory / state["qualification"]["directory"])
    stages = {}
    for folder in paths:
        stages[folder.name] = {
            file.name: read_json(file)
            for file in sorted(folder.glob("*.json.gz"))
            if not file.name.startswith("pending-")
        }
        stages[folder.name]["observation"] = read_json(folder / "observe.json")[0]
        stages[folder.name]["trace_tsv"] = next(folder.glob("*-B*.tsv")).read_text()
    save(
        directory / "evidence.json.gz",
        dict(
            history=state, stages=stages, profile=read_json(directory / "profile.json")
        ),
    )
    lines = [
        "# Warp schedule optimization",
        "",
        "| Round | Measured profile | Approach | Tradeoff | Screen ms | Confirmation |",
        "|---:|---|---|---|---:|---|",
    ]
    for step in state["iterations"]:
        for name, trial in step["trials"].items():
            score = step["screen"][name]
            signal = f"{trial['affected_us']:.1f} µs attributed to the affected roles. {trial['signal']}"
            result = score.get("reason", "")
            if name in step["confirm"]:
                confirmation = step["confirm"][name]
                result = (
                    "Selected" if step["promoted"] == name else "Retained incumbent"
                )
                if "gain_us" in confirmation:
                    result += f" ({confirmation['gain_us']:+.2f} µs paired gain)"
            timing = f"{score['median_ms']:.5f}" if "median_ms" in score else ""
            lines.append(
                f"| {step['round']} | {signal} | {name}. {trial['approach']} | {trial['tradeoff']} | {timing} | {result} |"
            )
    lines.extend(
        [
            "",
            "| Held-out seed | Control ms | Selected ms | Paired gain, µs | 95% lower bound, µs |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for c in state["qualification"]["holdouts"].values():
        lines.append(
            f"| {c['seed']} | {c.get('control_ms', c.get('initial_ms')):.5f} | {c.get('median_ms', float('nan')):.5f} | {c.get('gain_us', 0):+.2f} | {c.get('lower95_us', 0):+.2f} |"
        )
    lines.append("")
    path = directory / "report.md"
    tmp = directory / ".report.tmp"
    tmp.write_text("\n".join(lines))
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--prefix-cache-dir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--start-profile", type=Path)
    p.add_argument("--base-catalog", type=Path, default=CATALOG,
                   help="Proposal families to screen before adding any --catalog files")
    p.add_argument(
        "--proposer",
        type=Path,
        help="Executable receiving an observation JSON path and returning a JSON array of proposal families on stdout",
    )
    p.add_argument(
        "--catalog",
        type=Path,
        action="append",
        default=[],
        help="Additional data-only proposal families",
    )
    for name, default in (
        ("batch", 1),
        ("context", 256),
        ("iterations", 4),
        ("width", 5),
        ("screen", 17),
        ("confirm", 31),
        ("holdout", 61),
        ("warmup", 6),
        ("seed", 791),
        ("order-seed", 1949),
    ):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--minimum-gain-us", type=float, default=1.0)
    args = p.parse_args()
    if not 0 <= args.minimum_gain_us < float("inf"):
        p.error("Minimum gain must be finite and nonnegative")
    if (
        min(args.screen, args.confirm, args.holdout) < 5
        or min(args.iterations, args.width) < 1
        or args.warmup < 0
    ):
        p.error(
            "Expected positive search budgets, at least five timed rounds and nonnegative warmup"
        )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evolve(args)
