"""Retime a shortlist, then check the deployed policy on unseen causal prefixes."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import torch
from inst_evolve import digest, save
from inst_population import scores

from .donors import manifest
from .reference import verify
from .runtime import MAX_CONTEXT, Decoder, compile_graph, schedule_edges
from .tune import canonical, evaluate, ordered, read, screen
from .weights import load


def shortlist(search, limit=4):
    board = scores(search["history"])
    candidates = [k for k, p in search["arms"].items() if ordered(p)]
    if not candidates:
        raise ValueError("No reduction-preserving trial")
    rank = sorted(candidates, key=lambda k: mean(row[k] for row in board.values()))
    by_length = [min(candidates, key=row.get) for row in board.values()]
    keys = list(dict.fromkeys([rank[0], *by_length, *rank]))[:limit]
    return {k: search["arms"][k] for k in keys}


def select(rows, arms, penalty=0.01, limit=3):
    """Least normalized decode time, charging a penalty for additional cuts."""
    frontier = {}
    prev = 0
    for n, row in sorted((int(n), r) for n, r in rows.items()):
        times = row["median_ms"]
        new = {}
        for k, t in times.items():
            if k in row.get("suppressed", []):
                continue
            cost = t / times["incumbent"]
            if not frontier:
                new[k, 1] = cost, [(0, k)]
                continue
            for (last, count), (sofar, path) in frontier.items():
                switch = last != k
                if count + switch > limit:
                    continue
                value = (
                    sofar + cost + penalty * switch,
                    path + ([((prev + n + 1) // 2, k)] if switch else []),
                )
                key = k, count + switch
                if key not in new or value < new[key]:
                    new[key] = value
        frontier = new
        prev = n
    _, route = min(frontier.values())
    return [[cut, arms.get(k, {})] for cut, k in route]


def layout(m, p):
    calls = compile_graph(m, p)
    edges = schedule_edges(m.actions, calls)
    return dict(
        dataflow=digest(m.actions),
        calls=len(calls),
        edges=dict(Counter(t for _, _, t in edges)),
        placements=[
            dict(name=c.name, ctas=c.grid, threads=c.threads, flags=c.flags, actions=list(c.instructions()))
            for c in calls
        ],
        names=dict(Counter(c.name for c in calls)),
        pdl=sum(c.flags & 1 for c in calls),
        warps=dict(Counter(c.threads // 32 for c in calls)),
    )


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    report = read(args.search)
    if digest(json.loads((args.model / "model.safetensors.index.json").read_text())) != report["checkpoint"]:
        raise ValueError("Checkpoint mismatch")
    arms = shortlist(report)
    w = load(args.model)
    m = Decoder(w, report["capacity"])
    if digest(m.ir) != report["ir"] or torch.cuda.get_device_name() != report["gpu"]:
        raise ValueError("Expected the same graph and GPU as search")
    if report.get("dataflow", digest(m.actions)) != digest(m.actions):
        raise ValueError("Tile graph mismatch")
    report["dataflow"] = digest(m.actions)
    calibration = screen(m, report["lengths"], args.seed)
    # Compare identical body layouts with CTA, SM and no cross-token hint.
    leader = next(iter(arms.values()))
    shaped = {k: p for k, p in report["arms"].items() if ordered(p) and p.get("tile_warps")}
    if shaped:
        board = scores(report["history"])
        key = min(shaped, key=lambda name: mean(r[name] for r in board.values()))
        arms[key] = shaped[key]
    for route in ("off", "cta", "sm"):
        arms["route_" + route] = dict(leader, next_route=route, preload_next=False)
    # Give each optional mechanism a matched control. Do this before
    # selection so that a rejected mechanism cannot add length boundaries.
    pairs = []
    for name, options in list(arms.items()):
        simpler = canonical(options)
        for change in ({"tile_warps": None}, {"next_route": "off", "preload_next": False}):
            if not set(change).intersection(simpler):
                continue
            base = canonical(simpler | change)
            key = next((k for k, a in arms.items() if canonical(a) == base), None)
            if key is None:
                key = f"control_{len(arms)}"
                arms[key] = base
            pairs.append((name, key))
    rows = evaluate(m, arms, calibration, args.steps, args.repeats, args.seed, True)
    for name, key in pairs:
        if mean(r["median_ms"][key] / r["median_ms"][name] - 1 for r in rows.values()) < 0.005:
            for row in rows.values():
                row.setdefault("suppressed", []).append(name)
    policy = select(rows, arms)
    print("policy", policy, flush=True)
    checks = dict(
        arms=arms,
        seed=args.seed,
        steps=args.steps,
        repeats=args.repeats,
        calibration=rows,
        policy=policy,
        layouts=[layout(m, p) for _, p in policy],
        measurements={},
    )
    for indexed in (False, True):
        lengths = [n for n in args.lengths if (n + args.steps > 2051) == indexed]
        if not lengths:
            continue
        m = Decoder(w, max(lengths) + args.steps)
        comparison = {"selected": policy}
        exploratory = {k: p for k, p in report["arms"].items() if not ordered(p)}
        if exploratory:
            board = scores(report["history"])
            name = min(exploratory, key=lambda k: mean(r[k] for r in board.values()))
            checks["experimental_arm"] = name
            comparison["experimental"] = exploratory[name]
        rows = evaluate(
            m,
            comparison,
            screen(m, lengths, args.seed + 1, policy[0][1]),
            args.steps,
            args.repeats,
            args.seed + 2,
            True,
        )
        checks["measurements"].update(rows)
        if indexed:
            checks["indexed_layouts"] = [layout(m, p) for _, p in policy]
        checks.setdefault("resources", {}).update(m.lib.resources)
    checks["implementation"] = m.lib.version
    checks["memory_bytes"] = torch.cuda.max_memory_allocated()
    examples = [[760, 6511, 314, 9338, 369, 11751, 13, 561], [32, 111, 7483, 248044, 314, 733, 385, 14493]]
    checks["reference"] = [verify(m, policy[0][1], seq) for seq in examples]
    if "experimental_arm" in checks:
        checks["experimental_reference"] = [
            verify(m, report["arms"][checks["experimental_arm"]], seq) for seq in examples
        ]
    if any(
        step["cosine"] < 0.95 or not 0.0 <= step["relative_mae"] < 0.4
        for sample in checks["reference"]
        for step in sample
    ):
        raise AssertionError("Check numerical error against the independent reference before publishing")
    report["donors"] = manifest()
    report["validation"] = checks
    save(args.output, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--search", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--lengths", nargs="+", type=int, default=[16, 128, 256, 512, 1024, 1536, 2024, 2048, 4096, 8192]
    )
    p.add_argument("--seed", type=int, default=99041)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--repeats", type=int, default=7)
    args = p.parse_args()
    if min(args.repeats, args.steps, *args.lengths) < 1 or max(args.lengths) + args.steps > MAX_CONTEXT:
        p.error("Invalid evaluation range")
    run(args)
