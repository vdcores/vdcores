"""Repeat profiling, exploration and paired confirmation to a measured plateau."""

import argparse
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, median

import torch
from inst_evolve import digest, save

from .cuda import InfeasiblePlacement
from .observe import observe
from .placement import place
from .runtime import DEFAULT, DOMAIN, Decoder, compile_graph
from .tune import canonical, evaluate, ordered, read, screen, signals
from .weights import load

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "results/inst-qwen4-fp8-h100.json.gz"
# The same movement may be on the critical path at only one cache size.
CASES = {"dense": (2048, [16, 256, 1024]), "indexed": (8448, [2052, 4096, 8192])}
MOVES = ("pv_window", "pv_pdl", "select_cta", "early_dn", "early_gate", "gamma_from_out", "gamma_from_mix")


def ratio(rows, key):
    return math.exp(mean(math.log(r["median_ms"][key] / r["median_ms"]["incumbent"]) for r in rows.values()))


def confirmed(rows, key, threshold):
    # Every sample index is a shuffled block which also contains the incumbent.
    ratios = [
        [t / b for t, b in zip(r["samples"][key], r["samples"]["incumbent"], strict=True)]
        for r in rows.values()
    ]
    rounds = [math.exp(mean(map(math.log, pair))) for pair in zip(*ratios, strict=True)]
    return (
        ratio(rows, key) < 1 - threshold
        and median(rounds) < 1 - threshold
        and sum(v < 1 for v in rounds) >= math.ceil(len(rounds) * 2 / 3)
        and all(median(row) < 1.01 for row in ratios)
    )


def propose(state, width, rng):
    """Try new lowerings in isolation before recombining the measured leaders."""
    base = state["best"]
    costs = signals(state["profiles"][-1]["trace"])
    seen = state["seen"]
    batch = {}
    indexed = state["case"] == "indexed"

    def add(p):
        if not indexed:
            p = dict(p, select_cta=False)
        p = canonical(p)
        key = digest(p)[:12]
        if (
            len(batch) < width
            and key not in seen
            and key not in state["rejected"]
            and ordered(p)
            and p.get("down_warps", 8) >= p.get("down_split", 1)
        ):
            batch[key] = p

    if not state["calibrated"]:
        for key in sorted(MOVES, key=lambda k: -costs.get(k, 0)):
            if key == "pv_window":
                for w in (32, 64, 128):
                    add(dict(base, pv_window=w))
            elif key == "pv_pdl":
                add(dict(base, pv_window=64, pv_pdl=True))
            else:
                add(dict(base, **{key: True}))
    else:
        # Keep measured specialists, including trials which narrowly missed
        # the acceptance threshold. A reboot samples wider perturbations.
        last = state["epochs"][-1]
        board = last["screen"]
        klist = list(last["arms"])
        leaders = [min(klist, key=r["median_ms"].get) for r in board.values()]
        leaders += sorted(klist, key=lambda k: ratio(board, k))[:3]
        pool = [seen[k] for k in dict.fromkeys(leaders)]
        if state.get("extensions"):
            # On a reopened plateau, test individual moves missed by stochastic
            # crossover, including moving a load across the token boundary.
            # Reserve at least half of each batch for larger perturbations.
            for key in sorted(DOMAIN, key=lambda k: -costs.get(k, 0)):
                if key in ("scan", "splits"):
                    continue
                for val in DOMAIN[key]:
                    if len(batch) < width // 2:
                        add(dict(base, **{key: val}))
        merge = dict(base)
        for p in pool:
            for k in MOVES:
                if p.get(k):
                    merge[k] = p[k]
            add(merge)
        if base.get("pv_window"):
            for w in (32, 64, 128):
                add(dict(base, pv_window=w, pv_pdl=not base.get("pv_pdl", False)))
        for p in place({"trace": state["profiles"][-1]["trace"]}, base, rng, 2):
            if len(batch) < width // 2:
                add(p)
        keys = [
            k
            for k in DOMAIN
            if k not in ("scan", "splits", "dense_values", "next_route", "preload_next")
            and (indexed or k != "select_cta")
        ]
        if state.get("extensions"):
            keys.extend(["next_route", "preload_next"])
        weights = [max(40, costs.get(k, 0)) ** 0.6 for k in keys]
        for i in range(width * 200):
            if len(batch) == width:
                break
            broad = state["stale"] >= 2 and i % 2 == 0
            p = dict(rng.choice(pool) if broad else base)
            if i % 3 == 1:
                parent = rng.choice(pool)
                for k in keys:
                    if rng.random() < 0.4:
                        p[k] = parent.get(k, DEFAULT.get(k, False))
            for _ in range(rng.randint(3, 6) if broad else 1 + i % 2):
                k = rng.choices(keys, weights=weights)[0]
                p[k] = rng.choice(DOMAIN[k])
            add(p)
    return batch


def search(m, state, args, write):
    seed = args.seed
    lengths = CASES[state["case"]][1]

    def profile():
        trace = observe(m, state["best"], points=(lengths[0], lengths[-1]))
        state["profiles"].append(dict(epoch=len(state["epochs"]), trace=trace))
        write()

    # A restart can occur between recording a winner and measuring its costs.
    if (
        not state["profiles"]
        or state["profiles"][-1]["trace"]["policy"] != state["best"]
        or (state["stale"] == 2 and state["profiles"][-1]["epoch"] != len(state["epochs"]))
    ):
        profile()
    snaps = screen(m, lengths, seed, state["best"])
    while not state.get("stop"):
        i = len(state["epochs"])
        base = state["best"]
        batch = {}
        for attempt in range(4):
            for key, p in propose(state, args.width, Random(seed + i + attempt * 1000)).items():
                if len(batch) >= args.width:
                    break
                try:
                    compile_graph(m, p)
                except InfeasiblePlacement as exc:
                    state["rejected"][key] = dict(schedule=p, reason=str(exc))
                else:
                    batch[key] = p
            if len(batch) >= args.width or not state["calibrated"]:
                break
        if not batch:
            if not state["calibrated"]:
                state["calibrated"] = True
                continue
            state["stop"] = "No unseen feasible candidates in the proposal budget"
            write()
            return
        print(state["case"], "round", i, "stale", state["stale"], flush=True)
        rows = evaluate(m, batch, snaps, args.steps, 3, seed + i, True, control=base)
        rank = sorted(batch, key=lambda k: ratio(rows, k))
        entry = dict(
            arms=list(batch),
            before=base,
            screen=rows,
            leader=rank[0],
            phase="calibrate"
            if not state["calibrated"]
            else ("restart" if state["stale"] >= 2 else "refine"),
        )
        finalists = {k: batch[k] for k in rank[:2] if ratio(rows, k) < 1 - args.threshold * 0.5}
        winner = None
        if finalists:
            tests = evaluate(m, finalists, snaps, args.steps + 2, 7, seed + i + 5000, True, control=base)
            entry["confirmation"] = tests
            winner = next(
                (
                    k
                    for k in sorted(finalists, key=lambda k: ratio(tests, k))
                    if confirmed(tests, k, args.threshold)
                ),
                None,
            )
        state["seen"].update(batch)
        state["epochs"].append(entry)
        entry["winner"] = winner
        if winner:
            state["best"] = batch[winner]
            state["stale"] = 0
        elif state["calibrated"]:
            state["stale"] += 1
        if state["stale"] >= args.patience:
            state["stop"] = f"No confirmed improvement in {state['stale']} rounds including restarts"
        print("accepted", winner, state.get("stop", ""), flush=True)
        write()
        if winner or state["stale"] == 2:
            profile()


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    previous = read(args.baseline)
    schema = dict(
        baseline=digest(previous["validation"]["policy"]),
        checkpoint=previous["checkpoint"],
        seed=args.seed,
        threshold=args.threshold,
        patience=args.patience,
        width=args.width,
        steps=args.steps,
        gpu=torch.cuda.get_device_name(),
    )
    if digest(json.loads((args.model / "model.safetensors.index.json").read_text())) != schema["checkpoint"]:
        raise ValueError("Checkpoint index mismatch")
    report = read(args.output) if args.resume else dict(schema, cases={})
    if any(report.get(k) != v for k, v in schema.items()):
        raise ValueError("Incompatible search")
    if len(previous["validation"]["policy"]) != 1:
        raise ValueError("Expected a common parent policy for both cache regimes")
    weights = load(args.model)
    for name in args.cases:
        capacity, _ = CASES[name]
        m = Decoder(weights, capacity)
        baseline = previous["validation"]["policy"][0][1]
        state = report["cases"].setdefault(
            name,
            dict(
                case=name,
                best=baseline,
                seen={digest(baseline)[:12]: baseline},
                calibrated=False,
                rejected={},
                stale=0,
                profiles=[],
                epochs=[],
                library=m.lib.version,
                ir=digest(m.actions),
            ),
        )
        if state["library"] != m.lib.version or state["ir"] != digest(m.actions):
            raise ValueError("Changed code or IR")
        if args.extend and state.get("stop"):
            state.setdefault("extensions", []).append(
                dict(epoch=len(state["epochs"]), reason=state.pop("stop"))
            )
            state["stale"] = 0
        if not state.get("stop"):
            report.pop("validation", None)
            save(args.output, report)
            search(m, state, args, lambda: save(args.output, report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--baseline", type=Path, default=BASE)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--extend", action="store_true", help="Reopen a completed search and probe missed neighbors"
    )
    p.add_argument("--width", type=int, default=10)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--threshold", type=float, default=0.004)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=18207)
    args = p.parse_args()
    if args.extend and not args.resume:
        p.error("Use --extend with --resume")
    if args.patience < 3 or args.width < 4 or not 1 <= args.steps <= 254 or not 0 < args.threshold < 1:
        p.error("Invalid search dimensions")
    main(args)
