"""Summarize measured full-graph deltas, including losing connection choices."""

import argparse
import json
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import median

from .tune import read


def costs(record, field):
    rows = record.get(field, {})
    if not rows:
        return {}
    return {
        key: 1000 * median(row["median_ms"][key] - row["median_ms"]["incumbent"] for row in rows.values())
        for key in next(iter(rows.values()))["median_ms"]
        if key != "incumbent"
    }


def family(epoch, key, queues):
    kind, options = epoch["candidates"][key]
    if queues and ("ticket" in kind or "-queue" in kind):
        stripes = {
            conf.get("lanes", conf.get("stripes", 1))
            for conf in options["flow"].values()
            if conf.get("queues") or conf.get("lanes")
        }
        if stripes:
            kind += "/" + ",".join(map(str, sorted(stripes)))
    return kind


def summary(search, queues=False):
    by_family = defaultdict(list)
    wins = defaultdict(list)
    for state in search["states"]:
        for epoch in state["rounds"]:
            for key, delta in costs(epoch, "screen").items():
                by_family[family(epoch, key, queues)].append(delta)
            winner = epoch.get("promotion")
            if winner:
                wins[family(epoch, winner, queues)].append(costs(epoch, "confirmation")[winner])
    result = {}
    for kind in sorted(set(by_family) | set(wins)):
        trials = by_family[kind]
        result[kind] = (
            len(trials),
            median(trials) if trials else None,
            min(trials, default=None),
            len(wins[kind]),
            min(wins[kind], default=None),
        )
    return result


def timeline(search):
    """Report medians of final CUPTI samples. Idle is outside all kernels."""
    for state in search["states"]:
        if not state["profiles"]:
            continue
        trace = state["profiles"][-1]
        if trace["policy"] != state["best"]:
            continue
        for n, row in trace["rows"].items():
            span, idle, overlap = (median(t[k] for t in row["samples"]) for k in ("span", "idle", "overlap"))
            yield int(n), trace["calls"], trace["pdl"], span, idle, overlap


def placements(search):
    """Count repeated placements by configuration, even for crossover wins."""
    for lengths, state in zip(search["config"]["groups"], search["states"], strict=True):
        options = state["best"]
        print(f"{lengths[0]}–{lengths[-1]}  settings and repeated placements")
        print(json.dumps({k: v for k, v in options.items() if k != "flow"}, sort_keys=True))
        counts = Counter(json.dumps(v, sort_keys=True) for v in options.get("flow", {}).values())
        for cfg, count in counts.most_common():
            print(f"  {count:3} × {cfg}")


def interaction(report, left, right, joint, reference="incumbent"):
    """Estimate the part of a measured joint change unexplained by two separate changes.

    Match all four arms *within* a shuffle before taking medians. This
    preserves correlated timing noise and avoids adding median deltas.
    """
    arms = (reference, left, right, joint)
    if len(set(arms)) != len(arms) or not set(arms) <= report["paired"].keys() | {"incumbent"}:
        raise ValueError("Choose four distinct arms from one paired measurement")
    for n, row in report["rows"].items():
        groups = zip(*(row["samples"][arm] for arm in arms), strict=True)
        trials = [
            (a - base, b - base, both - base, (both - a) - (b - base))
            for base, a, b, both in groups
        ]
        if not trials or len(trials) != report["repeats"]:
            raise ValueError("Incomplete matched repetitions")
        yield (int(n), *(1000 * median(col) for col in zip(*trials, strict=True)))


def connections(report, incumbent=False, *, reference=None):
    print("Median paired change in µs/token at each prompt length")
    print(f"{'variant':29} {'control':12}", " ".join(f"{n:>9}" for n in report["rows"]))
    for k, effect in report["paired"].items():
        if incumbent or reference is not None:
            # Medians of adjacent comparisons generally do not add up.
            parent = "incumbent" if incumbent else reference
            deltas = [
                median(
                    1000 * (a - b) for a, b in zip(row["samples"][k], row["samples"][parent], strict=True)
                )
                for row in report["rows"].values()
            ]
        else:
            parent = effect["parent"]
            deltas = [effect["rows"][n]["median_us"] for n in report["rows"]]
        print(f"{k:29} {parent:12}", " ".join(f"{d:9.1f}" for d in deltas))


def resource_changes(report, incumbent=False, *, reference=None):
    """Match emitted entry points, even when one resource group splits into two."""

    def index(arm):
        result = {}
        for group in report["resources"][arm].values():
            active = group["active"]
            waves = ceil(group["blocks"] / (active * report["sms"]))
            value = (
                group["blocks"],
                group["threads"],
                group["registers"],
                group["local"],
                group["shared"],
                active,
                waves,
            )
            for owner, pc in group["sites"]:
                result[owner, pc] = value
        return result

    for arm, effect in report["paired"].items():
        parent = "incumbent" if incumbent else reference or effect["parent"]
        a, b = index(parent), index(arm)
        merged = defaultdict(list)
        for key in a.keys() & b.keys():
            if a[key] != b[key]:
                merged[a[key], b[key]].append(int(key[1]))
        for (before, after), pcs in sorted(merged.items()):
            yield arm, parent, min(pcs), len(pcs), before, after


def display(search, queues=False):
    for region, state in zip(search["config"]["groups"], search["states"], strict=True):
        print(
            f"{region[0]}–{region[-1]}  {len(state['rounds'])} rounds  "
            f"{len(state['rejected'])} infeasible  {state.get('stop', 'pending')}"
        )
    epochs = [r for state in search["states"] for r in state["rounds"]]
    trials = sum(len(set(costs(r, "screen")) | set(costs(r, "confirmation"))) for r in epochs)
    promoted = sum(bool(r.get("promotion")) for r in epochs)
    noun = "promotion" if promoted == 1 else "promotions"
    print(f"{len(epochs)} rounds, {trials} measured candidates, {promoted} {noun}")
    print("Replay delta in µs/token. Negative values are faster. Each screen compares with its own parent.")
    print(f"{'variant':20} {'screens':>9} {'median':>9} {'best':>9} {'promoted':>9} {'best win':>9}")
    for kind, row in summary(search, queues).items():
        print(
            f"{kind:20}",
            " ".join(
                "-".rjust(9) if v is None else f"{v:9.1f}" if type(v) is float else f"{v:9}" for v in row
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("search", nargs="+", type=Path)
    parser.add_argument(
        "--timeline", action="store_true", help="Show final profiles, gaps and concurrent kernels"
    )
    parser.add_argument(
        "--queues",
        action="store_true",
        help="Group queue variants by number of stripes",
    )
    parser.add_argument(
        "--placements", action="store_true", help="Show all per-region settings and assignment counts"
    )
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument(
        "--incumbent", dest="reference", action="store_const", const="incumbent",
        help="Re-pair every controlled trial with its original incumbent",
    )
    controls.add_argument(
        "--relative-to", dest="reference", metavar="ARM",
        help="Recompute paired latency and resource changes against a named arm in the same trial",
    )
    parser.add_argument(
        "--resources", action="store_true", help="Show changes in resources and estimated grid waves"
    )
    parser.add_argument(
        "--interaction", nargs=3, metavar=("LEFT", "RIGHT", "BOTH"),
        help="Price two separate changes and their combination against the same reference",
    )
    args = parser.parse_args()
    for path in args.search:
        print(path.name)
        report = read(path)
        if args.interaction:
            if "paired" not in report:
                parser.error("--interaction requires paired measurements")
            try:
                rows = list(interaction(report, *args.interaction, args.reference or "incumbent"))
            except ValueError as exc:
                parser.error(str(exc))
            print("Median matched µs/token. Interaction = both − left − right + reference per trial.")
            print(f"{'prompt':>10} {'left':>10} {'right':>10} {'both':>10} {'interaction':>12}")
            for n, a, b, both, extra in rows:
                print(f"{n:10d} {a:10.1f} {b:10.1f} {both:10.1f} {extra:12.1f}")
            continue
        if "paired" in report:
            if args.reference not in (None, "incumbent") and args.reference not in report["paired"]:
                parser.error(f"Unknown trial arm {args.reference!r} in {path}")
            connections(report, reference=args.reference)
            if args.resources and "resources" in report:
                print("Matched launches. Grid waves are estimates for each launch in isolation.")
                print(
                    "Variant, control, first PC, sites, blocks, threads, registers, local B, shared B, CTAs/SM, waves"
                )
                for name, ref, pc, count, old, new in resource_changes(report, reference=args.reference):
                    print(
                        name,
                        ref,
                        pc,
                        count,
                        *(a if a == b else f"{a}→{b}" for a, b in zip(old, new, strict=True)),
                    )
            continue
        display(report, args.queues)
        if args.placements:
            placements(report)
        if args.timeline:
            print("Final profiles in µs. Excess is summed kernel duration minus union busy time.")
            print("    prompt     calls       PDL      span      idle    excess")
            for row in timeline(report):
                print(" ".join(f"{v:9}" if type(v) is int else f"{v:9.1f}" for v in row))
