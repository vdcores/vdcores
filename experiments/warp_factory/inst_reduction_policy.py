"""Choose how far through a decoder to apply a reassociated reduction."""

import statistics

from inst_evolve import digest
from inst_length import compile_regions, qualified


def shortest_path(costs, left, penalty):
    """Minimize latency plus a switching cost over a table of legal choices."""
    paths = {}
    for n, choices in sorted(costs.items()):
        next_paths = {}
        for name, loss in choices.items():
            value, path = min(
                ((v + penalty * (k != name), p) for k, (v, p) in paths.items()),
                default=(0, []),
            )
            next_paths[name] = value + loss, [*path, (n, name)]
        paths = next_paths
    _, path = min(paths.values())
    result = []
    for i, (n, name) in enumerate(path):
        if result and result[-1][1] == name:
            continue
        start = left if not i else (path[i - 1][0] + n + 1) // 2
        result.append((start, name))
    return result


def accuracy(trials, arm):
    rows = [row for trial in trials for row in trial.values()]
    forced = [row["forced"][arm] for row in rows]
    steps = sum(v["steps"] for v in forced)
    return dict(
        qualified=all(qualified(row, arm) for row in rows),
        bitwise=all(v["bitwise"] for v in forced),
        max_logits=max(v["max_logits"] for v in forced),
        max_attention=max(row["attention_mae"][arm] for row in rows),
        max_kv=max(v["max_kv"] for v in forced),
        top1_equal=sum(v["top1_equal"] for v in forced),
        tokens_equal=sum(v["tokens_equal"] for v in forced),
        steps=steps,
    )


def safe(a):
    return (
        a["qualified"]
        and a["max_logits"] < 0.025
        and a["max_kv"] < 0.1
        and a["top1_equal"] >= 0.99 * a["steps"]
    )


def scoped_policy(report, source, layers):
    """Intersect the original and transformed length axes for a layer cut."""
    base, candidate = report["control"], report["previous"][source]["candidate"]
    shape, cap = report["model"], report["capacity"]
    original = compile_regions(shape, cap, base)[1]
    replacement = compile_regions(shape, cap, candidate)[1]
    cuts = layers if isinstance(layers, list) else [[1, layers]]
    starts = sorted({r["start"] for r in original + replacement} | {n for n, _ in cuts})
    mappings = {}
    regions = []
    for start in starts:
        old = next(r for r in reversed(original) if r["start"] <= start)
        new = next(r for r in reversed(replacement) if r["start"] <= start)
        protected = next(k for n, k in reversed(cuts) if n <= start)
        if protected == shape["layers"]:
            new = old
        regions.append([start, new["name"]])
        if "mapping" in new:
            d = new["mapping"]
            if "reduction" in d:
                d = dict(d, prefix=dict(layers=protected, region=old))
            mappings[str(start)] = d
    return dict(candidate, regions=regions, region_mappings=mappings)


def scope_choice(samples, lengths):
    """Prefer a margin on numerical drift. Remeasure the winner from scratch."""
    names = [k for k in next(iter(samples[0].values()))["median_ms"] if k != "incumbent"]

    def score(k):
        a = accuracy(samples, k)

        # Counterexamples can be different for each prompt. Weight the
        # common timing grid once while checking precision on every step.
        def ratios(n):
            for trial in samples:
                row = trial[n if n in trial else str(n)]["median_ms"]
                yield row[k] / row["incumbent"]

        ratio = statistics.mean(statistics.median(ratios(n)) for n in lengths)
        risk = max(a["max_logits"] / 0.025, a["max_kv"] / 0.1, 100 * (1 - a["top1_equal"] / a["steps"]))
        return (
            not safe(a),
            a["max_logits"] >= 0.0125 or a["top1_equal"] < 0.995 * a["steps"],
            risk if not safe(a) else 0,
            ratio,
        )

    return int(min(names, key=score))


def scope_regions(report, index):
    """Re-use the layer sweep to trade speed against drift along the length axis."""
    sweep = report["previous"][index]["scope"]
    samples = sweep["samples"]
    lengths = report["search"][0]["lengths"]
    keys = list(next(iter(samples[0].values()))["median_ms"])
    depth = report["model"]["layers"]
    buckets = {n: [] for n in lengths}
    for trial in samples:
        for n, row in trial.items():
            nearest = min(lengths, key=lambda j: (abs(int(n) - j), -j))
            buckets[nearest].append(row)
    costs = {}
    for n, rows in buckets.items():
        costs[n] = {depth: 1.0}
        for k in keys:
            if k == "incumbent":
                continue
            a = accuracy([dict(enumerate(rows))], k)
            if not safe(a) or a["top1_equal"] != a["steps"]:
                continue
            ratios = [r["median_ms"][k] / r["median_ms"]["incumbent"] for r in rows]
            # Charge for approaching the logit bound even on matching IDs.
            costs[n][int(k)] = statistics.median(ratios) + 0.002 * (a["max_logits"] / 0.025) ** 2
    cuts = shortest_path(costs, 0, 0.004)
    result = dict(source=sweep["source"], sweep=index, layers=[[n + 1, k] for n, k in cuts])
    # A new graph boundary can make crossing requests pay for conditions
    # that neither single-body timing observed. Delay a failed entry to the
    # next measured point or existing switch. Never expand the rewrite.
    original = compile_regions(report["model"], report["capacity"], report["control"])[1]
    anchors = {r["start"] for r in original}
    switches = dict(result["layers"])
    rejected = {}
    for old in report["previous"][index + 1 :]:
        if old.get("scope", {}).get("sweep") != index:
            continue
        regions = compile_regions(report["model"], report["capacity"], old["candidate"])[1]
        for i, r in enumerate(regions[1:], start=1):
            start = r["start"]
            cross = start - 1 - report["steps"] // 2
            if start in anchors or old["ratios"].get(str(cross), 1.0) <= 1.01:
                continue
            if "reduction" not in r.get("mapping", {}) or "reduction" in regions[i - 1].get("mapping", {}):
                continue
            end = min(
                (n for n in anchors | {k + 1 for k in lengths} | set(switches) if n > start),
                default=report["capacity"] + 1,
            )
            count = r["mapping"]["prefix"]["layers"]
            switches[start] = depth
            if end <= report["capacity"]:
                switches.setdefault(end, count)
        # Recurrent errors can take longer to surface than a search trial.
        # Shrink the transformed suffix after a failed replay, using only
        # previously measured layer cuts. Charge a crossing to the most
        # aggressive rewrite that ran during the request.
        tests = []
        if not safe(old["accuracy"]["candidate"]):
            tests.extend((trial, "candidate") for trial in old["holdouts"])
        replay = old.get("long_replay")
        if replay and replay["policy"] == digest(old["candidate"]) and not safe(replay["accuracy"]):
            tests.append((replay["measurements"], "selected"))
        cuts = dict(old["scope"]["layers"])
        available = [int(k) for k in keys if k != "incumbent"] + [depth]
        failed = set()
        shifted = {}
        for measurements, arm in tests:
            for n, row in measurements.items():
                a = accuracy([{n: row}], arm)
                if safe(a):
                    continue
                first, last = int(n) + 1, int(n) + a["steps"]
                active = [max(k for k in cuts if k <= first), *(k for k in cuts if first < k <= last)]
                # If only a boundary crossing failed, try the less
                # aggressive neighbor from the previous control boundary.
                # Keep the interior where the faster depth was measured.
                inner = [k for k in anchors if active[0] < k < first]
                if len(active) == 2 and cuts[active[0]] < cuts[active[1]] and inner:
                    shifted[active[0]] = max(inner), cuts[active[1]]
                else:
                    failed.add(min(active, key=cuts.get))
        for start, (boundary, count) in shifted.items():
            if start not in failed:
                switches[boundary] = count
        for start in failed:
            rejected[start] = max(rejected.get(start, 0), cuts[start])
            target = (depth + cuts[start]) / 2
            switches[start] = min(k for k in available if k >= target)
        # If both checks pass but the speedup is too small, bisect the
        # measured interval between a failed and a qualified depth.
        if (
            not tests
            and replay
            and replay["policy"] == digest(old["candidate"])
            and old["selection"]["objective"] >= 0.998
        ):
            for start, lower in rejected.items():
                upper = cuts[start]
                interior = [k for k in available if lower < k < upper]
                if interior and switches[start] == upper:
                    switches[start] = min(interior, key=lambda k: (abs(2 * k - lower - upper), -k))
    result["layers"] = [[n, k] for n, k in sorted(switches.items())]
    return result


def champion_policy(report):
    """A recorded long replay can disqualify a prior short-trial winner."""
    if report.get("previous"):
        previous = report["previous"][-1]
        selected = previous["selection"]["policy"]
        replay = previous.get("long_replay")
        if (
            not report.get("transform")
            or not replay
            or replay["policy"] != digest(selected)
            or safe(replay["accuracy"])
        ):
            return selected
    return report["control"]
