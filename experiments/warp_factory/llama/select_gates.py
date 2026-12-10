"""Assign measured paired Gate/Up warp variants independently in each Llama layer."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median


def read_json(path):
    return json.loads(
        gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_text()
    )


def select(base, receipts, margin_us, batches):
    if margin_us < 0:
        raise ValueError("Expected a nonnegative layer selection margin")
    by_batch = {}
    for data in receipts:
        for row in data["runs"]:
            if not row["depth"] or not row["bitwise"]:
                continue
            if len(row["layers"]) != 1:
                raise ValueError("Gate calibration needs individual layers")
            key = (row["backend"], row["warps"], row["depth"])
            samples = row["samples_us"]
            if len(samples) < 5:
                raise ValueError("Require three selection samples and two check samples")
            group = by_batch.setdefault(row["batch"], {})
            idx = (row["layers"][0], key)
            if idx in group:
                raise ValueError("Duplicate gate measurements")
            group[idx] = samples
    output = dict(base)
    defaults = {}
    for batch in batches:
        sources = [b for b in by_batch if (b == 1) == (batch == 1)]
        if not sources:
            raise ValueError(f"No calibration for B{batch} input layout")
        anchor = min(sources, key=lambda b: (abs(b - batch), -b))
        times = by_batch[anchor]
        candidates = sorted({key for layer, key in times})

        def cost(layer, key, window):
            return median(times[layer, key][window])

        fit, check = slice(0, 3), slice(3, None)
        uniform = min(candidates, key=lambda key: sum(cost(l, key, fit) for l in range(32)))
        selections = {}
        for layer in range(32):
            local = min(candidates, key=lambda key: cost(layer, key, fit))
            if all(
                cost(layer, uniform, w) - cost(layer, local, w) > margin_us for w in (fit, check)
            ):
                selections[str(layer)] = dict(zip(("backend", "warps", "depth"), local))
        stage = dict(output[str(batch)])
        stage["28672x4096"] = dict(backend=uniform[0], warps=uniform[1], splits=1, stages=1)
        stage["gate_by_layer"] = selections
        if "graph" in stage:
            stage["graph"] = dict(stage["graph"], gate_stages=uniform[2])
        output[str(batch)] = stage
        defaults[str(batch)] = dict(batch_anchor=anchor, depth=uniform[2])
    output["_gate_selection"] = dict(
        minimum_improvement_us=margin_us,
        defaults=defaults,
        selection_samples=3,
        check_samples="remaining samples",
    )
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-plan", type=Path, required=True)
    ap.add_argument("--measurements", type=Path, nargs="+", required=True)
    ap.add_argument("--batches", nargs="+", type=int, default=list(range(1, 9)))
    ap.add_argument("--margin-us", type=float, default=0.45)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    out = select(
        read_json(args.base_plan),
        [read_json(p) for p in args.measurements],
        args.margin_us,
        args.batches,
    )
    args.output.write_text(json.dumps(out, indent=2) + "\n")
