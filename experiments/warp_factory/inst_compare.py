"""Pair native and warp-instruction decode receipts by physical GPU, request and reference."""

import argparse
import gzip
import json
from pathlib import Path
import statistics


def records(paths):
    rows = {}
    for path in paths:
        raw = path.read_bytes()
        if path.suffix == ".gz":
            raw = gzip.decompress(raw)
        data = json.loads(raw)
        for row in data if isinstance(data, list) else [data]:
            key = (row["model"], row["batch"], row["context"])
            if key in rows:
                raise ValueError(f"Repeated measurement for {key}")
            rows[key] = row
    return rows


def compare(native, candidates, threshold):
    if native.keys() != candidates.keys():
        raise ValueError("Every candidate needs exactly one native measurement")
    results = []
    for key, cand in sorted(candidates.items()):
        ref = native[key]
        for field in (
            "gpu_uuid",
            "input_sha256",
            "prefix_kv_sha256",
            "reference_logits_sha256",
            "expected",
        ):
            if cand[field] != ref[field]:
                raise ValueError(f"Measurements have different {field} at {key}")

        def measured(row):
            return [r for r in row["records"] if not r["warmup"]]

        control, trial = measured(ref), measured(cand)
        if len(control) != len(trial) or not control:
            raise ValueError(f"Unequal or empty timed sample counts at {key}")
        base = statistics.median(r["milliseconds"] for r in control)
        generated = statistics.median(r["milliseconds"] for r in trial)
        reduction = 1 - generated / base
        good = all(r["passed"] for r in cand["records"])
        baseline_valid = all(
            r["argmax_consistent"] and max(r["logits_relative_mae"]) <= 0.10
            for r in ref["records"]
        )
        results.append(
            dict(
                model=key[0],
                batch=key[1],
                context=key[2],
                gpu_uuid=cand["gpu_uuid"],
                input_sha256=cand["input_sha256"],
                prefix_kv_sha256=cand["prefix_kv_sha256"],
                reference_logits_sha256=cand["reference_logits_sha256"],
                plan_sha256=cand["plan_sha256"],
                native_ms=base,
                candidate_ms=generated,
                latency_reduction=reduction,
                speedup=base / generated,
                native_hf_token_matches=sum(
                    r["tokens"] == ref["expected"] for r in ref["records"]
                ),
                native_replays=len(ref["records"]),
                native_valid=baseline_valid,
                candidate_valid=good,
                samples=len(control),
                passed=good and baseline_valid and reduction > threshold,
            )
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", nargs="+", type=Path, required=True)
    p.add_argument("--candidate", nargs="+", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.20)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = compare(records(args.native), records(args.candidate), args.threshold)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(
            f"{row['model'][:10]} B{row['batch']} {row['native_ms']:.4f} → {row['candidate_ms']:.4f} ms, "
            f"{100 * row['latency_reduction']:.2f}%"
        )
    raise SystemExit(not all(r["passed"] for r in rows))
