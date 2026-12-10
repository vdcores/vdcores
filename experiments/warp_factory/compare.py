"""Compare matched single-step decode replays. Run after selecting a policy."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median


def by_batch(paths):
    rows = {}
    for path in paths:
        data = json.loads(gzip.decompress(path.read_bytes())) if path.suffix == ".gz" else json.loads(path.read_text())
        for row in data if isinstance(data, list) else [data]:
            if row["batch"] in rows:
                raise ValueError(f"Duplicate batch {row['batch']} in {path}")
            rows[row["batch"]] = row
    if set(rows) != set(range(1, 9)):
        raise ValueError("Expected all eight independent batch sizes")
    return rows


def compare(base, candidate):
    output = []
    for batch in range(1, 9):
        a, b = base[batch], candidate[batch]
        for key in ("model", "torch", "context", "gpu", "gpu_uuid", "expected", "prefix_kv_sha256"):
            if not a.get(key) or a[key] != b.get(key):
                raise ValueError(f"B{batch} unmatched {key}")
        if a["input_sha256"] != b["prefix_sha256"] or a["context"] != 256:
            raise ValueError(f"B{batch} unmatched input IDs or context")
        times = []
        for entry in (a,b):
            samples = [s["milliseconds"] for s in entry["records"] if not s["warmup"]]
            if len(samples) < 3 or any(t <= 0 for t in samples):
                raise ValueError(f"B{batch} invalid timing samples")
            times.append(median(samples))
        baseline, experiment = times
        def reference_matches(row):
            return sum(s["passed"] for s in row["records"])
        ref_count, candidate_count = map(reference_matches, (a,b))
        native_consistent = all(s["argmax_consistent"] for s in a["records"])
        quality = candidate_count == len(b["records"]) and native_consistent
        output.append(dict(batch=batch, baseline_ms=baseline, candidate_ms=experiment,
                           native_matches=ref_count, native_replays=len(a["records"]),
                           candidate_matches=candidate_count, candidate_replays=len(b["records"]),
                           native_argmax_consistent=native_consistent,
                           latency_reduction=1-experiment/baseline,
                           speedup=baseline/experiment, target=quality and experiment <= .85*baseline))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", type=Path, required=True)
    parser.add_argument("--candidate", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = compare(by_batch(args.baseline), by_batch(args.candidate))
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for r in results:
        print(f"B{r['batch']}  {r['baseline_ms']:.4f} -> {r['candidate_ms']:.4f} ms  "
              f"{100*r['latency_reduction']:+.2f}% latency reduction, {r['speedup']:.3f}x speedup")
    raise SystemExit(0 if all(r["target"] for r in results) else 1)
