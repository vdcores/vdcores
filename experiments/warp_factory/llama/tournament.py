"""Select a measured composition per batch, then replay it on fresh samples."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from compare import by_batch, compare


def read_rows(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def select(registry_path):
    registry = json.loads(registry_path.read_text())
    root = registry_path.parent
    baseline = by_batch([root / registry["baseline"]])
    best = {}
    for recipe in registry["recipes"]:
        for row in read_rows(root / recipe["receipt"]):
            b = row["batch"]
            ref = baseline[b]
            if any(row.get(key) != ref[key] for key in (
                "model","context","torch","gpu_uuid","prefix_kv_sha256","expected"
            )) or row["prefix_sha256"] != ref["input_sha256"]:
                raise ValueError(f"Unmatched input for {recipe['name']} B{b}")
            if not all(s["passed"] for s in row["records"]):
                continue
            cost = median(s["milliseconds"] for s in row["records"] if not s["warmup"])
            if b not in best or cost < best[b][0]:
                best[b] = (cost, recipe)
    if set(best) != set(range(1,9)):
        raise ValueError("The measured recipes must qualify every batch from 1 through 8")
    return baseline,best


def run(args):
    baseline, best = select(args.registry)
    groups = defaultdict(list)
    for b, (_,recipe) in sorted(best.items()):
        groups[recipe["name"]].append(b)
    measurements = []
    with tempfile.TemporaryDirectory() as tmp:
        for n,(name,batches) in enumerate(groups.items()):
            recipe = best[batches[0]][1]
            result = Path(tmp) / f"{n}.json"
            options = list(recipe["args"])
            if recipe.get("tuning"):
                options += ["--tuning",str(args.registry.parent / recipe["tuning"])]
            subprocess.run([
                sys.executable,str(HERE/"bench.py"),"--model",str(args.model),
                "--prefix-cache-dir",str(args.prefix_cache_dir),"--batches",*map(str,batches),
                *options,"--warmup",str(args.warmup),"--repeats",str(args.repeats),
                "--output",str(result)
            ],check=True)
            for row in read_rows(result):
                row["selected_recipe"] = name
                row["selection_ms"] = best[row["batch"]][0]
                measurements.append(row)
    measurements.sort(key=lambda r:r["batch"])
    result = compare(baseline, {r["batch"]:r for r in measurements})
    args.output.write_text(json.dumps(measurements,indent=2)+"\n")
    args.comparison.write_text(json.dumps(result,indent=2)+"\n")
    for row in result:
        b = row["batch"]
        print(f"B{b} {best[b][1]['name']}  {row['candidate_ms']:.4f} ms  {row['speedup']:.3f}x")
    return all(r["target"] for r in result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry",type=Path,required=True)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--prefix-cache-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--comparison",type=Path,required=True)
    parser.add_argument("--warmup",type=int,default=3)
    parser.add_argument("--repeats",type=int,default=17)
    raise SystemExit(0 if run(parser.parse_args()) else 1)
