"""Freeze the fastest numerically qualified physical batch placement per logical request shape."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def freeze(trials, output):
    output.mkdir(parents=True, exist_ok=True)
    candidates = {}
    for results, plans in trials:
        for receipt in json.loads(results.read_text()):
            key = receipt["model"], receipt["batch"], receipt["context"]
            path = plans / f"{key[0]}-{key[1]}.json"
            plan = json.loads(path.read_text())
            digest = hashlib.sha256(
                json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            if digest != receipt["plan_sha256"]:
                raise ValueError(f"Measurement does not identify {path}")
            candidates.setdefault(key, []).append((receipt, path))
    selected = []
    for key, options in sorted(candidates.items()):
        first = options[0][0]
        for other, _ in options[1:]:
            for attr in (
                "gpu_uuid",
                "prefix_kv_sha256",
                "reference_logits_sha256",
                "input_sha256",
            ):
                if first[attr] != other[attr]:
                    raise ValueError(f"Cannot compare different {attr} at {key}")
        qualified = [(r, p) for r, p in options if r["passed"]]
        if not qualified:
            raise ValueError(f"No qualified placement at {key}")
        winner, path = min(qualified, key=lambda pair: pair[0]["median_ms"])
        shutil.copyfile(path, output / path.name)
        selected.append(
            dict(
                model=key[0],
                geometry=json.loads(path.read_text())["model"],
                logical_batch=key[1],
                context=key[2],
                gpu_uuid=first["gpu_uuid"],
                selected=winner["plan_sha256"],
                alternatives=[
                    dict(
                        batch=r.get("physical_batch", r["batch"]),
                        ms=r["median_ms"],
                        passed=r["passed"],
                        plan_sha256=r["plan_sha256"],
                    )
                    for r, _ in options
                ],
            )
        )
    (output / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")
    return selected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--trial",
        type=Path,
        nargs=2,
        action="append",
        metavar=("RECEIPTS", "PLANS"),
        required=True,
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    freeze(args.trial, args.output)
