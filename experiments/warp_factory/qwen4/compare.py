"""Check matched engine runs before comparing batch-one decode latency."""

import argparse
import json
from pathlib import Path
from statistics import geometric_mean, median

from inst_evolve import save


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), len(a))


def compare(warp, vllm):
    for k in ("gpu", "uuid", "checkpoint", "capacity", "steps", "rounds"):
        if warp[k] != vllm[k]:
            raise ValueError(f"Unmatched {k}")
    if warp["engine"] != "warp" or vllm["engine"] != "vllm" or vllm["speculative"] or vllm["prefix_cache"]:
        raise ValueError("Expected non-speculative runs without prefix caching")
    if (
        warp["kv_cache"] != "bfloat16"
        or vllm["kv_cache"] not in ("auto", "bfloat16")
        or vllm["quantization"] != "fp8"
    ):
        raise ValueError("Expected BF16 KV and FP8 experts")
    rows = []
    for w, v in zip(warp["results"], vllm["results"], strict=True):
        if (w["prompt"], w["prompt_sha256"]) != (v["prompt"], v["prompt_sha256"]):
            raise ValueError("Prompt mismatch")
        for r in (w, v):
            if (
                len(r["samples"]) != warp["rounds"]
                or len(r["sequences"]) != warp["rounds"]
                or any(len(y) != warp["steps"] + 1 for y in r["sequences"])
                or any(t["ms"] <= 0 for t in r["samples"])
                or median(t["ms"] for t in r["samples"]) != r["median_ms"]
            ):
                raise ValueError("Invalid samples")
        a, b = w["median_ms"], v["median_ms"]
        rows.append(
            dict(
                prompt=w["prompt"],
                warp_ms=a,
                vllm_ms=b,
                latency_reduction=1 - a / b,
                common_prefix=[
                    common_prefix(x, y) for x, y in zip(w["sequences"], v["sequences"], strict=True)
                ],
                distinct_warp=len(set(map(tuple, w["sequences"]))),
                distinct_vllm=len(set(map(tuple, v["sequences"]))),
            )
        )
    return dict(rows=rows, latency_reduction=1 - geometric_mean(r["warp_ms"] / r["vllm_ms"] for r in rows))


def main(args):
    report = {
        k: json.loads(path.read_text())
        for k, path in (("warp", args.warp), ("vllm", args.vllm), ("offload", args.offload))
        if path
    }
    summary = {}
    for key in ("vllm", "offload"):
        if key not in report:
            continue
        if report[key]["cpu_offload"] != (key == "offload"):
            raise ValueError("Wrong n-gram table placement")
        summary[key] = compare(report["warp"], report[key])
    save(args.output, dict(summary=summary, **report))
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warp", type=Path, required=True)
    p.add_argument("--vllm", type=Path, required=True)
    p.add_argument("--offload", type=Path)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
