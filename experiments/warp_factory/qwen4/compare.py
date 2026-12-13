"""Check matched engine runs before comparing batch-one decode latency."""

import argparse
import json
from pathlib import Path
from statistics import geometric_mean, median

from inst_evolve import save


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), len(a))


def compare(warp, vllm, *, mode="direct"):
    for k in ("gpu", "uuid", "checkpoint", "capacity", "steps", "rounds"):
        if warp[k] != vllm[k]:
            raise ValueError(f"Unmatched {k}")
    if warp["engine"] != "warp" or vllm["engine"] != "vllm" or vllm["prefix_cache"]:
        raise ValueError("Expected WarpFactory and vLLM without prefix caching")
    flags = dict(direct=(False, False), verified=(True, True), mixed=(True, False))
    if (warp.get("speculative", False), vllm["speculative"]) != flags.get(mode):
        raise ValueError("Incompatible decode modes")
    if mode == "verified" and (not warp.get("ngram") or warp["ngram"] != vllm["ngram"]):
        raise ValueError("Different maximum proposal length")
    if mode != "direct" and not all(t.get("exact_serial") for r in warp["results"] for t in r["samples"]):
        raise ValueError("Unchecked verification result")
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
        for k, path in (
            ("warp", args.warp),
            ("parent_warp", args.parent_warp),
            ("vllm", args.vllm),
            ("offload", args.offload),
            ("warp_window", args.warp_window),
            ("vllm_window", args.vllm_window),
        )
        if path
    }
    summary = {}
    for key in ("vllm", "offload"):
        if key not in report:
            continue
        if report[key]["cpu_offload"] != (key == "offload"):
            raise ValueError("Wrong n-gram table placement")
        summary[key] = compare(report["warp"], report[key])
    if "parent_warp" in report:
        if "vllm" not in report:
            raise ValueError("Need a common vLLM run for the two WarpFactory policies")
        before = report["parent_warp"]
        after = report["warp"]
        summary["parent_vllm"] = compare(before, report["vllm"])
        for a, b in zip(before["results"], after["results"], strict=True):
            if a["sequences"] != b["sequences"]:
                raise ValueError("Policy change affected greedy IDs")
        summary["parent_latency_reduction"] = 1 - geometric_mean(
            b["median_ms"] / a["median_ms"]
            for a, b in zip(before["results"], after["results"], strict=True)
        )
    if "warp_window" in report or "vllm_window" in report:
        if not {"warp_window", "vllm_window"} <= report.keys():
            raise ValueError("Both speculative runs are required")
        adaptive = report["warp_window"]
        if report["vllm_window"]["cpu_offload"]:
            raise ValueError("Expected device-resident n-gram table")
        summary["verified"] = compare(adaptive, report["vllm_window"], mode="verified")
        summary["verified_vs_direct"] = compare(adaptive, report["vllm"], mode="mixed")
        for key in ("backend", "policy"):
            if adaptive[key] != report["warp"][key]:
                raise ValueError(f"Changed {key}")
        for a, b in zip(adaptive["results"], report["warp"]["results"], strict=True):
            if a["sequences"] != b["sequences"] or not a["consistent"] or not b["consistent"]:
                raise ValueError("Verification and serial greedy sequences differ")
    save(args.output, dict(summary=summary, **report))
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warp", type=Path, required=True)
    p.add_argument("--parent-warp", type=Path)
    p.add_argument("--vllm", type=Path, required=True)
    p.add_argument("--offload", type=Path)
    p.add_argument("--warp-window", type=Path)
    p.add_argument("--vllm-window", type=Path)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
