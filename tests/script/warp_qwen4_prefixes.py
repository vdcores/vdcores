"""Checkpoint one causal prefill for repeated decode comparisons on nested prompts."""

import argparse
import json
import sys
from pathlib import Path

import torch
from warp_qwen4_compare import FACTORY, fingerprint, prompts

sys.path.insert(0, str(FACTORY))
from qwen4.prefix import restore, slices
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.tune import read
from qwen4.weights import load

LENGTHS = [16, 256, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 786432, 1048511]


@torch.inference_mode()
def prepare(args):
    torch.set_num_threads(4)
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    inputs = prompts(args.model, args.lengths)
    ids = inputs[max(inputs)]
    if not all(seq == ids[:n] for n, seq in inputs.items()):
        raise ValueError("Prompts must be nested")
    report = read(args.policy)
    checkpoint = fingerprint(json.loads((args.model / "model.safetensors.index.json").read_text()))
    if checkpoint != report["checkpoint"]:
        raise ValueError("Model mismatch")
    weights = load(args.model)
    torch.cuda.empty_cache()
    # Store canonical columns regardless of the default decode layout.
    m = Decoder(weights, args.capacity, reverse_index=False)
    # Capture size-specific index grids once. All graphs share the full KV allocation.
    full = m.buf["group_scores"]
    graphs = []
    policy = report["validation"]["policy"]
    win = None
    if args.window:
        from qwen4.prefix import force_prompt
        from qwen4.window import options_for_window, verifier

        win = verifier(m, options_for_window(policy), [args.window])[args.window]
    previous = 0
    for limit in sorted(
        {min(args.capacity, n) for n in (8192, 32768, 65536, 131072, 262144, 524288, 786432, MAX_CONTEXT)}
    ):
        m.capacity = limit
        m.buf["group_scores"] = full[: limit // 4]
        # Intersect each cache-size interval with the active policy.
        cuts = {previous} | {cut for cut, _ in policy if previous < cut < limit}
        for cut in sorted(cuts):
            p = next(p for lo, p in reversed(policy) if lo <= cut)
            graphs.append((cut, m.capture(p)))
        previous = limit
    m.buf["group_scores"] = full
    m.capacity = args.capacity
    m.schedule = tuple(reversed(graphs))
    m.reset(ids)
    start = 0
    milestones = sorted(set(inputs) | set(range(32768, len(ids), 32768)))
    print(
        "capacity",
        m.capacity,
        "starts",
        [x[0] for x in graphs],
        "free",
        torch.cuda.mem_get_info(),
        flush=True,
    )
    for end in milestones:
        path = root / f"after-{start}.json"
        if path.exists():
            if json.loads(path.read_text())["end"] != end:
                raise ValueError("Changed milestones")
            restore(m, root, ids[:end], checkpoint, start)
            m.state["position"][1] = len(ids)
            if end < len(ids):
                m.state["history"][end + 2] = ids[end]
        else:
            while m.pos < end:
                if win:
                    force_prompt(m, win, min(m.pos + 1024, end), len(ids))
                else:
                    m.run(min(1024, end - m.pos))
                torch.cuda.synchronize()
            token = int(m.buf["token"])
            if not m.buf["logits"].isfinite().all():
                raise ValueError("Nonfinite logits")
            torch.save({k: t.cpu() for k, t in slices(m.state, start, end)}, root / f"{end}.pt")
            row = dict(
                end=end,
                token=token,
                width=args.window or 1,
                prompt=fingerprint(ids[:end]),
                checkpoint=checkpoint,
                implementation=m.lib.version,
            )
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(path)
        print("ready", end, flush=True)
        start = end


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--policy", type=Path, default=FACTORY / "results/inst-qwen4-converged-h100.json.gz")
    p.add_argument("--lengths", nargs="+", type=int, default=LENGTHS)
    p.add_argument("--capacity", type=int, default=MAX_CONTEXT)
    p.add_argument("--window", type=int, choices=(2, 3, 4, 6, 8))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if (
        not 16 <= min(args.lengths) <= max(args.lengths) <= args.capacity <= MAX_CONTEXT
        or args.capacity < 8192
    ):
        p.error("Invalid prompt sizes")
    prepare(args)
