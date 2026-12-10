"""Replay the VDCores Llama schedule on independent, equal-length requests."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import statistics
import sys
import tempfile

import torch

from fixture import cache_digest, shared_prefix, token_ids
from specialize import TimedKernel, build_library


ROOT = Path(__file__).resolve().parents[2]
SCHEDULE = ROOT / "app/python/llama3/sched.py"


def build(model_path, ids):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ids.json"
        path.write_text(json.dumps(ids.tolist()))
        old_argv = sys.argv
        one_b = (
            json.loads((model_path / "config.json").read_text())["hidden_size"] == 2048
        )
        schedule = ROOT / "app/python/llama32_1b/sched.py" if one_b else SCHEDULE
        sys.path.insert(0, str(schedule.parent))
        try:
            sys.argv = [
                str(schedule),
                *(
                    ["--model-name", str(model_path)]
                    if one_b
                    else ["--model-path", str(model_path), "--no-control-flow"]
                ),
                "-N",
                "1",
                "--request-ids",
                str(path),
            ]
            return runpy.run_path(str(schedule))
        finally:
            sys.argv = old_argv
            sys.path.pop(0)


def reset(state, position):
    # Q/K/V projections reduce into their outputs. Restore cold token state
    # between replays and retain only the immutable prefilled prefix.
    for layer_q, layer_k, layer_v in zip(state["attnQs"], state["attnKs"], state["attnVs"]):
        layer_q.zero_()
        layer_k[:, position].zero_()
        layer_v[:, position].zero_()
    for name in ("matInterm", "matGateOut", "matHidden", "matRMSHidden", "attnO", "matSiLUOut"):
        state[name].zero_()
    state["matTokens"][:, position + 1].fill_(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--fixture-seed", type=int, default=791)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prefix-cache-dir", type=Path, help="Share exact prefill tensors across runs")
    parser.add_argument(
        "--paired-reference",
        action="store_true",
        help="Use one HF token with the same externally seeded KV prefix as the candidate",
    )
    parser.add_argument("--backend", choices=("vdcores", "static-compute", "static-merged"), default="vdcores")
    parser.add_argument("--program", type=Path, help="Save the per-SM compute instruction lists")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats <= 0:
        parser.error("Require nonnegative warmup and positive repeats")
    ids = token_ids(args.batch, args.context, args.fixture_seed)
    state = build(args.model, ids)
    dae = state["dae"]
    program = [[(i.compute_operator_name(), i.args) for i in b.cinsts] for b in dae.builder]
    if args.program:
        args.program.write_text(json.dumps(program))
    num_heads = state["config"].num_key_value_heads
    dim = state["config"].head_dim

    def canonical_kv():
        pos = args.context - 1
        for k, v in zip(state["attnKs"], state["attnVs"], strict=True):
            k = k[: args.batch, :pos].reshape(args.batch, pos, num_heads, dim // 2, 2)
            k = (
                k.transpose(-1, -2)
                .reshape(args.batch, pos, num_heads, dim)
                .transpose(1, 2)
            )
            yield (
                k,
                v[: args.batch, :pos]
                .view(args.batch, pos, num_heads, dim)
                .transpose(1, 2),
            )

    if args.prefix_cache_dir:
        saved = shared_prefix(args.prefix_cache_dir,args.model.name,ids,canonical_kv())
        pos = args.context - 1
        for (key,val), dest_k, dest_v in zip(saved,state["attnKs"],state["attnVs"],strict=True):
            k = key.transpose(1,2).reshape(args.batch,pos,-1)
            dest_k[: args.batch, :pos].copy_(
                k.reshape(args.batch, pos, num_heads, 2, dim // 2)
                .transpose(-1, -2)
                .reshape(args.batch, pos, -1)
            )
            dest_v[:args.batch,:pos].copy_(val.transpose(1,2).reshape(args.batch,pos,-1))
    prefix_digest = cache_digest(canonical_kv())
    # Independent eager reference uses the actual weights and full prefix.
    if args.paired_reference:
        from inst_fixture import reference, sha

        if not args.prefix_cache_dir:
            parser.error("--paired-reference requires --prefix-cache-dir")
        ref = reference(
            state["model"], ids, saved, args.prefix_cache_dir, args.model.name
        )
        logits = ref["logits"].to(dae.device)
    else:
        with torch.inference_mode():
            logits = (
                state["model"](input_ids=ids.cuda(), use_cache=False, logits_to_keep=1)
                .logits[:, -1]
                .float()
            )
    expected = logits.argmax(-1)
    margins = logits.topk(2).values.diff().neg().flatten().tolist()
    build_dir = ROOT / "build/warp_factory"
    kernel = TimedKernel(build_library(build_dir / f"{args.backend}.so",
                                       program if args.backend != "vdcores" else None,
                                       merged=args.backend == "static-merged"))
    # Exercise the stock extension once, including its persisting-L2 policy.
    # The event bridge then launches the same dae2 source with the same tensors.
    reset(state, args.context - 1)
    dae.launch()
    records = []
    for i in range(args.warmup + args.repeats):
        reset(state, args.context - 1)
        torch.cuda.synchronize()
        print(f"[launch] batch {args.batch}, replay {i}", flush=True)
        dae.launch(launch_kernel=kernel)
        stamps = dae.profile[:, :2].cpu().numpy()
        compute_ms = (int(stamps[:, 1].max()) - int(stamps[:, 0].min())) * 1e-6
        elapsed = kernel.milliseconds
        actual = torch.cat(state["matLogits"], dim=1)[:args.batch, :logits.shape[1]].float()
        relative = ((actual - logits).abs().mean(1) / logits.abs().mean(1)).tolist()
        tokens = state["matTokens"][:args.batch, args.context]
        ok = torch.equal(tokens, expected) and all(x <= 0.10 for x in relative)
        records.append(dict(warmup=i < args.warmup, milliseconds=elapsed, tokens=tokens.tolist(),
                            compute_ms=compute_ms, logits_relative_mae=relative, passed=ok,
                            argmax_consistent=torch.equal(tokens, actual.argmax(-1))))
        if args.paired_reference:
            pos = args.context - 1
            keys = torch.stack(
                [
                    t[: args.batch, pos]
                    .reshape(args.batch, num_heads, dim // 2, 2)
                    .transpose(-2, -1)
                    .reshape(args.batch, num_heads, dim)
                    for t in state["attnKs"]
                ]
            ).cpu()
            values = torch.stack(
                [
                    t[: args.batch, pos].reshape(args.batch, num_heads, dim)
                    for t in state["attnVs"]
                ]
            ).cpu()
            from inst_fixture import errors

            norm_err = errors(
                state["matRMSHidden"][: args.batch].cpu(), ref["normalized"]
            )
            current = torch.stack([keys, values], dim=1)
            truth = torch.stack([ref["keys"], ref["values"]], dim=1)
            layer_errors = [
                max(errors(a.permute(1, 0, 2, 3), h.permute(1, 0, 2, 3)))
                for a, h in zip(current, truth, strict=True)
            ]
            records[-1].update(
                norm_relative_mae=norm_err,
                cache_max_layer_mae=max(layer_errors),
                logits_sha256=sha(actual),
                cache_sha256=sha(current),
                passed=ok
                and records[-1]["argmax_consistent"]
                and max(norm_err) <= 0.05
                and max(layer_errors) <= 0.10,
            )
        print(f"{elapsed:.4f} ms, tokens={tokens.tolist()}, relative MAE={relative}", flush=True)
    result = dict(backend=args.backend, reference_top_margin=margins, gpu=torch.cuda.get_device_name(),
                  gpu_uuid=str(torch.cuda.get_device_properties(0).uuid), model=args.model.name,
                  torch=torch.__version__, prefix_kv_sha256=prefix_digest, batch=args.batch, physical_tile=8, context=args.context,
                  input_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                  expected=expected.tolist(), records=records, passed=all(x["passed"] for x in records),
                  median_ms=statistics.median(x["milliseconds"] for x in records if not x["warmup"]))
    if args.paired_reference:
        result["reference_logits_sha256"] = sha(ref["logits"])
        result["reference_kind"] = "one-HF-token-on-same-KV"
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
