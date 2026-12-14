"""Match batch-one Qwen4 decode intervals across two isolated engines on one GPU."""

import argparse
import gzip
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from statistics import median

import torch
from tokenizers import Tokenizer

FACTORY = Path(__file__).resolve().parents[2] / "experiments/warp_factory"


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def prompts(model, lengths):
    encoder = Tokenizer.from_file(str(model / "tokenizer-compat/tokenizer.json"))
    rng = random.Random(126387)
    result = {}
    suffix = encoder.encode("\nThe capital of France is", add_special_tokens=False).ids
    ids = []
    for n in sorted(set(lengths)):
        while len(ids) < n:
            s = f"Record {rng.randint(10, 9999)}. The train from Paris to Lyon carries {rng.randint(60, 350)} passengers today.\n"
            ids += encoder.encode(s, add_special_tokens=False).ids
        ids = ids[: n - len(suffix)] + suffix
        result[n] = list(ids)
    return result


def engine_vllm(args, report):
    import vllm

    spec = (
        {
            "method": "ngram",
            "num_speculative_tokens": args.ngram,
            "prompt_lookup_min": 1,
            "prompt_lookup_max": 8,
        }
        if args.ngram
        else None
    )
    llm = vllm.LLM(
        speculative_config=spec,
        model=str(args.model),
        dtype="bfloat16",
        max_model_len=args.capacity,
        max_num_seqs=1,
        max_num_batched_tokens=2048,
        skip_tokenizer_init=True,
        language_model_only=True,
        enable_prefix_caching=False,
        disable_log_stats=False,
        engram_config={"cpu_offload": args.cpu_offload},
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    cfg = llm.llm_engine.vllm_config
    report.update(
        version=vllm.__version__,
        gpu_memory_utilization=args.gpu_memory_utilization,
        autotune=cfg.kernel_config.enable_flashinfer_autotune,
        speculative=cfg.speculative_config is not None,
        ngram=args.ngram,
        graph=str(cfg.compilation_config.cudagraph_mode),
        async_scheduling=cfg.scheduler_config.async_scheduling,
        kv_cache=cfg.cache_config.cache_dtype,
        prefix_cache=cfg.cache_config.enable_prefix_caching,
        cpu_offload=cfg.engram_config.cpu_offload,
        quantization=cfg.model_config.quantization,
        timing="engine first-to-last token timestamps",
    )
    params = vllm.SamplingParams(
        temperature=0, max_tokens=args.steps + 1, ignore_eos=True, detokenize=False
    )

    def run(ids):
        def sample():
            (output,) = llm.generate(
                [{"prompt_token_ids": ids}], params, use_tqdm=False
            )
            m = output.metrics
            if (
                m.num_generation_tokens != args.steps + 1
                or m.num_preemptions
                or m.last_token_ts <= m.first_token_ts
            ):
                raise RuntimeError(m)
            return list(output.outputs[0].token_ids), {
                "ms": 1000 * (m.last_token_ts - m.first_token_ts) / args.steps
            }

        return sample

    return run


def engine_warp(args, report):
    sys.path.insert(0, str(FACTORY))
    from qwen4.cuda import flow_version
    from qwen4.iteration import Decoder
    from qwen4.prefix import Rewind, restore
    from qwen4.selection import install, resolve
    from qwen4.weights import load

    with gzip.open(args.policy, "rt") as f:
        r = json.load(f)
    if r["checkpoint"] != report["checkpoint"]:
        raise ValueError("Checkpoint mismatch")
    if r.get("config", {}).get("backend", flow_version()) != flow_version():
        raise ValueError("Changed flow code since qualification")
    resolve(r, plain=args.plain_winner)
    policy = r["validation"]["policy"]
    torch.set_num_threads(4)
    w = load(args.model)
    torch.cuda.empty_cache()
    model = Decoder(
        w, max(args.capacity, 2052) if policy[0][1].get("flow") else args.capacity
    )
    if args.ngram:
        from qwen4.window import decode, options_for_window, proposal, verifier

        options = options_for_window(policy)
        widths = [w for w in (1, 2, 3, 4, 6, 8) if w <= args.ngram + 1]
        windows = verifier(model, options, widths, direct=True)
        report["placements"] = {k: v.placement for k, v in windows.items() if v}
        report["resized"] = {k: v.resized for k, v in windows.items() if v}
        report.update(
            windows=widths,
            window_options={k: v for k, v in options.items() if k != "flow"},
        )
    report.update(
        install(model, r, full_logits=bool(args.ngram), plain=args.plain_winner)
    )
    if r["validation"].get("implementation", model.lib.version) != model.lib.version:
        raise ValueError("Changed library since qualification")
    report.update(
        policy=policy,
        implementation=model.lib.version,
        backend=flow_version(),
        speculative=bool(args.ngram),
        ngram=args.ngram,
        kv_cache="bfloat16",
        cpu_offload=False,
        timing="synchronized decode wall time including final ID transfer",
    )
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    cursor = 0
    report["preparation"] = "causal snapshots" if args.prefix_bank else "inline prefill"

    def run(ids):
        nonlocal cursor
        if args.prefix_bank:
            first = [
                restore(model, args.prefix_bank, ids, report["checkpoint"], cursor)
            ]
            cursor = len(ids)
        else:
            model.reset(ids)
            first = model.run(len(ids))[-1:].tolist()
        # Trial-private state is restored before synchronization and timing.
        snap = Rewind(model, offload=True)
        if args.ngram:
            reference = model.run(args.steps).tolist()

        def sample():
            snap.rewind(model)
            if args.ngram:
                windows[max(windows)].reset()
                lookup, confidence = proposal(ids, first)
            torch.cuda.synchronize()
            start = time.perf_counter()
            begin.record()
            if args.ngram:
                tokens, commits = decode(windows, lookup, args.steps, confidence)
                end.record()
                end.synchronize()
            else:
                out = model.run(args.steps)
                end.record()
                tokens = out.tolist()
            elapsed = (time.perf_counter() - start) * 1000
            if args.ngram and tokens != reference:
                raise AssertionError("Window changed greedy sequence")
            return first + tokens, {
                **(
                    {
                        "commits": commits,
                        "exact_serial": True,
                        "confidence": confidence,
                        "support": lookup.support,
                        "unigram": lookup.unigram,
                    }
                    if args.ngram
                    else {}
                ),
                "ms": elapsed / args.steps,
                "cuda_ms": begin.elapsed_time(end) / args.steps,
            }

        return sample

    return run


@torch.inference_mode()
def main(args):
    if args.text_prompts:
        if args.prefix_bank:
            raise ValueError("Use inline prefill for independent prompts")
        encoder = Tokenizer.from_file(
            str(args.model / "tokenizer-compat/tokenizer.json")
        )
        inputs = []
        for text in json.loads(args.text_prompts.read_text()):
            ids = encoder.encode(text, add_special_tokens=False).ids
            if not ids or len(ids) + args.steps + 1 > args.capacity:
                raise ValueError("Invalid prompt length")
            inputs.append((len(ids), ids))
        if not inputs:
            raise ValueError("Provide at least one text prompt")
    else:
        inputs = prompts(args.model, args.lengths).items()
    report = {
        "engine": args.engine,
        "checkpoint": fingerprint(
            json.loads((args.model / "model.safetensors.index.json").read_text())
        ),
        "torch": torch.__version__,
        "capacity": args.capacity,
        "steps": args.steps,
        "rounds": args.rounds,
        "results": [],
    }
    run = (engine_warp if args.engine == "warp" else engine_vllm)(args, report)
    gpu = torch.cuda.get_device_properties(0)
    report.update(gpu=gpu.name, uuid=str(gpu.uuid))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for n, ids in inputs:
        sample = run(ids)
        warmup, _ = sample()
        times = []
        sequences = []
        for _ in range(args.rounds):
            tokens, metrics = sample()
            assert len(tokens) == args.steps + 1
            times.append(metrics)
            sequences.append(tokens)
        row = {
            "warmup": warmup,
            "sequences": sequences,
            "prompt": n,
            "prompt_sha256": fingerprint(ids),
            "tokens": tokens,
            "samples": times,
            "median_ms": median(t["ms"] for t in times),
            "consistent": all(y == warmup for y in sequences),
        }
        report["results"].append(row)
        print(
            args.engine, n, row["median_ms"], tokens[:5], row["consistent"], flush=True
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", choices=("vllm", "warp"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument(
        "--lengths", nargs="+", type=int, default=[16, 256, 1024, 2048, 4096, 8192]
    )
    parser.add_argument(
        "--plain-winner",
        action="store_true",
        help="Benchmark the greedy winner before testing alternative prompt endings",
    )
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--capacity", type=int, default=8448)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.94)
    parser.add_argument(
        "--text-prompts", type=Path, help="JSON array of raw text prompts"
    )
    parser.add_argument("--prefix-bank", type=Path)
    parser.add_argument("--ngram", type=int, default=0, choices=(0, 1, 2, 3, 5, 7))
    parser.add_argument("--cpu-offload", action="store_true")
    args = parser.parse_args()
    if args.policy is None:
        backend = "pipeline" if args.plain_winner else "joint"
        args.policy = FACTORY / f"results/inst-qwen4-{backend}-h100.json.gz"
    if args.plain_winner and (args.engine != "warp" or args.ngram):
        parser.error("--plain-winner is for ordinary WarpFactory greedy decode")
    if (
        min(args.lengths) < 16
        or max(args.lengths) + args.steps + 1 > args.capacity
        or min(args.rounds, args.steps) < 1
    ):
        parser.error("Invalid measurement interval")
    main(args)
