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

    llm = vllm.LLM(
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
        gpu_memory_utilization=0.94,
    )
    cfg = llm.llm_engine.vllm_config
    report.update(
        version=vllm.__version__,
        autotune=cfg.kernel_config.enable_flashinfer_autotune,
        speculative=cfg.speculative_config is not None,
        graph=str(cfg.compilation_config.cudagraph_mode),
        async_scheduling=cfg.scheduler_config.async_scheduling,
        kv_cache=cfg.cache_config.cache_dtype,
        prefix_cache=cfg.cache_config.enable_prefix_caching,
        cpu_offload=cfg.engram_config.cpu_offload,
        quantization=cfg.model_config.quantization,
        timing="engine first-to-last token timestamps",
    )
    params = vllm.SamplingParams(temperature=0, max_tokens=args.steps + 1, ignore_eos=True, detokenize=False)

    def run(ids):
        def sample():
            (output,) = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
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
    from qwen4.runtime import Decoder
    from qwen4.weights import load

    with gzip.open(args.policy, "rt") as f:
        r = json.load(f)
    if r["checkpoint"] != report["checkpoint"]:
        raise ValueError("Checkpoint mismatch")
    policy = r["validation"]["policy"]
    torch.set_num_threads(4)
    model = Decoder(load(args.model), args.capacity)
    model.install(policy)
    if r["validation"].get("implementation", model.lib.version) != model.lib.version:
        raise ValueError("Changed library since qualification")
    report.update(
        policy=policy,
        implementation=model.lib.version,
        kv_cache="bfloat16",
        cpu_offload=False,
        timing="synchronized decode wall time including final ID transfer",
    )
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def run(ids):
        model.reset(ids)
        first = model.run(len(ids))[-1:].tolist()
        snap = {k: t.clone() for k, t in model.state.items()}

        def sample():
            for k, t in snap.items():
                model.state[k].copy_(t)
            model.pos = len(ids)
            torch.cuda.synchronize()
            start = time.perf_counter()
            begin.record()
            out = model.run(args.steps)
            end.record()
            tokens = out.tolist()
            elapsed = (time.perf_counter() - start) * 1000
            return first + tokens, {
                "ms": elapsed / args.steps,
                "cuda_ms": begin.elapsed_time(end) / args.steps,
            }

        return sample

    return run


@torch.inference_mode()
def main(args):
    inputs = prompts(args.model, args.lengths)
    report = dict(
        engine=args.engine,
        checkpoint=fingerprint(json.loads((args.model / "model.safetensors.index.json").read_text())),
        torch=torch.__version__,
        capacity=args.capacity,
        steps=args.steps,
        rounds=args.rounds,
        results=[],
    )
    run = (engine_warp if args.engine == "warp" else engine_vllm)(args, report)
    gpu = torch.cuda.get_device_properties(0)
    report.update(gpu=gpu.name, uuid=str(gpu.uuid))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for n, ids in inputs.items():
        sample = run(ids)
        warmup, _ = sample()
        times = []
        sequences = []
        for _ in range(args.rounds):
            tokens, metrics = sample()
            assert len(tokens) == args.steps + 1
            times.append(metrics)
            sequences.append(tokens)
        row = dict(
            warmup=warmup,
            sequences=sequences,
            prompt=n,
            prompt_sha256=fingerprint(ids),
            tokens=tokens,
            samples=times,
            median_ms=median(t["ms"] for t in times),
            consistent=all(y == warmup for y in sequences),
        )
        report["results"].append(row)
        print(args.engine, n, row["median_ms"], tokens[:5], row["consistent"], flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", choices=("vllm", "warp"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=FACTORY / "results/inst-qwen4-converged-h100.json.gz")
    parser.add_argument("--lengths", nargs="+", type=int, default=[16, 256, 1024, 2048, 4096, 8192])
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--capacity", type=int, default=8448)
    parser.add_argument("--cpu-offload", action="store_true")
    args = parser.parse_args()
    if (
        min(args.lengths) < 16
        or max(args.lengths) + args.steps + 1 > args.capacity
        or min(args.rounds, args.steps) < 1
    ):
        parser.error("Invalid measurement interval")
    main(args)
