"""Greedy text completion with the WarpFactory Qwen4-35B-A3B-FP8 graph."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

FACTORY = Path(__file__).resolve().parents[3] / "experiments/warp_factory"
sys.path.insert(0, str(FACTORY))
from qwen4.runtime import Decoder
from qwen4.weights import load

DEFAULT = FACTORY / "results/inst-qwen4-converged-h100.json.gz"


def read_policy(path, model):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as stream:
        report = json.load(stream)
    index = json.loads((model / "model.safetensors.index.json").read_text())
    fingerprint = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()
    if fingerprint != report["checkpoint"]:
        raise ValueError("Wrong checkpoint index for this policy")
    return report["validation"]["policy"]


def generate(decoder, ids, count, stop):
    """Consume all prompt tokens before measuring the continuation."""
    if count < 1 or not ids or len(ids) + count - 1 > decoder.capacity:
        raise ValueError("Invalid request length")
    decoder.reset(ids)
    first = decoder.run(len(ids))[-1:].tolist()
    remaining = count - 1
    if first[0] in stop or remaining == 0:
        return first, 0.0
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    begin.record()
    if not stop:
        tail = decoder.run(remaining)
        end.record()
        end.synchronize()
        result = first + tail.tolist()
    else:
        result = first
        for _ in range(remaining):
            token = decoder.run(1)
            end.record()
            result.append(token.item())
            if result[-1] in stop:
                break
        end.synchronize()
    return result, begin.elapsed_time(end)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer-compat/tokenizer.json"))
    ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    capacity = args.capacity or len(ids) + args.max_new_tokens - 1
    if not ids or args.max_new_tokens < 1 or not len(ids) + args.max_new_tokens - 1 <= capacity <= 131072:
        raise ValueError("Provide text and a continuation within the cache limit")
    policy = [[0, {}]] if args.split else read_policy(args.policy, args.model)
    model = Decoder(load(args.model), capacity)
    model.install(policy)
    stop = set() if args.ignore_eos else {248044, 248046}
    tokens, elapsed = generate(model, ids, args.max_new_tokens, stop)
    print(tokenizer.decode(tokens, skip_special_tokens=True))
    count = len(tokens) - 1
    print(f"prompt={len(ids)} generated={len(tokens)} timed_decode={count}", file=sys.stderr)
    if count:
        print(
            f"{elapsed / count:.4f} ms/decode token, {1000 * count / elapsed:.1f} tokens/s", file=sys.stderr
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--policy", type=Path, default=DEFAULT)
    parser.add_argument("--split", action="store_true", help="Run the split control schedule")
    parser.add_argument("--ignore-eos", action="store_true", help="Avoid per-token host synchronization")
    main(parser.parse_args())
