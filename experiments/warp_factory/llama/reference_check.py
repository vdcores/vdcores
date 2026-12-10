"""Compare full-prefix and one-step Hugging Face BF16 references on the saved cache."""

import argparse
import json
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixture import cache_digest, shared_prefix, token_ids


def ranks(logits):
    top = logits.float().topk(2)
    return dict(
        tokens=logits.argmax(-1).tolist(),
        indices=top.indices.tolist(),
        values=top.values.tolist(),
    )


@torch.inference_mode()
def run(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        local_files_only=True,
        device_map={"": "cuda"},
        attn_implementation="sdpa",
    ).eval()
    records = []
    for b in args.batches:
        ids = token_ids(b, 256, args.fixture_seed)
        dev = ids.cuda()
        full = model(dev, use_cache=False, logits_to_keep=1).logits[:, -1]
        pre = model(dev[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
        layers = shared_prefix(
            args.prefix_cache_dir,
            args.model.name,
            ids,
            ((l.keys, l.values) for l in pre.layers),
        )
        cache = DynamicCache(config=model.config)
        for i, (k, v) in enumerate(layers):
            cache.update(k.cuda(), v.cuda(), i)
        cached = model(
            dev[:, -1:], past_key_values=cache, use_cache=True, logits_to_keep=1
        ).logits[:, -1]
        records.append(
            dict(
                batch=b,
                fixture_seed=args.fixture_seed,
                model=args.model.name,
                prefix_kv_sha256=cache_digest(layers),
                full_prefix=ranks(full),
                cached=ranks(cached),
            )
        )
    args.output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--fixture-seed", type=int, required=True)
    p.add_argument("--prefix-cache-dir", type=Path, required=True)
    p.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8])
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
