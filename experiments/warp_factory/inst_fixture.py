"""Byte-paired HF prefix and single-token reference for compiled and native runs."""

import hashlib
import os
from pathlib import Path
import tempfile

import torch
from transformers import DynamicCache

from fixture import cache_digest, shared_prefix


def sha(tensor):
    return hashlib.sha256(
        tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    ).hexdigest()


@torch.inference_mode()
def prepare(model, ids, directory, snapshot):
    device = model.model.embed_tokens.weight.device
    output = model(ids[:, :-1].to(device), use_cache=True, logits_to_keep=1)
    layers = [(layer.keys, layer.values) for layer in output.past_key_values.layers]
    saved = shared_prefix(directory, snapshot, ids, layers)
    del layers, output
    return saved, reference(model, ids, saved, directory, snapshot)


@torch.inference_mode()
def reference(model, ids, saved, directory, snapshot):
    prefix_sha = cache_digest(saved)
    key = hashlib.sha256(
        f"inst-v1|{snapshot}|{sha(ids)}|{prefix_sha}".encode()
    ).hexdigest()
    directory = Path(directory)
    path = directory / f"reference-{key}.pt"
    if not path.exists():
        device = model.model.embed_tokens.weight.device
        cache = DynamicCache(
            [(k.to(device), v.to(device)) for k, v in saved], config=model.config
        )
        out = model(
            ids[:, -1:].to(device),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            output_hidden_states=True,
        )
        result = dict(
            prefix_sha=prefix_sha,
            input_sha=sha(ids),
            snapshot=snapshot,
            logits=out.logits[:, -1].detach().float().cpu(),
            normalized=out.hidden_states[-1][:, -1].detach().cpu(),
            keys=torch.stack([l.keys[:, :, -1] for l in cache.layers]).cpu(),
            values=torch.stack([l.values[:, :, -1] for l in cache.layers]).cpu(),
        )
        with tempfile.NamedTemporaryFile(dir=directory) as tmp:
            torch.save(result, tmp)
            tmp.flush()
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                pass
    obj = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    if (
        obj["prefix_sha"] != prefix_sha
        or obj["input_sha"] != sha(ids)
        or obj["snapshot"] != snapshot
    ):
        raise ValueError("Mismatched HF prefix/reference snapshot")
    return obj


def errors(output, reference):
    output, reference = output.float(), reference.float()
    return (
        output.sub(reference).abs().flatten(1).mean(1)
        / reference.abs().flatten(1).mean(1).clamp_min(1e-12)
    ).tolist()
