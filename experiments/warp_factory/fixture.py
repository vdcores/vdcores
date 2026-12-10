"""Shared independent Llama 3 decode requests, in token space."""
import hashlib
import os
from pathlib import Path
import tempfile

import torch


def token_ids(batch, context=256, seed=791):
    if not 1 <= batch <= 8 or not 2 <= context <= 511:
        raise ValueError("Expected 1..8 requests of 2..511 tokens each")
    # Disjoint seeds keep a request identical when it appears at a larger batch.
    return torch.stack([
        torch.cat((torch.tensor([128000]), torch.randint(
            32, 10000, (context - 1,), generator=torch.Generator().manual_seed(seed + row))))
        for row in range(batch)
    ])


def cache_digest(layers):
    """Digest the logical BF16 K/V tensors in canonical HF axis order."""
    digest = hashlib.sha256()
    for key, value in layers:
        for tensor in (key, value):
            data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
            digest.update(data)
    return digest.hexdigest()


def shared_prefix(directory, snapshot, ids, layers):
    """Pin exact HF prefix bytes across independent benchmark processes.

    BF16 prefill can select different reductions. Materialization, transport
    and the digest run outside the step timer.
    """
    layers = tuple(layers)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    inputs = hashlib.sha256(ids.contiguous().numpy().tobytes()).hexdigest()
    key = hashlib.sha256(f"v1|{snapshot}|{inputs}".encode()).hexdigest()
    path = directory / f"{key}.pt"
    if not path.exists():
        data = [(k.detach().contiguous().cpu(), v.detach().contiguous().cpu()) for k, v in layers]
        with tempfile.NamedTemporaryFile(dir=directory) as tmp:
            torch.save(dict(snapshot=snapshot, inputs=inputs, kv=data), tmp)
            tmp.flush()
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                pass
    record = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if record["snapshot"] != snapshot or record["inputs"] != inputs:
        raise ValueError(f"Wrong checkpoint or request IDs in {path}")
    _, heads, _, head_dim = layers[0][0].shape
    shape = (ids.size(0), heads, ids.size(1) - 1, head_dim)
    data = record["kv"]
    if len(data) != len(layers) or any(
        t.shape != shape or t.dtype != torch.bfloat16 for pair in data for t in pair
    ):
        raise ValueError(f"Unexpected prefix tensors in {path}")
    return data
