"""Shared independent Llama 3 decode requests, in token space."""
import torch


def token_ids(batch, context=256):
    if not 1 <= batch <= 8 or not 2 <= context <= 511:
        raise ValueError("Expected 1..8 requests of 2..511 tokens each")
    # Disjoint seeds keep a request identical when it appears at a larger batch.
    return torch.stack([
        torch.cat((torch.tensor([128000]), torch.randint(
            32, 10000, (context - 1,), generator=torch.Generator().manual_seed(791 + row))))
        for row in range(batch)
    ])
