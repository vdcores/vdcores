"""Replay the upstream image conversion and context encoder on fresh observations."""

import numpy as np
import torch
from torch.utils._pytree import tree_flatten, tree_unflatten


def image_inputs(context, tokens):
    leaves, spec = tree_flatten((context, tokens))
    signature = []
    for x in leaves:
        if isinstance(x, torch.Tensor):
            signature.append((x.shape, x.dtype, x.device))
        elif isinstance(x, np.ndarray):
            # Language instructions select host-side tokenization and cached text embeddings.
            signature.append((x.shape, tuple(x.flatten().tolist())))
        else:
            signature.append(x)
    return leaves, spec, signature


class ImagePlan:
    def __init__(self, actor, encoder, leaves, spec, key):
        self.key = key
        stable = [x.contiguous().clone() if isinstance(x, torch.Tensor) else x for x in leaves]
        self.buffers = [x for x in stable if isinstance(x, torch.Tensor)]
        context, tokens = tree_unflatten(stable, spec)
        device = context["image"]["token_data"].device
        missing = actor.feature_extractor.missing_gripper_embedding

        # Initialize the upstream tokenizer, weights and compiled PointNet functions.
        # Warmup may draw from both generators. Only the actual replay consumes draws.
        state = actor.rng.get_state()
        try:
            with torch.random.fork_rng(devices=[device]):
                converted, _, _ = actor.convert_image_to_inputs(context, tokens)
                encoder(converted, missing)
        finally:
            actor.rng.set_state(state)
        self.convert = torch.cuda.CUDAGraph()
        self.convert.register_generator_state(actor.rng)
        with torch.cuda.graph(self.convert):
            self.converted, self.tokens, _ = actor.convert_image_to_inputs(context, tokens)
        self.encode = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.encode):
            self.encoded = encoder(self.converted, missing)
        self.event = torch.cuda.Event()
        self.event.record()

    def run_conversion(self, leaves):
        torch.cuda.current_stream().wait_event(self.event)
        src = (x for x in leaves if isinstance(x, torch.Tensor))
        for dst, x in zip(self.buffers, src, strict=True):
            dst.copy_(x)
        self.convert.replay()
        return self.tokens

    def run_encoder(self):
        self.encode.replay()
        return self.encoded
