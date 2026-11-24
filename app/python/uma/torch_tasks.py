"""Equivalent cuBLAS, FlexAttention and Inductor operations for the CUDA graph control."""

from functools import partial, wraps

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


def record(fn):
    @wraps(fn)
    def append(self, *args, **kwargs):
        self.tasks.append(partial(fn, *args, **kwargs))

    return append


compiled_flex = torch.compile(flex_attention, dynamic=True)


def flex_mask(allowed):
    b, r, k = allowed.shape

    def mask(batch, head, row, key):
        return allowed[batch, row, key]

    return create_block_mask(mask, b, None, r, k, device=allowed.device)


class TorchTasks:
    """Same cached rows and loop operands using cuBLAS, FlexAttention and Inductor."""

    def __init__(self):
        self.tasks = []

    @record
    def linear(x, weight, bias, out, activation=None):
        if x.shape[0] == 1:
            torch.addmm(bias, x[0], weight.T, out=out[0])
        else:
            torch.baddbmm(bias, x, weight.T.expand(x.shape[0], -1, -1), out=out)
        if activation == "relu":
            out.relu_()
        elif activation == "gelu":
            torch.ops.aten.gelu.out(out, out=out)

    @record
    @torch.compile(dynamic=True)
    def norm(x, out, layer, mask, predicted, known):
        scale, shift = (
            torch.where(mask[..., None], p, k) for p, k in zip(predicted, known, strict=True)
        )
        out.copy_(layer(x) * (1 + scale) + shift)

    def combine(self, base, value, out, mask=None, selected=1.0, other=0.0, *, value_clip=None):
        if base is None:
            self.tasks.append(partial(out.copy_, value))
        elif isinstance(selected, torch.Tensor):
            self.tasks.append(partial(gated_residual, base, value, out, mask, selected, other))
        else:
            self.tasks.append(partial(masked_euler, base, value, out, mask, selected, value_clip))

    @record
    def attention(q, k, v, out, mask, scale=None, tf32=False):
        def heads(x):
            return x.unflatten(-1, (-1, 32)).transpose(1, 2)

        result = compiled_flex(heads(q), heads(k), heads(v), block_mask=mask, scale=scale)
        out.copy_(result.transpose(1, 2).flatten(2))


@torch.compile(dynamic=True)
def gated_residual(base, value, out, mask, selected, other):
    out.copy_(base + torch.where(mask[..., None], selected, other) * value)


@torch.compile(dynamic=True)
def masked_euler(base, value, out, mask, dt, value_clip):
    if value_clip is not None:
        value = value.clamp(*value_clip)
    out.copy_(torch.where(mask[..., None], base + dt * value, base))


def run_torch(tasks):
    for op in tasks:
        op()
