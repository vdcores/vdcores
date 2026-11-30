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

    return create_block_mask(
        mask, b, None, r, k, device=allowed.device, BLOCK_SIZE=TorchTasks.block_size
    )


class TorchTasks:
    """Same cached rows and loop operands using cuBLAS, FlexAttention and Inductor."""

    sort_rows = True
    block_size = 64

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
    def norm(x, out, layer, mask, predicted, known, *, row_order=None):
        if row_order is not None:
            x = x.gather(1, row_order[..., None].expand_as(x))
            mask = mask.gather(1, row_order)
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
        value = result.transpose(1, 2).flatten(2)
        order = getattr(mask, "inverse", None)
        if order is None:
            out.copy_(value)
        else:
            restore_rows(out, value, order)


@torch.compile(dynamic=True)
def restore_rows(out, value, order):
    out.copy_(value.gather(1, order[..., None].expand_as(out)))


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


@torch.compile(dynamic=True)
def scaled_norm(x, out, layer, mask, pred, known, order):
    if order is not None:
        x = x.gather(1, order[..., None].expand_as(x))
        mask = mask.gather(1, order)
    scale, shift = (torch.where(mask[..., None], p, k) for p, k in zip(pred, known, strict=True))
    out.copy_((layer(x) * (1 + scale) + shift) * 512.0)


@torch.compile(dynamic=True)
def scaled_gelu(out, prod, bias):
    out.copy_(torch.nn.functional.gelu(prod * (2.0**-23) + bias) * 512.0)


@torch.compile(dynamic=True)
def scaled_qkv(out, prod, bias):
    v = prod * (2.0**-23) + bias
    out.copy_(((v.contiguous().view(torch.int32) & -8192).view(torch.float32)) * 512.0)


@torch.compile(dynamic=True)
def scaled_residual(out, prod, bias, base, mask, a, b):
    v = prod * (2.0**-23) + bias
    out.copy_(base + v * torch.where(mask[..., None], a, b))


@torch.compile(dynamic=True)
def scaled_restore(out, value, order):
    if order is not None:
        value = value.gather(1, order[..., None].expand_as(out))
    out.copy_(value)


class ScaledTorchTasks(TorchTasks):
    scaled_graph = True

    def __init__(self):
        super().__init__()
        self.weights = {}

    def norm(self, x, out, layer, mask, p, k, *, row_order=None):
        self.tasks.append(partial(scaled_norm, x, out, layer, mask, p, k, row_order))

    def projection(self, x, w, out, epi, args):
        wh = self.weights[w, 0]

        def project():
            if len(x) == 1:
                v = torch.mm(x[0], wh.T, out_dtype=torch.float32)[None]
            else:
                v = torch.bmm(x, wh.T.expand(len(x), -1, -1), out_dtype=torch.float32)
            epi(out, v, *args)

        self.tasks.append(project)

    def linear(self, x, w, bias, out, activation=None):
        if x.dtype != torch.float16:
            return super().linear(x, w, bias, out, activation)
        self.projection(x, w, out, scaled_gelu if activation == "gelu" else scaled_qkv, (bias,))

    def gated(self, x, w, bias, base, out, mask, selected, other):
        self.projection(x, w, out, scaled_residual, (bias, base, mask, selected, other))

    def attention(self, q, k, v, out, mask, scale=None, tf32=False):
        def run():
            def heads(x):
                return x.unflatten(-1, (-1, 32)).transpose(1, 2)

            result = compiled_flex(
                heads(q),
                heads(k),
                heads(v),
                block_mask=mask,
                scale=(32.0**-0.5 if scale is None else scale) * (2.0**-18),
            )
            scaled_restore(out, result.transpose(1, 2).flatten(2), getattr(mask, "inverse", None))

        self.tasks.append(run)
