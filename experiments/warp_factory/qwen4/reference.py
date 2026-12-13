"""Independent PyTorch single-position equations for the Qwen4 FP8 text model.

Uses the checkpoint's quantization scales, with E4M3 activations rounded
per 128 columns. No fused layer or custom GPU action is used here.
"""

import math

import torch
import torch.nn.functional as F

from .weights import unpack


def norm(x, gamma, d=2048):
    v = x.float().view(-1, d)
    return (
        (v * torch.rsqrt(v.square().mean(1, keepdim=True) + 1e-6) * (1 + gamma.float().view(-1, d)))
        .bfloat16()
        .flatten()
    )


def hyper(w, h, key):
    x = norm(h, w[key + ".gamma"])
    low = F.linear(x, w[key + ".down"]) / 4
    gate = F.linear(F.silu(low[:256]), w[key + ".up"]).sigmoid()
    return (gate * x).view(4, -1).mean(0), low[256:].sigmoid() * 2


def expert(w, name, ids, x):
    matrix = unpack(w[name].index_select(0, ids))
    e, n, k = matrix.shape
    blocks = x.float().reshape(-1, k // 128, 128)
    scale = blocks.abs().amax(2, keepdim=True).clamp_min(1e-10) / 448
    q = (blocks / scale).clamp(-448, 448).to(matrix.dtype).float()
    weights = matrix.float().view(e, n, -1, 128)
    dots = (weights * q.unsqueeze(1)).sum(-1)
    factors = w[name + ".sc"][ids].repeat_interleave(128, 1) * scale.transpose(1, 2)
    return (dots * factors).sum(-1).bfloat16()


def recurrent(w, k, p, raw, state):
    ring = state[k + "ring"]
    ring[p % 4] = raw[:8192]
    xs = ring[[(p + 1 + j) % 4 for j in range(4)]]
    conv = (xs.float() * w[k + "conv1d"].view(8192, 4).T.float()).sum(0)
    q, keys, v = F.silu(conv.bfloat16()).reshape(-1, 128).float().split([16, 16, 32])

    def normalized(t):
        return (t * torch.rsqrt(t.square().sum(1, keepdim=True) + 1e-6)).repeat_interleave(2, dim=0)

    q = normalized(q) / math.sqrt(128)
    keys = normalized(keys)
    a, beta = raw[12288:].chunk(2)
    decay = (-w[k + "A_log"].float().exp() * F.softplus(a.float() + w[k + "dt_bias"])).exp()
    s = state[k + "state"]
    s.mul_(decay[:, None, None])
    dv = (v - (s * keys[:, None, :]).sum(2)) * beta.sigmoid().float()[:, None]
    s.add_(dv[:, :, None] * keys[:, None, :])
    y = (s * q[:, None, :]).sum(2).bfloat16().float()
    y = (y * torch.rsqrt(y.square().mean(1, keepdim=True) + 1e-6)).bfloat16() * w[k + "norm"]
    return (y.flatten() * raw[8192:12288].float().sigmoid()).bfloat16()


def attention(w, k, p, raw, state, trig, x=None):
    q, g = raw[:8192].view(16, 512).chunk(2, dim=1)

    def rotate(x, gamma, position=p):
        d = gamma.numel()
        u = norm(x, gamma, d).view(-1, d)
        c, s = trig[position].chunk(2)
        a, b = u[:, :64].chunk(2, 1)
        return torch.cat((c * a - s * b, c * b + s * a, u[:, 64:]), 1)

    q = rotate(q, w[k + "q_norm"])
    keys = rotate(raw[8192:8704], w[k + "k_norm"])
    kv = state[k + "kv"]
    kv[p] = torch.cat((keys.flatten(), raw[8704:]))
    visible = kv[: p + 1]
    if k + "index_cache" in state:
        projected = F.linear(x, w[k + "indexer.index_qk_proj"])
        cache = state[k + "index_cache"]
        cache[p % 4] = projected[512:]
        if p % 4 == 3:
            center = cache[:4].float().mean(0).bfloat16()
            cache[4 + p // 4] = rotate(center, w[k + "indexer.k_layernorm"], p - 3)[0]
        groups = (p + 1) // 4
        if groups > 512:
            queries = rotate(projected[:512], w[k + "indexer.q_layernorm"])
            scores = (queries.float() @ cache[4 : 4 + groups].float().T).relu().sum(0) / math.sqrt(128)
            selected = scores.topk(512, sorted=False).indices
            blocks = visible[: 4 * groups].view(groups, 4, 1024)[selected]
            visible = torch.cat([blocks.flatten(0, 1), visible[4 * groups :]])
    keys, values = visible.view(-1, 2, 2, 256).unbind(1)

    def expand(x):
        return x.transpose(0, 1).repeat_interleave(8, dim=0)

    scores = (expand(keys).float() * q.float().unsqueeze(1)).sum(2).bfloat16().float() / 16
    y = (scores.softmax(1).bfloat16().float().unsqueeze(2) * expand(values).float()).sum(1)
    return (y.bfloat16() * g.sigmoid()).flatten()


def ple(w, h, tokens, state):
    p = len(tokens) - 1
    numbers = [248044, 248044] + tokens
    if numbers[-2] == 248044:
        numbers[-3] = 248044
    meta = w["meta"]
    parts = []
    for i in (0, 8):
        key = numbers[-1] * meta[0] ^ numbers[-2] * meta[1]
        if i:
            key = key ^ (numbers[-3] * meta[2])
        parts.append(key % meta[3 + i : 11 + i] + meta[19 + i : 27 + i])
    rows = w["table"].view(torch.uint8)[torch.cat(parts)].view(torch.float8_e4m3fn)
    features = rows.flatten().bfloat16() * w["table_scale"]
    both = F.linear(features, w["ple.kv"])
    keys = norm(both[:8192], w["ple.norm_key"])
    q = norm(h, w["ple.norm_query"])
    gate = (keys * q).view(4, -1).sum(1) / math.sqrt(2048)
    coef = (gate.sign() * gate.abs().clamp_min(1e-6).sqrt()).sigmoid()
    value = (coef[:, None] * both[8192:]).flatten()
    ring = state["ple_ring"]
    ring[p % 12] = norm(value, w["ple.norm_conv"])
    conv = (
        ring[[(p + 3 * i) % 12 for i in (1, 2, 3, 4)]].float() * w["ple.conv1d"].view(-1, 4).T.float()
    ).sum(0)
    return h + (value + F.silu(conv.bfloat16()))


def reference(model, tokens, state):
    w = model.buf
    p = len(tokens) - 1
    h = w["embedding"][tokens[-1]].repeat(4)
    for i in range(40):
        k = f"{i}."
        if i == 1:
            h = ple(w, h, tokens, state)
        x, injection = hyper(w, h, k + "attn")
        raw = F.linear(x, w[k + "in"])
        context = (
            recurrent(w, k, p, raw, state) if i % 4 != 3 else attention(w, k, p, raw, state, w["trig"], x)
        )
        h = h + (F.linear(context, w[k + "out"]) * injection[:, None]).flatten()
        x, injection = hyper(w, h, k + "mlp")
        router = F.linear(x, w[k + "router"])
        top, ids = router[:256].float().topk(8)
        gu = expert(w, k + "gu", ids, x)
        g, u = gu.chunk(2, 1)
        down = expert(w, k + "dn", ids, F.silu(g) * u)
        s = (down * top.softmax(0).bfloat16()[:, None]).sum(0)
        g, u = router[257:].chunk(2)
        shared = F.linear(F.silu(g) * u, w[k + "shared"]) * router[256].sigmoid()
        h = h + ((s + shared) * injection[:, None]).flatten()
    x, _ = hyper(w, h, "last")
    return F.linear(x, w["head"])


def verify(model, policy, seq):
    model.capture(policy)
    model.reset(seq)
    ref = {k: torch.zeros_like(v) for k, v in model.state.items()}
    rows = []
    for i in range(len(seq)):
        model.run(1)
        y = model.buf["logits"].float()
        z = reference(model, seq[: i + 1], ref).float()
        error = float((y - z).abs().mean() / z.abs().mean())
        score = F.cosine_similarity(y, z, 0).item()
        pred = y.argmax().item()
        expected = z.argmax().item()
        rows.append(dict(token=seq[i], expected=expected, prediction=pred, cosine=score, relative_mae=error))
        print(rows[-1], flush=True)
    return rows
