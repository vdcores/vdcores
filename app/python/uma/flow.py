"""Lower the released UMA decoder and Euler recurrence to DAE2 row tasks."""

from dataclasses import dataclass

import numpy as np
import torch
from dae.row_tasks import RowTasks, TileMask
from torch import nn
from uma.policy.masked_policy import (
    PLACEHOLDER_KEYPOINT_ID,
    PLACEHOLDER_TIME_ID,
    PRED_T_KNOWN,
)


def flow_times(start, count, device):
    if count <= 0 or not np.isfinite(start) or not 0 <= start <= 1:
        raise ValueError("expected positive timesteps_test and a start time in [0,1]")
    dt = 1.0 / count
    host, clock = start, np.float32(start)
    times = []
    while host <= PRED_T_KNOWN - dt / 2:
        times.append(clock)
        host += dt
        clock += np.float32(dt)
    return torch.tensor(times, device=device, dtype=torch.float32), dt


def mask_pair(ids, valid, live, isolate, wildcard):
    """Allowed[b,q,k], including wildcard keys and unconditional self edges."""
    keys = ids[:, None, :]
    allowed = valid[:, None, :] & ((ids[:, :, None] == keys) | (keys == wildcard))
    if isolate:
        allowed[:, live:, :live] = False
    allowed.diagonal(dim1=1, dim2=2).fill_(True)
    return allowed


@dataclass
class TokenBank:
    full_state: torch.Tensor
    state: torch.Tensor
    pred: torch.Tensor
    valid: torch.Tensor
    time: torch.Tensor
    key: torch.Tensor
    inputs: torch.Tensor
    data_start: int
    encoder: nn.Sequential
    encoder_weight: torch.Tensor
    decoder: nn.Sequential
    rows: slice


def flow_skip(item):
    pred, valid = (item[k].flatten(1) for k in ("pred_mask", "valid_mask"))
    return int((~(valid | pred).any(dim=0)).int().cumprod(0).sum().item())


def token_bank(dec, obs, name, embeddings, offset, skip=None, align_projection=False):
    item = obs[name]
    data = item["token_data"]
    b, t = data.shape[:2]
    points = data.shape[2] if name == "flow" else 1
    r, c = t * points, data.shape[-1]
    # State is private to one solve. Rows with pred=False must survive every step.
    full_state = data.contiguous().clone()
    state = full_state.view(b, r, c)
    pred = item["pred_mask"].reshape(b, r).contiguous()
    valid = item["valid_mask"].reshape(b, r)
    mean = obs[name + "_mean"]
    anchor = (
        mean.reshape(b, 1, points, mean.shape[-1])
        .expand(-1, t, -1, -1)
        .reshape(b, r, mean.shape[-1])
    )
    if name == "action" and dec.hide_current_pose:
        anchor = torch.zeros_like(anchor)
    pos = (
        dec.absolute_times_full_embedding[:, None]
        .expand(-1, points, -1)
        .reshape(r, dec.absolute_times_full_embedding.shape[-1])
    )
    time = dec.absolute_times_full[:, None].expand(-1, points).reshape(1, r).expand(b, -1)
    if name == "flow":
        key = torch.arange(points, device=data.device).repeat(t).expand(b, -1)
    else:
        key = torch.full_like(time, PLACEHOLDER_KEYPOINT_ID)
    # Globally invalid, unpredicted history cannot be read by another row.
    # Its finite self path only affects its own hidden state, which is discarded.
    # Remove a contiguous prefix so retained rows remain ordinary strided views.
    if name == "flow" and r:
        if skip is None:
            skip = flow_skip(item)
        state, pred, valid = state[:, skip:], pred[:, skip:].contiguous(), valid[:, skip:]
        time, key = time[:, skip:], key[:, skip:]
        anchor, pos = anchor[:, skip:], pos[skip:]
        r -= skip
    # All inputs except the evolving data columns are fixed before the first step.
    clock = torch.where(
        pred[None, :, :, None], embeddings[:, None, None, :], dec.pred_t_known_embedding
    )
    steps = embeddings.shape[0]
    inputs = torch.cat(
        (
            clock,
            anchor.expand(steps, -1, -1, -1),
            state.expand(steps, -1, -1, -1),
            pos.expand(steps, b, -1, -1),
        ),
        dim=-1,
    )
    encoder = getattr(dec, name + "_encoder")
    encoder_weight = encoder[0].weight
    # TMA accepts 16-byte row strides. A zero feature and a zero weight leave the dot unchanged.
    pad = -inputs.shape[-1] % 4
    if align_projection and r >= 32 and pad:
        inputs = nn.functional.pad(inputs, (0, pad))
        encoder_weight = nn.functional.pad(encoder_weight, (0, pad))
    return TokenBank(
        full_state,
        state,
        pred,
        valid,
        time,
        key,
        inputs,
        clock.shape[-1] + anchor.shape[-1],
        encoder,
        encoder_weight,
        getattr(dec, name + "_decoder"),
        slice(offset, offset + r),
    )


def residual_projection(tasks, src, proj, base, out, intermediate, mask, selected, other):
    if isinstance(tasks, RowTasks):
        tasks.linear(src, proj.weight, proj.bias, out, residual=(base, mask, selected, other))
    else:
        tasks.linear(src, proj.weight, proj.bias, intermediate)
        tasks.combine(base, intermediate, out, mask, selected, other)


class Block:
    def __init__(self, module, condition, qkv):
        att = module.attention
        if (
            att.head_dim != 32
            or not isinstance(module.mlp.act, nn.GELU)
            or module.mlp.act.approximate != "none"
        ):
            raise ValueError("expected UMA's 32-channel attention and exact GELU")
        self.block = module
        self.weight = torch.cat([p.weight for p in (att.q_proj, att.k_proj, att.v_proj)])
        self.bias = torch.cat([p.bias for p in (att.q_proj, att.k_proj, att.v_proj)])
        self.qkv = qkv
        self.predicted = module.adaLN_modulation(condition).reshape(len(condition), 6, -1)
        self.known = module.adaLN_modulation_unmasked.reshape(6, -1)

    def emit(self, tasks, x, scratch, mask, index, step, query_rows, key_rows, kv_only=False):
        _, r, d = x.shape
        y, att, resid, hidden = [a[:, :r] for a in scratch]
        predicted, known = self.predicted[step], self.known
        m = self.block
        tasks.norm(x, y, m.pre_norm_src, mask, (predicted[1], predicted[0]), (known[1], known[0]))
        packed = self.qkv.ndim == 4

        def tiles(rows):
            return self.qkv[:, :, rows.start // 64 : (rows.stop + 63) // 64]

        qs = tiles(query_rows) if packed else self.qkv[:, query_rows]
        tasks.linear(y, self.weight, self.bias, qs)
        if kv_only:
            return
        if packed:
            q = qs[:, : d // 32]
            _, k, v = tiles(key_rows).chunk(3, dim=1)
        else:
            q = qs[:, :, :d]
            _, k, v = self.qkv[:, key_rows].split(d, dim=2)
        tasks.attention(
            q,
            k,
            v,
            att,
            index,
            m.attention.scale,
            tf32=torch.get_float32_matmul_precision() != "highest",
        )
        residual_projection(tasks, att, m.attention.proj, x, resid, y, mask, predicted[2], known[2])
        tasks.norm(resid, y, m.norm2, mask, (predicted[4], predicted[3]), (known[4], known[3]))
        tasks.linear(y, m.mlp.fc1.weight, m.mlp.fc1.bias, hidden, "gelu")
        residual_projection(tasks, hidden, m.mlp.fc2, resid, resid, y, mask, predicted[5], known[5])
        return resid


@torch.no_grad()
def lower_flow(
    dec,
    context,
    obs,
    start,
    count,
    *,
    cache_context=True,
    velocity_clip=None,
    task_factory=RowTasks,
    mask_factory=TileMask,
    skip=None,
    times_dt=None,
    initialized=None,
):
    """Lower one solve. The reference benchmark supplies equivalent PyTorch tasks."""
    features, context_ids, context_valid = context
    if dec.training or not dec.is_flow_matching:
        raise ValueError("lower_flow expects an evaluation-mode flow-matching decoder")
    b, c, d = features.shape
    times, dt = flow_times(start, count, features.device) if times_dt is None else times_dt
    if not len(times):
        return obs, [], 0, 0
    embeddings = dec.pred_t_encoding.compute_embedding_with_position(times.clamp(1e-5, 1.0 - 1e-5))
    condition = dec.pred_t_condition_net(embeddings)
    cls, cls_time, cls_key, cls_pred, cls_valid = dec.tokenize_cls(b)
    live = cls.shape[1]
    banks = {}
    for name in ("flow", "action"):
        bank = token_bank(dec, obs, name, embeddings, live, skip, task_factory is RowTasks)
        banks[name] = bank
        live = bank.rows.stop
    rows = list(banks.values())
    total = live + c
    pred = torch.cat((cls_pred, *(s.pred for s in rows), torch.zeros_like(context_valid)), 1)
    valid = torch.cat((cls_valid, *(s.valid for s in rows), context_valid), 1)
    key = torch.cat((cls_key, *(s.key for s in rows), context_ids), 1)
    time = torch.cat(
        (cls_time, *(s.time for s in rows), torch.full_like(context_ids, PLACEHOLDER_TIME_ID)), 1
    )
    use_cache = cache_context and dec.isolate_context and c > 0
    packed = (
        getattr(task_factory, "packed_qkv", False)
        and torch.get_float32_matmul_precision() != "highest"
    )
    gap = (-live) % 64 if packed and use_cache else 0
    context_start = live + gap
    dynamic = live if use_cache else total
    dynamic_pred = pred[:, :dynamic].contiguous()
    context_pred = pred[:, live:].contiguous()
    live_masks, context_masks = [], []
    for ids, wildcard in ((key, PLACEHOLDER_KEYPOINT_ID), (time, PLACEHOLDER_TIME_ID)):
        allowed = mask_pair(ids, valid, live, dec.isolate_context, wildcard)
        live_allowed = allowed[:, :dynamic]
        if gap:
            padding = live_allowed.new_zeros(b, dynamic, gap)
            live_allowed = torch.cat(
                (live_allowed[:, :, :live], padding, live_allowed[:, :, live:]), 2
            )
        live_masks.append(mask_factory(live_allowed))
        if use_cache:
            context_masks.append(mask_factory(allowed[:, live:, live:]))

    def empty(r, width):
        return features.new_empty(b, r, width)

    def qkv():
        if packed:
            # Tail keys have zero V and a false mask bit. The context prefix starts
            # at a tile boundary and the logical decoder keeps its original rows.
            return features.new_empty(b, 3 * (d // 32), (total + gap + 63) // 64, 2048)
        return empty(total, 3 * d)

    blocks = []
    shared_qkv = None if use_cache else qkv()
    for pair in zip(dec.layers_keypoint, dec.layers_time, strict=True):
        for m in pair:
            blocks.append(Block(m, condition, qkv() if use_cache else shared_qkv))
    length = max(dynamic, c)
    scratch = (
        empty(length, d),
        empty(length, d),
        empty(length, d),
        empty(length, blocks[0].block.mlp.fc1.out_features),
    )
    tasks = task_factory()
    if use_cache:
        x = features
        for i, block in enumerate(blocks):
            x = block.emit(
                tasks,
                x,
                scratch,
                context_pred,
                context_masks[i % 2],
                0,
                slice(context_start, total + gap),
                slice(context_start, total + gap),
                kv_only=i == len(blocks) - 1,
            )
    prefix = len(tasks.tasks)
    initial = empty(dynamic, d)
    initial[:, : cls.shape[1]].copy_(cls)
    if not use_cache:
        initial[:, live:].copy_(features)
    inner = empty(max(s.state.shape[1] for s in rows), dec.action_encoder[0].out_features)
    velocity = {name: torch.empty_like(s.state) for name, s in banks.items()}
    for step in range(len(times)):
        for bank in rows:
            n, width = bank.state.shape[1:]
            inputs = bank.inputs[step]
            tasks.combine(None, bank.state, inputs[:, :, bank.data_start : bank.data_start + width])
            mlp(
                tasks,
                bank.encoder,
                inputs,
                inner[:, :n],
                initial[:, bank.rows],
                bank.encoder_weight,
            )
        x = initial
        for i, block in enumerate(blocks):
            x = block.emit(
                tasks,
                x,
                scratch,
                dynamic_pred,
                live_masks[i % 2],
                step,
                slice(0, dynamic),
                slice(0, total + gap),
            )
        for name, bank in banks.items():
            mlp(
                tasks,
                bank.decoder,
                x[:, bank.rows],
                inner[:, : bank.state.shape[1]],
                velocity[name],
            )
            tasks.combine(
                bank.state,
                velocity[name],
                bank.state,
                bank.pred,
                dt,
                value_clip=velocity_clip,
            )
    if initialized is not None:
        # Parts of these storages are both initialized by the caller and written by the VM.
        initialized.extend(
            [initial, *(bank.full_state for bank in rows), *(bank.inputs for bank in rows)]
        )
    out = dict(obs)
    for name, bank in banks.items():
        out[name] = dict(obs[name], token_data=bank.full_state)
    return out, tasks.tasks, prefix, len(times)


def mlp(tasks, layers, x, inner, out, first_weight=None):
    first, act, second = layers
    if not isinstance(act, nn.ReLU):
        raise TypeError("expected a ReLU token encoder/decoder")
    tasks.linear(
        x, first.weight if first_weight is None else first_weight, first.bias, inner, "relu"
    )
    tasks.linear(inner, second.weight, second.bias, out)
