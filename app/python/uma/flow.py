"""Lower the released UMA decoder and Euler recurrence to DAE2 row tasks."""

from dataclasses import dataclass

import numpy as np
import torch
from dae.row_tasks import RowTasks, TileMask, _bits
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
    inputs: torch.Tensor | None
    data_start: int
    encoder: nn.Sequential
    encoder_weight: torch.Tensor
    decoder: nn.Sequential
    rows: slice
    folded: tuple | None = None


def flow_skip(item):
    pred, valid = (item[k].flatten(1) for k in ("pred_mask", "valid_mask"))
    return int((~(valid | pred).any(dim=0)).int().cumprod(0).sum().item())


def token_bank(
    dec,
    obs,
    name,
    embeddings,
    offset,
    skip=None,
    align_projection=False,
    weights=None,
    resident=None,
    start=None,
    folded=None,
):
    item = obs[name]
    data = item["token_data"]
    b, t = data.shape[:2]
    points = data.shape[2] if name == "flow" else 1
    r, c = t * points, data.shape[-1]
    # State is private to one solve. Rows with pred=False must survive every step.
    full_state = (
        torch.empty_like(data, memory_format=torch.contiguous_format)
        if resident
        else data.contiguous().clone()
    )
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
    time = (
        dec.absolute_times_full[:, None].expand(-1, points).reshape(1, r).expand(b, -1)
    )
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
        state, pred, valid = (
            state[:, skip:],
            pred[:, skip:].contiguous(),
            valid[:, skip:],
        )
        time, key = time[:, skip:], key[:, skip:]
        anchor, pos = anchor[:, skip:], pos[skip:]
        r -= skip
    steps, clock_width = embeddings.shape
    anchor_width = mean.shape[-1]
    position_width = pos.shape[-1]
    data_start = clock_width + anchor_width
    width = data_start + c + position_width
    encoder = getattr(dec, name + "_encoder")
    encoder_weight = encoder[0].weight
    # TMA accepts 16-byte row strides. Padding the operand and weights preserves the dot.
    alignment = 64 if encoder[0].out_features == 768 else 4
    pad = -width % alignment if align_projection and r >= 16 else 0
    if pad:
        encoder_weight = (
            weights[name]
            if weights is not None
            else nn.functional.pad(encoder_weight, (0, pad))
        )
    if resident is not None:
        program, rng = resident
        inputs = None if folded else data.new_empty(steps, b, r, width + pad)
        program._add(
            "OP_FLOW_NOISE",
            (
                data,
                rng[2 if name == "flow" else 1],
                full_state,
                item["valid_mask"],
                item["pred_mask"],
            ),
            [b, t * points, c, _bits(start)],
        )
        if folded:
            program.idle(["OP_FLOW_INPUTS"], data.device)
        else:
            program._add(
                "OP_FLOW_INPUTS",
                (
                    pred,
                    mean,
                    inputs,
                    embeddings,
                    dec.pred_t_known_embedding,
                    dec.absolute_times_full_embedding,
                ),
                [
                    b,
                    r,
                    width + pad,
                    steps,
                    clock_width,
                    anchor_width,
                    c,
                    points,
                    (skip or 0) if name == "flow" else 0,
                    position_width,
                    int(name == "action" and dec.hide_current_pose),
                ],
            )
    else:
        clock = torch.where(
            pred[None, :, :, None],
            embeddings[:, None, None, :],
            dec.pred_t_known_embedding,
        )
        inputs = torch.cat(
            (
                clock,
                anchor.expand(steps, -1, -1, -1),
                state.expand(steps, -1, -1, -1),
                pos.expand(steps, b, -1, -1),
            ),
            dim=-1,
        )
        if pad:
            inputs = nn.functional.pad(inputs, (0, pad))
    return TokenBank(
        full_state,
        state,
        pred,
        valid,
        time,
        key,
        inputs,
        data_start,
        encoder,
        encoder_weight,
        getattr(dec, name + "_decoder"),
        slice(offset, offset + r),
        (*folded, mean, points, skip or 0) if folded else None,
    )


def residual_projection(
    tasks, src, proj, base, out, intermediate, mask, selected, other, gates
):
    if getattr(tasks, "scaled_graph", False) and src.dtype == torch.float16:
        tasks.gated(src, proj.weight, proj.bias, base, out, mask, selected, other)
        return
    if isinstance(tasks, RowTasks):
        tasks.linear(
            src,
            proj.weight,
            proj.bias,
            out,
            residual=(base, mask, selected, other),
            gates=gates,
        )
    else:
        tasks.linear(src, proj.weight, proj.bias, intermediate)
        tasks.combine(base, intermediate, out, mask, selected, other)


class Block:
    def __init__(self, module, condition, scaled=False):
        att = module.attention
        if (
            att.head_dim != 32
            or not isinstance(module.mlp.act, nn.GELU)
            or module.mlp.act.approximate != "none"
        ):
            raise ValueError("expected UMA's 32-channel attention and exact GELU")
        self.block = module
        self.weight = torch.cat(
            [p.weight for p in (att.q_proj, att.k_proj, att.v_proj)]
        )
        self.bias = torch.cat([p.bias for p in (att.q_proj, att.k_proj, att.v_proj)])
        self.predicted = module.adaLN_modulation(condition).reshape(
            len(condition), 6, -1
        )
        self.known = module.adaLN_modulation_unmasked.reshape(6, -1)

        self.gates = {
            i: torch.stack(
                (self.known[i].expand_as(self.predicted[:, i]), self.predicted[:, i]), 1
            )
            for i in (2, 5)
        }
        self.affines = {}
        if scaled:
            for index, layer in ((0, module.pre_norm_src), (3, module.norm2)):
                scale = 1 + self.predicted[:, index + 1]
                fixed = 1 + self.known[index + 1]
                self.affines[index] = (
                    layer.weight * scale * 512,
                    (layer.bias * scale + self.predicted[:, index]) * 512,
                    layer.weight * fixed * 512,
                    (layer.bias * fixed + self.known[index]) * 512,
                )

    def folded(self, index, step):
        p1, p2, k1, k2 = self.affines[index]
        return p1[step], p2[step], k1, k2

    def emit(
        self,
        tasks,
        qkv,
        x,
        scratch,
        mask,
        index,
        step,
        query_rows,
        key_rows,
        kv_only=False,
    ):
        _, r, d = x.shape
        y, att, resid, hidden = [a[:, :r] for a in scratch]
        predicted, known = self.predicted[step], self.known
        m = self.block
        scatter = getattr(index, "scatter_mask", None)
        options = {"scatter_mask": scatter} if scatter is not None else {}
        if getattr(index, "row_order", None) is not None:
            options = {"row_order": index.row_order}
        tasks.norm(
            x,
            y,
            m.pre_norm_src,
            mask,
            (predicted[1], predicted[0]),
            (known[1], known[0]),
            **options,
        )
        narrow = qkv.dtype == torch.float16 and qkv.ndim == 4
        if narrow:
            tasks.narrow_norm(self.folded(0, step))
        packed = qkv.ndim == 4

        def tiles(rows):
            return qkv[:, :, rows.start // 64 : (rows.stop + 63) // 64]

        qs = tiles(query_rows) if packed else qkv[:, query_rows]
        swizzle_v = packed and qkv.shape[2] <= 32
        layout = {"swizzle_v": True} if swizzle_v else {}
        tasks.linear(y, self.weight, self.bias, qs, **layout)
        if narrow:
            tasks.narrow_linear()
        if kv_only:
            return
        if packed:
            q = qs[:, : d // 32]
            _, k, v = tiles(key_rows).chunk(3, dim=1)
        else:
            q = qs[:, :, :d]
            _, k, v = qkv[:, key_rows].split(d, dim=2)
        tasks.attention(
            q,
            k,
            v,
            att,
            index,
            m.attention.scale,
            tf32=torch.get_float32_matmul_precision() != "highest",
            **layout,
        )
        if narrow:
            tasks.tasks[-1].narrow_out = True
        residual_projection(
            tasks,
            att,
            m.attention.proj,
            x,
            resid,
            y,
            mask,
            predicted[2],
            known[2],
            self.gates[2][step],
        )
        if narrow:
            tasks.narrow_linear()
        tasks.norm(
            resid, y, m.norm2, mask, (predicted[4], predicted[3]), (known[4], known[3])
        )
        if narrow:
            tasks.narrow_norm(self.folded(3, step))
        tasks.linear(y, m.mlp.fc1.weight, m.mlp.fc1.bias, hidden, "gelu")
        if narrow:
            tasks.narrow_linear()
        residual_projection(
            tasks,
            hidden,
            m.mlp.fc2,
            resid,
            resid,
            y,
            mask,
            predicted[5],
            known[5],
            self.gates[5][step],
        )
        if narrow:
            tasks.narrow_linear()
        return resid


class FlowConstants:
    """Observation-independent decoder operands owned by one shape binding."""

    def __init__(self, dec, times, resident, scaled, batch=1, *, fold_inputs=False, compute_groups=1):
        self.compute_groups = compute_groups
        self.embeddings = dec.pred_t_encoding.compute_embedding_with_position(
            times.clamp(1e-5, 1.0 - 1e-5)
        )
        condition = dec.pred_t_condition_net(self.embeddings)
        self.blocks = [
            Block(m, condition, scaled and resident)
            for pair in zip(dec.layers_keypoint, dec.layers_time, strict=True)
            for m in pair
        ]
        self.encoder = {}
        self.folded = {}
        if resident:
            for name in ("action", "flow"):
                w = getattr(dec, name + "_encoder")[0].weight
                alignment = 64 if w.shape[0] == 768 else 4
                self.encoder[name] = nn.functional.pad(w, (0, -w.shape[1] % alignment))
                # The released unbatched flow tokenizer uses FP32 for its
                # unaligned first projection. Its clock and absolute-time
                # terms are fixed for all frames at this binding.
                if (
                    fold_inputs
                    and name == "flow"
                    and batch == 1
                    and w.shape == (768, 135)
                ):
                    clock = self.embeddings.shape[-1]
                    pos = dec.absolute_times_full_embedding
                    known = dec.pred_t_known_embedding.reshape(1, -1).expand_as(
                        self.embeddings
                    )
                    times_in = torch.stack((known, self.embeddings), 1)
                    clock_w = w[:, :clock]
                    pos_w = w[:, -pos.size(-1) :]
                    bias = dec.flow_encoder[0].bias
                    self.folded[name] = (
                        w[:, clock : -pos.size(-1)].T.contiguous(),
                        (times_in[..., None, :] * clock_w).sum(-1) + bias,
                        (pos[:, None, :] * pos_w).sum(-1),
                    )
        self.weights = {}
        if scaled and self.scaled_range_ok():
            from dae.row_tasks import pack_scaled_weight, scaled_tile_width

            for block in self.blocks:
                m = block.block
                for w, width in (
                    (block.weight, scaled_tile_width(batch, True, False, compute_groups)),
                    (m.attention.proj.weight, scaled_tile_width(batch, False, False, compute_groups)),
                    (m.mlp.fc1.weight, scaled_tile_width(batch, False, True, compute_groups)),
                    (m.mlp.fc2.weight, scaled_tile_width(batch, False, False, compute_groups)),
                ):
                    width = width if resident else 0
                    self.weights[w, width] = (
                        pack_scaled_weight(w, width) if resident else (w * 16384).half()
                    )

    def scaled_range_ok(self):
        """Bound each scaled half conversion for every timestep and both AdaLN branches."""
        limits = []
        for block in self.blocks:
            m = block.block
            for index, layer, w, bias in (
                (0, m.pre_norm_src, block.weight, block.bias),
                (3, m.norm2, m.mlp.fc1.weight, m.mlp.fc1.bias),
            ):
                scale = 1 + torch.cat(
                    (block.known[None, index + 1], block.predicted[:, index + 1])
                )
                shift = torch.cat((block.known[None, index], block.predicted[:, index]))
                a = (scale * layer.weight).abs().amax(0)
                beta = scale * layer.bias + shift
                # The centered, normalized row has L2 norm <= sqrt(width).
                root = layer.weight.numel() ** 0.5
                norm_max = (root * a + beta.abs().amax(0)).amax()
                projected = (
                    root * torch.linalg.vector_norm(w * a, dim=1)
                    + (beta @ w.T + bias).abs().amax(0)
                ).amax()
                limits.extend((norm_max < 120, projected < 120))
            for weight in (
                block.weight,
                m.mlp.fc1.weight,
                m.mlp.fc2.weight,
                m.attention.proj.weight,
            ):
                limits.append(weight.abs().amax() < 3.75)
        # With a scale of 512 the largest representable magnitude is ~128.
        # Leave headroom for half rounding, the quantized weights and reductions.
        return torch.stack(limits).all().item()

    def tensors(self, dec):
        yield from dec.parameters()
        yield from self.weights.values()
        yield from self.encoder.values()
        for table in self.folded.values():
            yield from table
        for block in self.blocks:
            yield block.known
            yield block.predicted
            yield block.weight
            yield block.bias
            yield from block.gates.values()
            for vectors in block.affines.values():
                yield from vectors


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
    constants=None,
    resident_masks=None,
    resident_banks=None,
):
    """Lower one solve. The reference benchmark supplies equivalent PyTorch tasks."""
    features, context_ids, context_valid = context
    if dec.training or not dec.is_flow_matching:
        raise ValueError("lower_flow expects an evaluation-mode flow-matching decoder")
    b, c, d = features.shape
    times, dt = (
        flow_times(start, count, features.device) if times_dt is None else times_dt
    )
    if not len(times):
        return obs, [], 0, 0
    if constants is None:
        constants = FlowConstants(dec, times, issubclass(task_factory, RowTasks), False)
    embeddings = constants.embeddings
    cls, cls_time, cls_key, cls_pred, cls_valid = dec.tokenize_cls(b)
    live = cls.shape[1]
    banks = {}
    for name in ("flow", "action"):
        bank = token_bank(
            dec,
            obs,
            name,
            embeddings,
            live,
            skip,
            issubclass(task_factory, RowTasks),
            constants.encoder,
            resident_banks,
            start,
            constants.folded.get(name) if resident_banks is not None else None,
        )
        banks[name] = bank
        live = bank.rows.stop
    rows = list(banks.values())
    total = live + c
    pred = torch.cat(
        (cls_pred, *(s.pred for s in rows), torch.zeros_like(context_valid)), 1
    )
    valid = torch.cat((cls_valid, *(s.valid for s in rows), context_valid), 1)
    key = torch.cat((cls_key, *(s.key for s in rows), context_ids), 1)
    time = torch.cat(
        (
            cls_time,
            *(s.time for s in rows),
            torch.full_like(context_ids, PLACEHOLDER_TIME_ID),
        ),
        1,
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
        width = total + gap
        order = None
        if (
            (packed or getattr(task_factory, "sort_rows", False))
            and d == 384
            and use_cache
            and width <= 2048
        ):
            order = ids[:, :dynamic].argsort(dim=1, stable=True)
        if resident_masks is not None:
            from .masks import mask_layout

            numbered = torch.arange(total, device=ids.device, dtype=torch.int32).expand(
                b, -1
            )
            query_map = numbered[:, :dynamic] if order is None else order
            key_map = torch.cat(
                (query_map, numbered.new_full((b, gap), -1), numbered[:, dynamic:]), 1
            )
            index = mask_layout(
                resident_masks,
                ids,
                valid,
                query_map,
                key_map,
                live,
                dec.isolate_context,
                wildcard,
            )
        else:
            allowed = mask_pair(ids, valid, live, dec.isolate_context, wildcard)
            live_allowed = allowed[:, :dynamic]
            if gap:
                padding = live_allowed.new_zeros(b, dynamic, gap)
                live_allowed = torch.cat(
                    (live_allowed[:, :, :live], padding, live_allowed[:, :, live:]), 2
                )
            if order is not None:
                columns = torch.arange(dynamic, width, device=ids.device).expand(b, -1)
                columns = torch.cat((order, columns), 1)
                live_allowed = live_allowed.gather(
                    1, order[..., None].expand(-1, -1, columns.shape[1])
                )
                live_allowed = live_allowed.gather(
                    2, columns[:, None].expand(-1, dynamic, -1)
                )
            index = mask_factory(live_allowed)
        if order is not None:
            inverse = order.argsort(1)
            if packed:
                index.order = order.int().contiguous()
                index.scatter_mask = (inverse.int() << 1) | dynamic_pred.int()
            else:
                index.row_order, index.inverse = order, inverse
        live_masks.append(index)
        if use_cache:
            if resident_masks is not None:
                context_rows = numbered[:, live:]
                context_masks.append(
                    mask_layout(
                        resident_masks,
                        ids,
                        valid,
                        context_rows,
                        context_rows,
                        live,
                        dec.isolate_context,
                        wildcard,
                    )
                )
            else:
                context_masks.append(mask_factory(allowed[:, live:, live:]))

    def empty(r, width):
        return features.new_empty(b, r, width)

    narrow = bool(constants.weights)
    graph_half = narrow and getattr(task_factory, "scaled_graph", False)

    def qkv():
        if packed:
            # Tail keys have zero V and a false mask bit. The context prefix starts
            # at a tile boundary and the logical decoder keeps its original rows.
            return features.new_empty(
                b,
                3 * (d // 32),
                (total + gap + 63) // 64,
                2048,
                dtype=torch.float16 if narrow else features.dtype,
            )
        return (
            features.new_empty((b, total, 3 * d), dtype=torch.float16)
            if graph_half
            else empty(total, 3 * d)
        )

    blocks = constants.blocks
    shared_qkv = None if use_cache else qkv()
    layouts = [qkv() if use_cache else shared_qkv for _ in blocks]
    length = max(dynamic, c)
    stage_type = torch.float16 if graph_half else features.dtype
    scratch = (
        features.new_empty((b, length, d), dtype=stage_type),
        features.new_empty((b, length, d), dtype=stage_type),
        empty(length, d),
        features.new_empty(
            (b, length, blocks[0].block.mlp.fc1.out_features), dtype=stage_type
        ),
    )
    tasks = task_factory()
    if narrow:
        tasks.weights = constants.weights
        tasks.compute_groups = constants.compute_groups
    if use_cache:
        x = features
        for i, block in enumerate(blocks):
            x = block.emit(
                tasks,
                layouts[i],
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
    inner = empty(
        max(s.state.shape[1] for s in rows), dec.action_encoder[0].out_features
    )
    velocity = {name: torch.empty_like(s.state) for name, s in banks.items()}
    for step in range(len(times)):
        for bank in rows:
            n, width = bank.state.shape[1:]
            if bank.folded:
                weight, clock, position, mean, points, prefix_rows = bank.folded
                hidden = inner[:, :n]
                tasks.idle(["OP_MASKED_AXPY_F32"], hidden.device)
                tasks._add(
                    "OP_TILED_LINEAR_TF32",
                    (
                        bank.state,
                        weight,
                        clock[step],
                        hidden,
                        mean,
                        position,
                        bank.pred,
                    ),
                    [
                        b,
                        n,
                        weight.size(0),
                        hidden.size(2),
                        *bank.state.stride()[:2],
                        *hidden.stride()[:2],
                        1,
                        6,
                        points,
                        prefix_rows,
                        mean.size(-1),
                    ],
                )
                second = bank.encoder[2]
                tasks.linear(hidden, second.weight, second.bias, initial[:, bank.rows])
                continue
            inputs = bank.inputs[step]
            tasks.combine(
                None,
                bank.state,
                inputs[:, :, bank.data_start : bank.data_start + width],
            )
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
                layouts[i],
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
        initialized.append(initial)
        if resident_banks is None:
            initialized.extend(bank.full_state for bank in rows)
            initialized.extend(bank.inputs for bank in rows)
    out = dict(obs)
    for name, bank in banks.items():
        out[name] = dict(obs[name], token_data=bank.full_state)
    return out, tasks.tasks, prefix, len(times)


def mlp(tasks, layers, x, inner, out, first_weight=None):
    first, act, second = layers
    if not isinstance(act, nn.ReLU):
        raise TypeError("expected a ReLU token encoder/decoder")
    tasks.linear(
        x,
        first.weight if first_weight is None else first_weight,
        first.bias,
        inner,
        "relu",
    )
    tasks.linear(inner, second.weight, second.bias, out)
