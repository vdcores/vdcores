"""Lower the released motion and language specification encoders to row instructions."""

import torch

LINEAR = "OP_TILED_LINEAR_TF32"
NORM = "OP_ROW_LAYERNORM_AFFINE_F32"
ATTENTION = "OP_PROMPT_ATTENTION_D64"
LAYOUT = "OP_PROMPT_LAYOUT"


def block_image(cross):
    return [
        NORM,
        LINEAR,
        *([NORM, LINEAR] if cross else []),
        ATTENTION,
        LINEAR,
        NORM,
        LINEAR,
        LINEAR,
    ]


def motion_image():
    pair = block_image(True) + block_image(False)
    axial = block_image(True) + block_image(False) * 2
    return [LINEAR, LINEAR, LAYOUT] + axial * 3 + pair * 2


def language_image():
    return (block_image(True) + block_image(False)) * 2


def prompt_image():
    return motion_image() + language_image() + [LAYOUT]


def transformer(program, layer, x, *, context=None, valid=None, axis=0, columns=1):
    b, r, d = x.shape
    attention = layer.attention
    q_layer, k_layer, v_layer = attention.q_proj, attention.k_proj, attention.v_proj
    heads = attention.num_heads
    if attention.head_dim != 64 or attention.scale not in (None, 0.125):
        raise ValueError("unsupported prompt attention head geometry")

    def buf(rows, width):
        return x.new_empty(b, rows, width)

    def norm(src, mod):
        rows, width = src.shape[1:]
        dst = buf(rows, width)
        zeros = src.new_zeros(width)
        mask = torch.ones((b, rows), device=x.device, dtype=torch.bool)
        program.norm(src, dst, mod, mask, (zeros, zeros), (zeros, zeros))
        return dst

    def project_full_precision(src):
        # The released H100 cuBLAS paths use FP32 for the 16-row aggregate
        # token projections and first MLP. Its wider second MLP uses TF32.
        return src.size(0) * src.size(1) == 16 and src.size(2) == 384

    def project(src, layers):
        weight = (
            torch.cat([op.weight for op in layers])
            if len(layers) > 1
            else layers[0].weight
        )
        bias = None
        if layers[0].bias is not None:
            bias = (
                torch.cat([op.bias for op in layers])
                if len(layers) > 1
                else layers[0].bias
            )
        dst = buf(src.size(1), weight.size(0))
        program.linear(src, weight, bias, dst, fp32_dot=project_full_precision(src))
        return dst

    normalized = norm(x, layer.pre_norm_src)
    if context is None:
        q, k, v = project(normalized, (q_layer, k_layer, v_layer)).chunk(3, -1)
    else:
        q = project(normalized, (q_layer,))
        normalized_context = norm(context, layer.pre_norm_context)
        k, v = project(normalized_context, (k_layer, v_layer)).chunk(2, -1)
    mixed = buf(r, d)
    program._add(
        ATTENTION,
        (q, k, v, mixed, valid),
        [
            b,
            r,
            heads,
            *q.stride()[:2],
            *k.stride()[:2],
            *v.stride()[:2],
            *mixed.stride()[:2],
            k.size(1),
            axis,
            columns,
        ],
    )
    mask = torch.ones((b, r), device=x.device, dtype=torch.bool)
    unit = x.new_ones(d)
    gates = x.new_ones(2, d)
    y = buf(r, d)
    program.linear(
        mixed,
        attention.proj.weight,
        attention.proj.bias,
        y,
        fp32_dot=project_full_precision(mixed),
        residual=(x, mask, unit, unit),
        gates=gates,
    )
    normed = norm(y, layer.norm2)
    fc1, fc2 = layer.mlp.fc1, layer.mlp.fc2
    hidden = buf(r, fc1.out_features)
    program.linear(
        normed,
        fc1.weight,
        fc1.bias,
        hidden,
        "gelu",
        fp32_dot=project_full_precision(normed),
    )
    out = buf(r, d)
    program.linear(
        hidden, fc2.weight, fc2.bias, out, residual=(y, mask, unit, unit), gates=gates
    )
    return out


def prompt_rows(
    program,
    encoder,
    scene,
    scene_valid,
    operands,
    destination,
    mode,
    *,
    fixed_language=False,
):
    motion, axial_valid, time_valid, language, language_valid, use_language = operands
    keypoint = encoder.keypoint_spec_encoder
    stt = keypoint.stt
    b, times, points = axial_valid.shape
    d = destination.size(-1)

    def aggregate(module, tokens, valid):
        state = module.agg_token.unsqueeze(0).expand(b, -1, -1)
        for ca, sa in zip(module.agg_ca, module.agg_sa, strict=True):
            state = transformer(program, ca, state, context=tokens, valid=valid)
            state = transformer(program, sa, state)
        return state

    motion_latent = language_latent = destination
    if mode in ("motion", "both"):
        fc1, _, fc2 = keypoint.flow_spec_projection
        hidden = motion.new_empty(b, motion.size(1), fc1.out_features)
        program.linear(motion, fc1.weight, fc1.bias, hidden, "leaky_relu")
        projected = motion.new_empty(b, motion.size(1), d)
        program.linear(hidden, fc2.weight, fc2.bias, projected)
        x = motion.new_empty(b, times * points, d)
        program._add(
            LAYOUT,
            (projected, None, x, stt.cls_keypoint, stt.cls_time, stt.cls_all),
            [*x.shape, points, 0],
        )
        for cross, temporal, spatial in zip(
            stt.context_blocks, stt.temporal_blocks, stt.spatial_blocks, strict=True
        ):
            x = transformer(program, cross, x, context=scene, valid=scene_valid)
            x = transformer(
                program, temporal, x, valid=axial_valid, axis=1, columns=points
            )
            x = transformer(
                program, spatial, x, valid=axial_valid, axis=2, columns=points
            )

        motion_latent = aggregate(keypoint, x[:, ::points], time_valid)
    else:
        program.idle(motion_image(), destination.device)
    if mode in ("language", "both"):
        start = len(program.tasks)
        language_latent = aggregate(
            encoder.language_spec_encoder, language, language_valid
        )
        if fixed_language:
            for task in program.tasks[start:]:
                task.once = True
    else:
        program.idle(language_image(), destination.device)
    program._add(
        LAYOUT,
        (motion_latent, language_latent, destination, use_language),
        [*destination.shape, destination.stride(0), 1, int(mode != "latent")],
    )
