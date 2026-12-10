"""SigLIP2 vision and wrist-token projection for the resident prediction frontend."""

from dataclasses import dataclass

import torch
from dae import runtime
from dae.row_tasks import OUTPUT, RowTasks, _bits, pack_scaled_weight
from uma.tokenizers.language import get_siglip2_models

from .depth import DEPTH_IMAGE, depth_rows
from .pointnet import geometry_rows, pointnet_image, pointnet_rows
from .prompt import prompt_image, prompt_rows

PATCH = "OP_PATCHIFY_RGB_F32"
ATTENTION = "OP_DENSE_ATTENTION_D64_F32"
WRIST = "OP_WRIST_CONTEXT_F32"
LINEAR = "OP_TILED_LINEAR_TF32"
NORM = "OP_ROW_LAYERNORM_AFFINE_F32"


def perception_image():
    layer = [NORM, LINEAR, ATTENTION, LINEAR, NORM, LINEAR, LINEAR]
    return [
        PATCH,
        LINEAR,
        "OP_MASKED_AXPY_F32",
        *layer * 12,
        NORM,
        *DEPTH_IMAGE,
        "OP_POINT_FARTHEST",
        "OP_POINT_PROJECT",
        *pointnet_image(),
        "OP_SAMPLE_PATCHES_F32",
        "OP_POINT_CONTEXT_F32",
        LINEAR,
        LINEAR,
        "OP_POINT_CONTEXT_F32",
        "OP_POINT_CONTEXT_F32",
        LINEAR,
        LINEAR,
        "OP_POINT_CONTEXT_F32",
        LINEAR,
        WRIST,
        *prompt_image(),
    ]


def vision_rows(v, images, stats):
    x = images[0]
    b = x.shape[0] * len(images)
    d = 768
    r = 196

    patches = x.new_empty(b, r, d)
    h = torch.empty_like(patches)
    ts = RowTasks()
    ts._add(PATCH, (stats, x, patches, *images[1:]), [b, r, d, x.shape[0]])
    conv = v.embeddings.patch_embedding
    ts.linear(
        patches.view(1, -1, d),
        conv.weight.flatten(1),
        conv.bias,
        h.view(1, -1, d),
        fp32_dot=True,
    )
    pos = v.embeddings.position_embedding.weight.unsqueeze(0).expand(b, -1, -1)
    ts.combine(pos, h, h)
    result = torch.empty_like(h)
    siglip_layers(ts, v.encoder.layers, v.post_layernorm, h, result)
    return ts, result


def packable_vision_layers(layers):
    """Bound the scaled half operands before binding a camera transformer block."""

    def projection_bound(layer, norm):
        w = layer.weight
        normalized = w.size(1) ** 0.5 * torch.linalg.vector_norm(w * norm.weight, dim=1)
        offset = (w.abs() * norm.bias.abs()).sum(1) + layer.bias.abs()
        return (normalized + offset).amax()

    flags = []
    for block in layers:
        attention, mlp = block.self_attn, block.mlp
        norms = (block.layer_norm1, block.layer_norm2)
        norm_max = torch.stack(
            [
                (
                    norm.weight.numel() ** 0.5 * norm.weight.abs() + norm.bias.abs()
                ).amax()
                for norm in norms
            ]
        ).amax()
        max_weight = torch.stack(
            [
                layer.weight.abs().amax()
                for layer in (
                    attention.q_proj,
                    attention.k_proj,
                    attention.v_proj,
                    attention.out_proj,
                    mlp.fc1,
                    mlp.fc2,
                )
            ]
        ).amax()
        # GELU has magnitude at most that of its argument. Softmax-weighted
        # values are bounded by the largest projected value.
        flags.append(
            (norm_max * 64 < 60000)
            & (max_weight * 16384 < 60000)
            & (projection_bound(mlp.fc1, norms[1]) * 4 < 60000)
            & (projection_bound(attention.v_proj, norms[0]) * 4 < 60000)
        )
    return torch.stack(flags).tolist()


def siglip_layers(ts, layers, final_norm, h, destination, text_mask=None):
    b, r, d = h.shape
    tmp, attout, hidden = [h.new_empty(b, r, width) for width in (d, d, 4 * d)]
    # All projections apply the same weights to every token. Tile rows across
    # adjacent views; attention still addresses each view independently.
    tmp_rows = tmp.view(1, -1, d)
    att_rows = attout.view(1, -1, d)
    h_rows = h.view(1, -1, d)
    hidden_rows = hidden.view(1, -1, 4 * d)
    mask = torch.ones((1, b * r), device=h.device, dtype=torch.bool)
    one = h.new_ones(d)
    gate = h.new_ones(2, d)

    camera_panels = h.is_cuda and text_mask is None and r == 196 and d == 768
    eligible = (
        packable_vision_layers(layers) if camera_panels else [False] * len(layers)
    )

    camera_qkv = None
    if any(eligible):
        camera_qkv = h.new_empty(b, 3, 12, 224, 64)
        qkv = camera_qkv.flatten()[: b * r * 3 * d].view(b, r, 3 * d)
    else:
        qkv = h.new_empty(b, r, 3 * d)
    qkv_rows = qkv.view(1, -1, 3 * d)

    def pack_projection(*, qkv_planes=False):
        if packed:
            task = ts.tasks[-1]
            weight = task.tensors[1]
            task.narrow_weight = pack_scaled_weight(weight, 64)
            args = list(task.args)
            args[9] = 10 if qkv_planes else 5
            task.args = tuple(args)

    def layernorm(src, dst, layer):
        if d != 768:
            raise ValueError("expected the released 768-channel SigLIP LayerNorm")
        ts._add(
            NORM,
            (src, dst, layer.weight, layer.bias),
            [
                b,
                r,
                d,
                *src.stride()[:2],
                *dst.stride()[:2],
                _bits(layer.eps),
                0,
                0,
                0,
                1,
                packed if dst is tmp else 0,
            ],
        )

    for block, packed in zip(layers, eligible, strict=True):
        a = block.self_attn
        layernorm(h, tmp, block.layer_norm1)
        w = torch.cat([p.weight for p in (a.q_proj, a.k_proj, a.v_proj)], 0)
        bias = torch.cat([p.bias for p in (a.q_proj, a.k_proj, a.v_proj)], 0)
        ts.linear(tmp_rows, w, bias, qkv_rows)
        pack_projection(qkv_planes=packed)
        if packed:
            q, k, val = camera_qkv.unbind(1)
        else:
            q, k, val = qkv.chunk(3, -1)
        ts._add(
            ATTENTION if text_mask is None else "OP_PROMPT_ATTENTION_D64",
            (q, k, val, attout, text_mask),
            [
                b,
                r,
                12,
                *q.stride()[:2],
                *k.stride()[:2],
                *val.stride()[:2],
                *attout.stride()[:2],
                r,
                0,
                3 if packed else 1,
                32 if text_mask is None and r == 196 else 0,
            ],
        )
        ts.linear(
            att_rows,
            a.out_proj.weight,
            a.out_proj.bias,
            h_rows,
            residual=(h_rows, mask, one, one),
            gates=gate,
        )
        pack_projection()
        layernorm(h, tmp, block.layer_norm2)
        ts.linear(
            tmp_rows, block.mlp.fc1.weight, block.mlp.fc1.bias, hidden_rows, "gelu_tanh"
        )
        pack_projection()
        ts.linear(
            hidden_rows,
            block.mlp.fc2.weight,
            block.mlp.fc2.bias,
            h_rows,
            residual=(h_rows, mask, one, one),
            gates=gate,
        )
        pack_projection()
    layernorm(h, destination, final_norm)


@dataclass
class PerceptionInputs:
    encoder: torch.nn.Module
    missing: torch.Tensor
    mode: str
    points: int
    tensors: tuple
    raw: object = None

    def signature(self):
        return (
            self.encoder,
            self.mode,
            self.points,
            self.raw.key if self.raw is not None else None,
            runtime.module_revision(self.encoder) or object(),
            (
                self.missing.data_ptr(),
                self.missing._version if not self.missing.is_inference() else object(),
            ),
            tuple((x.shape, x.dtype) for x in self.tensors),
        )


def place_perception(tasks, vision_end, ctas, motion, clouds, compute_groups=1):
    """Place independent camera and geometry operators up to their first join."""
    if ctas < 2:
        return
    if compute_groups == 2 or getattr(runtime.config, "row_sm120", False):
        # Overlap the complete PointNet with camera encoding. The 32/132
        # Hopper split gives 46 geometry and 142 camera CTAs on 188 SMs.
        split = min(ctas - 1, max(1, round(ctas * 32 / 132)))
        end = len(tasks)
    elif motion:
        # Depth selection and the sequential per-cloud FPS occupy only a few
        # CTAs. The much larger motion PointNet reuses the full grid afterward.
        split = min(ctas - 1, (2 * clouds + compute_groups - 1) // compute_groups)
        end = next(
            i
            for i in range(vision_end, len(tasks))
            if tasks[i].op == "OP_POINT_PROJECT"
        )
    else:
        # A language frame has just the scene cloud. Its entire PointNet can
        # run alongside the vision tower before patch sampling joins the two.
        split = min(ctas - 1, max(1, round(ctas * 2 / 11)))
        end = len(tasks)
    for task in tasks[:vision_end]:
        task.cta_slice = slice(split, None)
    for task in tasks[vision_end:end]:
        task.cta_slice = slice(None, split)


def perception_rows(perception, operands, context, ctas=1, compute_groups=1):
    encoder, missing = perception.encoder, perception.missing
    (
        scene,
        pixels,
        reference_image,
        valid,
        depth,
        reference_depth,
        camera,
        camera_valid,
        *prompt_inputs,
        sampling_state,
    ) = operands
    b = scene.size(0)
    _, processor, model = get_siglip2_models(pixels.device)
    stats = pixels.new_tensor([*processor.image_mean, *processor.image_std])
    need_motion = perception.mode in ("motion", "both")
    views = (scene, reference_image, pixels) if need_motion else (scene, pixels)
    program, all_patches = vision_rows(model.vision_model, views, stats)
    vision_end = len(program.tasks)
    count = 2 * b if need_motion else b
    scene_patches, patches = all_patches.split([count, b])
    cloud = depth_rows(
        program,
        (depth, reference_depth),
        camera,
        sampling_state,
        perception.points,
        need_motion,
    )
    centers, xyz, xy, scene_valid = geometry_rows(
        program,
        encoder.pointcloud_encoder,
        cloud[:count],
        camera[:count],
        camera_valid[:count],
        scene.shape[-2:],
        b,
    )
    geometry = pointnet_rows(
        program, encoder.pointcloud_encoder, cloud[:count], centers[:count]
    )
    place_perception(program.tasks, vision_end, ctas, need_motion, count, compute_groups)
    _, rows, geo_dim = geometry.shape
    sampled = geometry.new_empty(count, rows, 769)
    program._add(
        "OP_SAMPLE_PATCHES_F32",
        (xy, scene_patches, sampled, scene_valid, camera_valid),
        [count, rows, 769, 14, 14, *scene.shape[-2:]],
    )
    prompt_context = context.new_empty(b, rows, context.size(-1))
    destination_module = (
        (context[:, :rows], encoder.pointcloud_fusion),
        (
            prompt_context,
            encoder.specification_encoder.keypoint_spec_encoder.pointcloud_fusion,
        ),
    )
    for i, (dst, module) in enumerate(destination_module):
        if i and not need_motion:
            program.idle(
                ["OP_POINT_CONTEXT_F32", LINEAR, LINEAR, "OP_POINT_CONTEXT_F32"],
                pixels.device,
            )
            continue
        sl = slice(i * b, (i + 1) * b)
        fusion = module.fusion_projection
        pad = -fusion[0].in_features % 96
        assembled = geometry.new_empty(b, rows, fusion[0].in_features + pad)
        program._add(
            "OP_POINT_CONTEXT_F32",
            (geometry[sl], sampled[sl], assembled, xyz[sl]),
            [*assembled.shape, geo_dim, 0, sampled.size(-1) - 1],
        )
        hidden = geometry.new_empty(b, rows, fusion[0].out_features)
        program.linear(
            assembled,
            torch.nn.functional.pad(fusion[0].weight, (0, pad)),
            fusion[0].bias,
            hidden,
            "relu",
        )
        projected_scene = geometry.new_empty(b, rows, fusion[2].out_features)
        program.linear(hidden, fusion[2].weight, fusion[2].bias, projected_scene)
        program._add(
            "OP_POINT_CONTEXT_F32",
            (projected_scene, scene_valid[sl], dst),
            [*projected_scene.shape, 0, 1, dst.stride(0)],
        )
    destination = context[:, rows : rows + 196]
    weight = encoder.gripper_patch_projection.weight
    bias = encoder.gripper_patch_projection.bias
    patch_weight = weight[:, :-2].contiguous()
    projected = torch.empty_like(destination, memory_format=torch.contiguous_format)
    program.linear(patches, patch_weight, bias, projected)
    axis = torch.linspace(0, 1, 14, device=pixels.device)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    coords = torch.stack((xx.flatten(), yy.flatten()), -1)
    positions = coords @ weight[:, -2:].T
    fallback = torch.nn.functional.linear(
        torch.cat((missing.reshape(1, -1).expand(len(coords), -1), coords), 1),
        weight,
        bias,
    )
    program._add(
        WRIST,
        (projected, valid, destination, positions, fallback),
        [*projected.shape, destination.stride(0)],
    )
    prompt_rows(
        program,
        encoder.specification_encoder,
        prompt_context,
        scene_valid[b:],
        prompt_inputs,
        context[:, rows + 196 :],
        perception.mode,
        fixed_language=perception.raw is not None
        and perception.raw.text_ids is not None,
    )
    if [task.op for task in program.tasks] != perception_image():
        raise RuntimeError("perception lowering does not match the static image")

    def key(t):
        return t.untyped_storage().data_ptr()

    dynamic = {key(t) for t in operands}
    dynamic.update(key(t.tensors[OUTPUT[t.op]]) for t in program.tasks)
    fixed = [
        x
        for t in program.tasks
        for x in t.tensors
        if x is not None and key(x) not in dynamic
    ]
    fixed.extend(t.narrow_weight for t in program.tasks if t.narrow_weight is not None)
    return program.tasks, fixed, scene_valid[:b]
