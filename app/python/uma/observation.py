"""Lower public UMA observations into the resident encoder and flow solver."""

from weakref import proxy

import torch
from dae import runtime
from dae.row_tasks import RowTasks
from uma.policy.masked_policy import PLACEHOLDER_KEYPOINT_ID
from uma.tokenizers.language import get_siglip2_models

IMAGE = "OP_OBSERVATION_IMAGE"
CAMERA = "OP_OBSERVATION_CAMERA"
MOTION = "OP_OBSERVATION_MOTION"
STATE = "OP_OBSERVATION_STATE"
VALID = "OP_OBSERVATION_VALID"
PHILOX = "OP_PREPARE_PHILOX"
RAW_IMAGE = [IMAGE] * 5 + [CAMERA] + [MOTION] * 3 + [STATE] * 5 + [VALID, PHILOX]


def public_sources(actor, obs, motion, language, prompt_rgb, prompt_depth):
    if (language is None) == (motion is None):
        raise ValueError("pass exactly one of motion_prompt and language")
    b = obs.rgb.size(0)
    strings = (
        [""] * b
        if language is None
        else ([language] * b if isinstance(language, str) else list(language))
    )
    if len(strings) != b:
        raise ValueError(f"{len(strings)} instructions for a batch of {b}")
    h = actor.obs_horizon
    if obs.proprioception.size(1) < h or obs.tracked_points.size(1) < h:
        raise ValueError(f"at least {h} observations of pose and points are required")
    sources = (
        obs.rgb,
        obs.wrist_rgb if obs.wrist_rgb is not None else obs.rgb,
        obs.rgb if prompt_rgb is None else prompt_rgb,
        obs.depth,
        obs.depth if prompt_depth is None else prompt_depth,
        obs.intrinsics,
        obs.proprioception[:, -h:],
        obs.tracked_points[:, -h:],
        motion,
    )
    if any(
        x is not None and x.device != obs.rgb.device for x in (*sources, obs.extrinsics)
    ):
        raise ValueError("all observation and prompt tensors must share a device")
    for x in sources[:3]:
        if x.ndim != 4 or x.shape[0] != b or x.shape[-1] != 3 or min(x.shape[1:3]) < 1:
            raise ValueError("expected RGB images of shape (batch, height, width, 3)")
    for x in sources[3:5]:
        if x.ndim != 3 or x.shape[0] != b or min(x.shape[1:]) < 1:
            raise ValueError("expected depth maps of shape (batch, height, width)")
    if obs.intrinsics.shape != (b, 3, 3) or obs.extrinsics.shape not in (
        (b, 3, 4),
        (b, 4, 4),
    ):
        raise ValueError(
            "expected one intrinsic matrix and camera transform per observation"
        )
    if sources[6].shape != (b, h, actor.feature_extractor.action_dim):
        raise ValueError("unexpected proprioception batch, history or channel count")
    if (
        sources[7].ndim != 4
        or sources[7].shape[:2] != (b, h)
        or sources[7].shape[-1] != 5
    ):
        raise ValueError("expected tracked points of shape (batch, history, points, 5)")
    if motion is not None and (
        motion.ndim != 4
        or motion.shape[0] != b
        or motion.shape[-1] != 4
        or min(motion.shape[1:3]) < 1
    ):
        raise ValueError("expected a motion prompt of shape (batch, time, points, 4)")
    return sources, tuple(strings)


def public_text(strings, length, device):
    if not any(x.strip() for x in strings):
        return None, torch.zeros(
            (len(strings), length), device=device, dtype=torch.bool
        )
    tokenizer, _, _ = get_siglip2_models(device)
    tokens = tokenizer(
        list(strings),
        padding="max_length",
        truncation=True,
        max_length=length,
        return_tensors="pt",
        return_attention_mask=True,
    )
    return tokens.input_ids.tolist(), tokens.attention_mask.bool().to(device)


def public_layout(actor, features, sources, strings, wrist):
    from .vision import PerceptionInputs

    _, _, _, depth, _, _, _, tracked, motion = sources
    b, history, p = tracked.shape[:3]
    length = history + actor.pred_horizon + len(actor.additional_times)
    device = depth.device

    def bank(channels, count=None):
        shape = (b, length) if count is None else (b, length, count)
        pred = torch.ones(shape, dtype=torch.bool, device=device)
        pred[:, :history] = False
        valid = torch.ones_like(pred)
        if count is not None or actor.hide_proprio_history:
            valid[:, : history - 1] = False
        return {
            "token_data": depth.new_empty(*shape, channels),
            "valid_mask": valid,
            "pred_mask": pred,
        }

    obs = {
        "action": bank(features.action_dim),
        "flow": bank(features.flow_dim, p),
        "action_mean": depth.new_empty(b, 9),
        "flow_mean": depth.new_empty(b, p, 3),
    }
    encoder = features.context_encoder
    kp = encoder.specification_encoder.keypoint_spec_encoder
    spec = kp.agg_token.size(0)
    total = encoder.pointcloud_encoder.sa_layers[-1].group_num + 196 + spec
    ids = torch.full(
        (b, total), PLACEHOLDER_KEYPOINT_ID, dtype=torch.int32, device=device
    )
    ctx = (
        depth.new_zeros(b, total, encoder.token_dim),
        ids,
        torch.ones_like(ids, dtype=torch.bool),
    )
    t, m = (2, 1) if motion is None else motion.shape[1:3]
    text_ids, text_mask = public_text(strings, actor.max_language_len, device)
    language = depth.new_empty(b, actor.max_language_len + 1, 768)

    def pixel():
        return depth.new_empty(b, 3, 224, 224)

    def tile():
        return depth.new_empty(b, 224, 224)

    def flags(*shape):
        return torch.ones(shape, dtype=torch.bool, device=device)

    modes = [bool(x.strip()) for x in strings]
    mode = "motion" if not any(modes) else ("language" if all(modes) else "both")
    tensors = (
        pixel(),
        pixel(),
        pixel(),
        torch.full((b,), wrist, device=device, dtype=torch.bool),
        tile(),
        tile(),
        depth.new_empty(2 * b, 3, 3),
        flags(2 * b),
        depth.new_empty(b, t * m, 6 + kp.flow_spec_time_encoding.dim),
        flags(b, t + 1, m + 1),
        flags(b, t + 1),
        language,
        torch.cat((flags(b, 1), text_mask), 1),
        text_mask.any(1),
        torch.empty((3, 4), dtype=torch.uint64, device=device),
    )
    return (
        ctx,
        obs,
        text_ids,
        PerceptionInputs(
            encoder,
            actor.feature_extractor.missing_gripper_embedding,
            mode,
            actor.pointcloud_n_points,
            tensors,
        ),
    )


class PublicPrediction:
    """Shape-specific buffers and host tokenization for the public observation API."""

    def __init__(self, actor, features, sources, strings, wrist, key):
        self.key = key
        self.has_motion = sources[-1] is not None
        self.ctx, self.obs, self.text_ids, self.perception = public_layout(
            actor, features, sources, strings, wrist
        )
        # Only the two generators' starting positions cross the frame boundary.
        self.seed_host = torch.empty((2, 2), dtype=torch.uint64, pin_memory=True)
        self.empty_motion = sources[3].new_zeros(sources[0].size(0), 2, 1, 4)
        probe = torch.Generator(device=sources[0].device).manual_seed(0)
        draws = (
            sources[0].size(0) * 224 * 224,
            *(self.obs[name]["token_data"].numel() for name in ("action", "flow")),
        )
        self.philox_layouts = [
            runtime.reserve_philox(probe, n, 1)[2:] if n else (0, 1) for n in draws
        ]
        (depth, _), (action, _), (flow, _) = self.philox_layouts
        self.depth_increment = depth * 2
        self.noise_increment = action + flow
        self.perception.raw = proxy(self)

    def prepare(self, actor, sources, seed):
        self.sources = (
            *sources[:-1],
            self.empty_motion if sources[-1] is None else sources[-1],
        )
        self.prepare_seed(actor, seed)

    def prepare_seed(self, actor, seed):
        host = self.seed_host.numpy()
        if seed is not None:
            value = int(seed)
            if not -(1 << 63) <= value < 1 << 64:
                raise ValueError("seed is outside PyTorch's 64-bit range")
            value &= (1 << 64) - 1
            host[:] = (value, 0)
            return
        global_rng = torch.cuda.default_generators[self.sources[0].device.index]
        host[0] = runtime.reserve_philox_range(actor.rng, self.depth_increment)
        host[1] = (
            runtime.reserve_philox_range(global_rng, self.noise_increment)
            if self.noise_increment
            else (0, 0)
        )


def public_rows(
    raw, sources, targets, obs, camera, tables, plans, decoder, skip, rng_bases
):
    program = RowTasks()
    scene, wrist, reference, depth, prompt_depth, intrinsics, pose, tracked, motion = (
        sources
    )
    b, h, p = tracked.shape[:3]
    t, m = motion.shape[1:3]
    (
        pixels,
        wrist_pixels,
        ref_pixels,
        _,
        clean,
        clean_ref,
        scaled,
        _,
        motion_in,
        axial,
        time_mask,
        _,
        _,
        use_text,
        _,
    ) = targets
    for src, dst, is_depth in (
        (scene, pixels, False),
        (wrist, wrist_pixels, False),
        (reference, ref_pixels, False),
        (depth, clean, True),
        (prompt_depth, clean_ref, True),
    ):
        height, width = src.shape[1:3]
        program._add(
            IMAGE,
            (src, None, dst),
            [b, 224 * 224, 1 if is_depth else 3, height, width, int(is_depth)],
        )
    program._add(
        CAMERA,
        (intrinsics, None, scaled),
        [b, 18, 1, *scene.shape[1:3], *reference.shape[1:3]],
    )
    stride = camera.stride(0)
    tf32 = int(b == 1 and torch.get_float32_matmul_precision() != "highest")
    factors = raw.perception.encoder.specification_encoder.keypoint_spec_encoder.flow_spec_time_encoding.scaling_factor
    for mode, dst in enumerate((motion_in, axial, time_mask)):
        rows = (t * m, (t + 1) * (m + 1), t + 1)[mode]
        program._add(
            MOTION,
            (motion, camera, dst, factors),
            [b, rows, motion_in.size(-1), t, m, mode, stride, tf32],
        )
    length = obs["action"]["valid_mask"].size(1)
    for mode in range(5):
        action = mode in (0, 2)
        name = "action" if action else "flow"
        points = 1 if action else p
        rows = points if mode < 2 else length * points
        src = pose if action else tracked
        mean = obs[name + "_mean"]
        dst = (
            mean if mode < 2 else obs[name]["valid_mask" if mode == 4 else "token_data"]
        )
        args = [
            b,
            rows,
            obs[name]["token_data"].size(-1),
            points,
            h,
            mode,
            stride,
            tf32,
            src.size(-1),
        ]
        program._add(
            STATE,
            (
                src,
                camera,
                dst,
                tables[0 if action else 1],
                mean if mode in (2, 3) else None,
            ),
            args,
        )
    valid = plans[0].valid
    if not all(plan.valid.data_ptr() == valid.data_ptr() for plan in plans):
        raise ValueError("decoder masks must share logical validity")
    program._add(
        VALID,
        (
            obs["flow"]["valid_mask"],
            obs["action"]["valid_mask"],
            valid,
            use_text,
            time_mask,
        ),
        [
            b,
            valid.size(1),
            1,
            decoder.cls_token_time.size(1),
            length * p,
            skip,
            length,
            raw.perception.encoder.specification_encoder.keypoint_spec_encoder.agg_token.size(
                0
            ),
            t + 1,
        ],
    )
    program._add(
        PHILOX,
        (rng_bases, None, targets[-1]),
        [1, 3, 4, *(field for layout in raw.philox_layouts for field in layout)],
    )
    return program.tasks
