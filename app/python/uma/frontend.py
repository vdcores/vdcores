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
    def __init__(self, actor, encoder, leaves, spec, key, *, resident_perception=False):
        self.key = key
        stable = [
            x.contiguous().clone() if isinstance(x, torch.Tensor) else x for x in leaves
        ]
        self.buffers = [x for x in stable if isinstance(x, torch.Tensor)]
        context, tokens = tree_unflatten(stable, spec)
        device = context["image"]["token_data"].device
        missing = actor.feature_extractor.missing_gripper_embedding

        self.sampling_rng = None
        if resident_perception:
            self.sampling_rng = actor.rng
            self.depth_elements = context["depth"]["token_data"].numel()
            self.rng_host = torch.empty((3, 4), dtype=torch.uint64, pin_memory=True)
            self.rng_device = torch.empty_like(self.rng_host, device=device)

        def conversion():
            if resident_perception:
                return convert_scene_and_prompt(actor, context, tokens)
            return actor.convert_image_to_inputs(context, tokens)

        def encoding(converted):
            if resident_perception:
                result, self.geometry = encode_scene_and_prompt(encoder, converted)
                return result
            return encoder(converted, missing)

        # Initialize the upstream tokenizer, weights and compiled PointNet functions.
        # Warmup may draw from both generators. Only the actual replay consumes draws.
        state = actor.rng.get_state()
        try:
            with torch.random.fork_rng(devices=[device]):
                converted, _, _ = conversion()
                encoding(converted)
        finally:
            actor.rng.set_state(state)
        self.convert = torch.cuda.CUDAGraph()
        if not resident_perception:
            self.convert.register_generator_state(actor.rng)
        with torch.cuda.graph(self.convert):
            self.converted, self.tokens, _ = conversion()
        self.encode = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.encode):
            self.encoded = encoding(self.converted)
        self.event = torch.cuda.Event()
        self.event.record()

    def run_conversion(self, leaves):
        torch.cuda.current_stream().wait_event(self.event)
        src = (x for x in leaves if isinstance(x, torch.Tensor))
        for dst, x in zip(self.buffers, src, strict=True):
            dst.copy_(x)
        if self.sampling_rng is not None:
            from dae import runtime

            # Both draws advance even when the language-only path elides reference geometry.
            self.rng_host.numpy()[0] = runtime.reserve_philox(
                self.sampling_rng, self.depth_elements, 2
            )
        self.convert.replay()
        return self.tokens

    def reserve_noise(self, tokens, generator):
        from dae import runtime

        device = self.rng_device.device
        if generator is None:
            generator = torch.cuda.default_generators[device.index]
        for index, name in enumerate(("action", "flow"), 1):
            count = tokens[name]["token_data"].numel()
            if count:
                self.rng_host.numpy()[index] = runtime.reserve_philox(
                    generator, count, 1
                )
        self.rng_device.copy_(self.rng_host, non_blocking=True)

    def run_encoder(self):
        self.encode.replay()
        return self.encoded


def convert_scene_and_prompt(actor, context, tokens):
    """Prepare geometry and prompt inputs for resident scene and wrist encoding."""
    from uma.policy.input_output import UMATokenItem
    from uma.tokenizers.language import tokenize_languages

    rgb = context["image"]["token_data"]
    camera = context["intrinsics"]["token_data"]
    ref = context["flow_spec_context"]
    lang = context["language_instructions"]
    language = tokenize_languages(
        lang["token_data"].tolist(),
        actor.max_language_len,
        rgb.device,
        actor.encoder_type,
    )
    camera_valid = (
        context["image"]["valid_mask"]
        & context["depth"]["valid_mask"]
        & context["intrinsics"]["valid_mask"]
    )
    prepared = {
        "depth": context["depth"]["token_data"],
        "reference_depth": ref["initial_depth"],
        "intrinsics": torch.cat((camera, ref["initial_intrinsics"])),
        "camera_valid": torch.cat((camera_valid, torch.ones_like(camera_valid))),
        "language": language["token_data"],
        "language_mask": language["valid_mask"] & lang["valid_mask"][:, None],
        "motion": ref["flow_spec"],
        "motion_mask": ref["valid_mask"],
        "size": rgb.shape[-2:],
    }
    action = UMATokenItem.transform_3d(
        tokens["action"], context["extrinsics"]["token_data"], is_action=True
    )
    return prepared, dict(tokens, action=action), []


def encode_scene_and_prompt(encoder, scene):
    from uma.policy.masked_policy import PLACEHOLDER_KEYPOINT_ID
    from uma.policy.specification_encoder import (
        SPEC_DISPLACEMENT_SCALE,
        spec_first_valid_anchor,
    )

    depth = scene["depth"]
    pointnet = encoder.pointcloud_encoder
    rows = pointnet.sa_layers[-1].group_num
    motion, mask = scene["motion"], scene["motion_mask"]
    b, _, m = mask.shape
    keypoint = encoder.specification_encoder.keypoint_spec_encoder
    frame_valid = mask.any(-1)
    times = (frame_valid.float().cumsum(1) - 1).clamp_min(0)
    times = times / times[:, -1:].clamp_min(1)
    clock = keypoint.flow_spec_time_encoding.compute_embedding_with_position(times)
    anchor = spec_first_valid_anchor(motion, mask)
    motion_in = torch.cat(
        (
            motion,
            (motion - anchor) * SPEC_DISPLACEMENT_SCALE,
            clock[:, :, None, :].expand(-1, -1, m, -1),
        ),
        -1,
    ).flatten(1, 2)
    axial = torch.cat((frame_valid[..., None], mask), 2)
    axial = torch.cat((axial.any(1, keepdim=True), axial), 1)
    time_valid = torch.cat((torch.ones_like(frame_valid[:, :1]), frame_valid), 1)
    lang = encoder.specification_encoder.language_spec_encoder
    lang_features = torch.cat((lang.cls_token.expand(b, 1, -1), scene["language"]), 1)
    text = scene["language_mask"]
    text_valid = torch.cat((text.new_ones(b, 1), text), 1)
    use_text = text.any(1)
    # Row feature slices are produced on the owner, validity sizes the solver masks.
    ids = torch.full(
        (b, rows + 196), PLACEHOLDER_KEYPOINT_ID, dtype=torch.int32, device=depth.device
    )
    stacked = (
        depth.new_zeros(b, rows + 196, encoder.token_dim),
        ids,
        torch.ones_like(ids, dtype=torch.bool),
    )
    raw_spec = depth.new_zeros(b, 1, keypoint.agg_token.size(0), encoder.token_dim)
    encoded = (stacked, (raw_spec, (use_text | frame_valid.any(1))[:, None]))
    return encoded, (
        depth,
        scene["reference_depth"],
        scene["intrinsics"],
        scene["camera_valid"],
        motion_in,
        axial,
        time_valid,
        lang_features,
        text_valid,
        use_text,
    )
