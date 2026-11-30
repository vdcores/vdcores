"""Adapter for uma.inference.predict and UMA's closed-loop policy."""

import threading

import torch
from tensordict import TensorDict
from uma.policy.base import PolicyActor
from uma.policy.masked_policy import PRED_T_KNOWN, UMAActor, UMAContextEncoder

from .execution import FlowExecutor
from .frontend import ImagePlan, image_inputs
from .vision import PerceptionInputs

_ENCODED_SPEC = object()


class VDCoresActor:
    """Wrap a loaded UMA actor without changing its weights, RNG or public predictor."""

    # Let upstream select and synchronize EMA weights before dispatching the solve.
    predict_executable_action = PolicyActor.predict_executable_action
    predict_executable_action_with_nets = UMAActor.predict_executable_action_with_nets
    get_output_and_task_latent = UMAActor.get_output_and_task_latent

    def __init__(self, actor, *, cache_context=True, socket=None, executor=None):
        self.image_plan = self.public_plan = None
        self.image_lock = threading.RLock()
        self.actor = actor
        self.cache_context = cache_context
        self.executor = executor if executor is not None else FlowExecutor(socket)

    def frame(self, *, consumer_stream=None):
        """Lease GPU storage for one observation and its consumer-owned lifetime."""
        return self.executor.frame(consumer_stream=consumer_stream)

    @torch.no_grad()
    def predict(
        self,
        observation,
        motion_prompt=None,
        *,
        language=None,
        prompt_rgb=None,
        prompt_depth=None,
        use_ema=True,
        seed=None,
        frame=None,
    ):
        """Predict from a raw UMA observation and return actions and base-frame future points."""
        from uma.inference import build_inputs, predict

        if not isinstance(self.executor, FlowExecutor) or self.executor.cuda_graph:
            if frame is not None:
                raise ValueError("resident frames require a VDCores executor")
            return predict(
                self,
                observation,
                motion_prompt,
                language=language,
                prompt_rgb=prompt_rgb,
                prompt_depth=prompt_depth,
                use_ema=use_ema,
                seed=seed,
            )
        from .observation import public_sources

        sources, strings = public_sources(
            self.actor, observation, motion_prompt, language, prompt_rgb, prompt_depth
        )
        if self._supports_frame(observation, sources):
            with self.image_lock, torch.cuda.device(observation.rgb.device):
                return self._predict_public(
                    observation, sources, strings, seed, use_ema, frame
                )
        if frame is not None:
            raise ValueError(
                "resident frames require the raw SigLIP2 observation layout"
            )
        context, tokens = build_inputs(
            self.actor,
            observation,
            motion_prompt,
            language=language,
            prompt_rgb=prompt_rgb,
            prompt_depth=prompt_depth,
        )
        # Public input assembly masks the entire history before the most recent observation.
        # This conservative prefix is known from shapes even if all current points are invalid.
        skip = (self.obs_horizon - 1) * observation.tracked_points.shape[2]

        def sample(rng):
            out = self.predict_executable_action(
                context,
                tokens,
                use_ema=use_ema,
                rng=rng,
                world_points=True,
                public_skip=skip,
            )
            return {
                "actions": out["executable_action"],
                "future_points": out["future_task_flows"][..., :3],
            }

        with self.image_lock:
            if seed is None:
                return sample(None)
            device = observation.rgb.device
            state = self.rng.get_state()
            try:
                with torch.random.fork_rng(devices=[device]):
                    torch.manual_seed(int(seed))
                    self.rng.manual_seed(int(seed))
                    return sample(torch.Generator(device=device).manual_seed(int(seed)))
            finally:
                self.rng.set_state(state)

    def _supports_frame(self, observation, sources):
        return (
            self.encoder_type == "siglip2"
            and observation.rgb.is_cuda
            and all(x.dtype == torch.uint8 for x in sources[:3])
            and all(
                x is None or x.dtype == torch.float32
                for x in (*sources[3:], observation.extrinsics)
            )
            and (
                sources[0].shape[1:3] != (224, 224)
                or sources[4].shape[1:3] == (224, 224)
            )
            and self.feature_extractor.action_dim == 10
            and self.feature_extractor.flow_dim == 4
        )

    @torch.no_grad()
    def prepare(
        self,
        observation,
        motion_prompt=None,
        *,
        language=None,
        prompt_rgb=None,
        prompt_depth=None,
        use_ema=True,
    ):
        """Bind fixed model weights, input shapes and prompt mode for a streaming session."""
        from .observation import public_sources
        from .prepared import PreparedPrediction

        if not isinstance(self.executor, FlowExecutor) or self.executor.cuda_graph:
            raise ValueError("prepared frames require the resident VDCores executor")
        sources, strings = public_sources(
            self.actor, observation, motion_prompt, language, prompt_rgb, prompt_depth
        )
        if not self._supports_frame(observation, sources) or self.timesteps_test <= 0:
            raise ValueError(
                "prepared frames require the raw SigLIP2 observation layout"
            )
        with self.image_lock, torch.cuda.device(observation.rgb.device):
            plan = self._predict_public(
                observation, sources, strings, 0, use_ema, None, prepare_only=True
            )
            return PreparedPrediction(
                self,
                plan,
                self.public_plan,
                observation,
                motion_prompt,
                strings if language is not None else None,
                prompt_rgb,
                prompt_depth,
            )

    def _predict_public(
        self, observation, sources, strings, seed, use_ema, frame, *, prepare_only=False
    ):
        from .observation import PublicPrediction

        features = self.nets["feature_extractor"]
        if use_ema and self.ema_model is not None:
            self._sync_emanet()
            features = self.ema_nets["feature_extractor"]
        wrist = observation.wrist_rgb is not None
        key = (
            features,
            strings,
            wrist,
            self.obs_horizon,
            self.pred_horizon,
            tuple(self.additional_times),
            self.max_language_len,
            self.pointcloud_n_points,
            self.hide_proprio_history,
            tuple(None if x is None else (x.shape, x.dtype, x.device) for x in sources),
        )
        if self.public_plan is None or self.public_plan.key != key:
            self.public_plan = PublicPrediction(
                self.actor, features, sources, strings, wrist, key
            )
        plan = self.public_plan
        plan.prepare(self.actor, sources, seed)
        skip = (self.obs_horizon - 1) * observation.tracked_points.size(2)
        output = self.executor.run(
            features.decoder,
            plan.ctx,
            plan.obs,
            0.001,
            self.timesteps_test,
            self.cache_context,
            None,
            output_actor=self.actor,
            extrinsics=observation.extrinsics,
            perception=plan.perception,
            world_points=True,
            public_skip=skip,
            frame=frame,
            prepare_only=prepare_only,
        )
        if prepare_only:
            return output
        return {
            "actions": output["action"]["token_data"][
                :, self.obs_horizon : self.obs_horizon + self.act_horizon
            ],
            "future_points": output["flow"]["token_data"][
                :, self.obs_horizon :, ..., :3
            ],
        }

    def __getattr__(self, name):
        return getattr(self.actor, name)

    def _sync_emanet(self):
        dirty = self.actor._ema_nets_dirty
        self.actor._sync_emanet()
        if dirty and self.actor.ema_model is not None:
            # Upstream EMA writes through .data, bypassing parameter version counters.
            torch.autograd.graph.increment_version(
                self.actor.ema_nets["feature_extractor"].parameters()
            )

    def get_output_with_nets(
        self,
        nets,
        context,
        obs,
        rng=None,
        start_pred_t=0.001,
        world_points=False,
        public_skip=None,
        **kwargs,
    ):
        output, _ = self._sample(
            nets,
            context,
            obs,
            rng,
            start_pred_t,
            _ENCODED_SPEC,
            world_points,
            public_skip,
        )
        return output

    def get_output_with_nets_and_task_latent(
        self, nets, context, obs, rng=None, start_pred_t=0.001, latent=None, **kwargs
    ):
        return self._sample(nets, context, obs, rng, start_pred_t, latent)

    @torch.no_grad()
    def _sample(
        self,
        nets,
        context,
        obs,
        rng,
        start_pred_t,
        latent,
        world_points=False,
        public_skip=None,
    ):
        with self.image_lock, torch.cuda.device(context["image"]["token_data"].device):
            downstream = torch.cuda.current_stream()
            encoder_stream = torch.cuda.Stream()
            features = nets["feature_extractor"]
            resident_output = (
                isinstance(self.executor, FlowExecutor) and not self.executor.cuda_graph
            )
            wrist = context["gripper_image"]
            resident_perception = (
                resident_output
                and self.encoder_type == "siglip2"
                and context["depth"]["token_data"].shape[1:] == (224, 224)
                and context["flow_spec_context"]["initial_depth"].shape[1:]
                == (224, 224)
                and wrist["token_data"].shape[1:] == (3, 224, 224)
                and context["image"]["token_data"].shape[1:] == (3, 224, 224)
                and context["flow_spec_context"]["initial_image"].shape[1:]
                == (3, 224, 224)
            )
            leaves, spec_tree, signature = image_inputs(context, obs)
            key = (
                spec_tree,
                resident_perception,
                signature,
                features.context_encoder,
                self.rng,
                self.encoder_type,
                self.pointcloud_n_points,
                self.max_language_len,
                torch.get_float32_matmul_precision(),
            )
            if self.image_plan is None or key != self.image_plan.key:
                if self.image_plan is not None:
                    self.image_plan.event.synchronize()
                self.image_plan = ImagePlan(
                    self.actor,
                    features.context_encoder,
                    leaves,
                    spec_tree,
                    key,
                    resident_perception=resident_perception,
                )
            tokens = self.image_plan.run_conversion(leaves)
            # Both tasks consume the conversion. Enqueue RNG draws in upstream order.
            encoder_stream.wait_stream(downstream)
            normalized = self.normalize(tokens)
            if (
                resident_perception
                and start_pred_t <= PRED_T_KNOWN - 0.5 / self.timesteps_test
            ):
                self.image_plan.reserve_noise(normalized, rng)
            else:
                normalized = self.generate_inference_action_noise(
                    normalized, rng=rng, pred_t=start_pred_t
                )
            with torch.cuda.stream(encoder_stream):
                encoded, (spec, valid) = self.image_plan.run_encoder()
                if latent is _ENCODED_SPEC:
                    spec, valid = spec[:, 0], valid[:, 0]
                else:
                    batch = encoded[0].shape[0]
                    spec = (
                        features.task_latent[None].expand(batch, -1, -1)
                        if latent is None
                        else latent
                    )
                    valid = torch.ones(batch, dtype=torch.bool, device=spec.device)
                encoded = UMAContextEncoder.stack_spec_tokens(spec, valid, encoded)
            downstream.wait_stream(encoder_stream)
            for t in encoded:
                t.record_stream(downstream)
            strings = context["language_instructions"]["token_data"].tolist()
            if latent is not _ENCODED_SPEC:
                prompt_mode = "latent"
            elif not any(t.strip() for t in strings):
                prompt_mode = "motion"
            elif public_skip is not None and all(t.strip() for t in strings):
                prompt_mode = "language"
            else:
                prompt_mode = "both"
            output_options = (
                {
                    "output_actor": self.actor,
                    "world_points": world_points,
                    "public_skip": public_skip,
                    "perception": PerceptionInputs(
                        features.context_encoder,
                        self.actor.feature_extractor.missing_gripper_embedding,
                        prompt_mode,
                        self.pointcloud_n_points,
                        (
                            context["image"]["token_data"],
                            wrist["token_data"],
                            context["flow_spec_context"]["initial_image"],
                            wrist["valid_mask"],
                            *self.image_plan.geometry,
                            self.image_plan.rng_device,
                        ),
                    )
                    if resident_perception
                    else None,
                    "extrinsics": context["extrinsics"]["token_data"],
                }
                if resident_output
                else {}
            )
            result = self.executor.run(
                features.decoder,
                encoded,
                normalized,
                start_pred_t,
                self.timesteps_test,
                self.cache_context,
                None if latent is _ENCODED_SPEC else (-2.0, 2.0),
                **output_options,
            )
            if not resident_output:
                result = self.convert_outputs(context, self.unnormalize(result))
            action = result["action"]["token_data"]
            flow = result["flow"]["token_data"]
            horizon = slice(self.obs_horizon, self.obs_horizon + self.act_horizon)
            output = TensorDict.from_dict(
                dict(
                    result,
                    executable_action=action[:, horizon],
                    future_flows=flow[:, horizon],
                    future_task_flows=flow[:, self.obs_horizon :],
                ),
                batch_size=(action.shape[0],),
            )
            self.image_plan.event.record(downstream)
            return output, spec
