"""Adapter for uma.inference.predict and UMA's closed-loop policy."""

import torch
from tensordict import TensorDict
from uma.policy.base import PolicyActor
from uma.policy.masked_policy import UMAActor, UMAContextEncoder

from .flow import prepare_flow

_ENCODED_SPEC = object()


class VDCoresActor:
    """Wrap a loaded UMA actor without changing its weights, RNG or public predictor."""

    # Let upstream select and synchronize EMA weights before dispatching the solve.
    predict_executable_action = PolicyActor.predict_executable_action
    predict_executable_action_with_nets = UMAActor.predict_executable_action_with_nets
    get_output_and_task_latent = UMAActor.get_output_and_task_latent

    def __init__(self, actor, *, cache_context=True):
        self.actor = actor
        self.cache_context = cache_context

    def __getattr__(self, name):
        return getattr(self.actor, name)

    def get_output_with_nets(self, nets, context, obs, rng=None, start_pred_t=0.001, **kwargs):
        output, _ = self._sample(nets, context, obs, rng, start_pred_t, _ENCODED_SPEC)
        return output

    def get_output_with_nets_and_task_latent(
        self, nets, context, obs, rng=None, start_pred_t=0.001, latent=None, **kwargs
    ):
        return self._sample(nets, context, obs, rng, start_pred_t, latent)

    @torch.no_grad()
    def _sample(self, nets, context, obs, rng, start_pred_t, latent):
        with torch.cuda.device(context["image"]["token_data"].device):
            downstream = torch.cuda.current_stream()
            encoder_stream = torch.cuda.Stream()
            converted, tokens, _ = self.convert_image_to_inputs(context, obs)
            # Both tasks consume the conversion. Enqueue RNG draws in upstream order.
            encoder_stream.wait_stream(downstream)
            normalized = self.generate_inference_action_noise(
                self.normalize(tokens), rng=rng, pred_t=start_pred_t
            )
            features = nets["feature_extractor"]
            with torch.cuda.stream(encoder_stream):
                encoded, (spec, valid) = features.context_encoder(
                    converted, self.feature_extractor.missing_gripper_embedding
                )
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
            integrated, program = prepare_flow(
                features.decoder,
                encoded,
                normalized,
                start_pred_t,
                self.timesteps_test,
                cache_context=self.cache_context,
                velocity_clip=None if latent is _ENCODED_SPEC else (-2.0, 2.0),
            )
            if program is not None:
                program.launch()
            result = self.convert_outputs(context, self.unnormalize(integrated))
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
            return output, spec
