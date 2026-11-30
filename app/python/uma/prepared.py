"""A fixed UMA program with producer and consumer views for each resident ring slot."""

from contextlib import contextmanager
from dataclasses import fields

import torch

from .observation import public_sources


class PreparedPrediction:
    """Keep weights, camera layout and prompt mode fixed until the next prepare call."""

    def __init__(
        self,
        policy,
        solve,
        raw,
        observation,
        motion,
        language,
        prompt_rgb,
        prompt_depth,
    ):
        self.policy, self.solve, self.raw = policy, solve, raw
        self.client = solve.client
        self.observation_type = type(observation)
        self.language = language
        self.horizon = policy.obs_horizon
        self.action_end = self.horizon + policy.act_horizon

        def layout(x):
            return (x.shape, x.dtype) if x is not None else None

        self.observation_layout = {
            f.name: layout(getattr(observation, f.name)) for f in fields(observation)
        }
        self.prompt_layout = {
            name: layout(x)
            for name, x in (
                ("motion_prompt", motion),
                ("prompt_rgb", prompt_rgb),
                ("prompt_depth", prompt_depth),
            )
            if x is not None
        }
        # Row tracing adds a diagnostic transfer after execution.
        binding = solve.binding
        if binding.inputs or any(
            dst is not binding.timeline for dst, _ in binding.outputs
        ):
            raise ValueError("this binding requires external staging")
        self.slots = self.client.prepare_slots(self._slot)

    def _slot(self, frame):
        def allocate(schema):
            return {
                k: frame.empty(*layout) if layout is not None else None
                for k, layout in schema.items()
            }

        observation = self.observation_type(**allocate(self.observation_layout))
        prompts = allocate(self.prompt_layout)
        if self.language is not None:
            prompts["language"] = self.language
        sources, _ = public_sources(
            self.policy.actor,
            observation,
            prompts.get("motion_prompt"),
            self.language,
            prompts.get("prompt_rgb"),
            prompts.get("prompt_depth"),
        )
        if not self.raw.has_motion:
            sources = sources[:-1]
        result = {
            key: frame.empty(x.shape, x.dtype) for key, x in self.solve.results.items()
        }
        operands = (
            *sources,
            observation.extrinsics,
            self.raw.seed_host,
            *result.values(),
        )
        outputs = {
            "actions": result["action"][:, self.horizon : self.action_end],
            "future_points": result["flow"][:, self.horizon :, ..., :3],
        }
        return observation, prompts, operands, outputs

    @contextmanager
    def frame(self, *, consumer_stream=None):
        """Lease a slot. Its sensor, prompt and output tensors persist through repeated leases."""
        with self.client.frame(consumer_stream=consumer_stream) as lease:
            yield PreparedFrame(self, lease, self.slots[lease.slot])

    def control_loop(self, *, capture, consume):
        """Optional host adapter for capture(observation, prompts) and consume(outputs).

        submit(seed=...).result() returns the consumer's result after its device
        work finishes. Make a copy inside consume to keep data beyond the lease.
        """
        from dae.host_vm import FrameCores

        def read_sensor(lease, seed):
            observation, prompts, _, _ = self.slots[lease.slot]
            capture(observation, prompts)

        def restart(lease, seed):
            frame = PreparedFrame(self, lease, self.slots[lease.slot])
            frame._execute(seed, counter_completion=True)

        def read_outputs(lease, seed):
            return consume(dict(self.slots[lease.slot][3]))

        return FrameCores(self.client, read_sensor, restart, read_outputs)


class PreparedFrame:
    def __init__(self, program, lease, slot):
        self.program, self.lease = program, lease
        self.observation, self.prompts, self.operands, self.outputs = slot
        self.submitted = False

    def publish(self, producer_stream=None):
        """Publish sensor writes when their CUDA stream reaches this point."""
        if self.submitted:
            raise ValueError("the frame was already submitted")
        self.lease.publish(producer_stream)

    def submit(self, *, seed=None):
        """Restart the entire resident GPU program once and return borrowed output views."""
        self._execute(seed, counter_completion=False)
        return dict(self.outputs)

    def _execute(self, seed, *, counter_completion):
        program = self.program
        with program.policy.image_lock, torch.cuda.device(self.lease.storage.device):
            if self.submitted or self.lease.closed:
                raise ValueError("submit requires an active, unsubmitted frame")
            program.raw.prepare_seed(program.policy.actor, seed)
            self.submitted = True
            binding = program.solve.binding
            _, stats = program.client.execute(
                binding,
                binding.stage,
                binding.finish,
                self.operands,
                self.lease,
                ready=not binding.outputs,
                measure=program.policy.executor.profile,
                counter_completion=counter_completion,
            )
            program.policy.executor.stats = stats
