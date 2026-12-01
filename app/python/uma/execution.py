"""Bind a static solve to fresh observations and keep its workspaces alive across calls."""

import threading
from time import perf_counter

import torch
from dae import runtime
from dae.resident import ResidentClient, RowBinding
from dae.row_tasks import RowTasks

from .flow import FlowConstants, flow_skip, flow_times, lower_flow
from .masks import lower_masks
from .observation import RAW_IMAGE, public_rows
from .output import normalization_key, output_tasks
from .text import TEXT_IMAGE, text_rows
from .vision import perception_rows


def operands(context, obs):
    return (
        *context,
        obs["flow_mean"],
        obs["action_mean"],
        *(
            obs[name][key]
            for name in ("flow", "action")
            for key in ("token_data", "pred_mask", "valid_mask")
        ),
    )


class PreparedSolve:
    def __init__(
        self,
        client,
        dec,
        ctx,
        obs,
        start,
        count,
        cache,
        clip,
        skip,
        times_dt,
        precision,
        output_actor=None,
        extrinsics=None,
        perception=None,
        world_points=False,
        direct=False,
    ):
        self.dec = dec
        self.times_dt = (
            times_dt  # The preparation graph reads this external CUDA allocation.
        )
        self.ctx = tuple(x.contiguous().clone() for x in ctx)
        self.obs = dict(obs)
        for name in ("action", "flow"):
            self.obs[name + "_mean"] = obs[name + "_mean"].contiguous().clone()
            self.obs[name] = {
                key: obs[name][key].contiguous().clone()
                for key in ("token_data", "pred_mask", "valid_mask")
            }
        self.sources = operands(self.ctx, self.obs)
        init = []
        options = {
            "cache_context": cache,
            "velocity_clip": clip,
            "skip": skip,
            "times_dt": times_dt,
        }
        live = (
            dec.cls_token_time.shape[1]
            + obs["flow"]["pred_mask"][0].numel()
            - skip
            + obs["action"]["pred_mask"][0].numel()
        )
        c, d = ctx[0].shape[1:]
        isolated = cache and dec.isolate_context and c > 0
        widths = [
            m.mlp.fc1.out_features
            for pair in zip(dec.layers_keypoint, dec.layers_time, strict=True)
            for m in pair
        ]
        scaled = (
            precision == "scaled_fp16"
            and torch.get_float32_matmul_precision() != "highest"
            and d == 384
            and all(n == 1536 for n in widths)
            and (min(live, c) if isolated else live + c) >= 32
            and live + (-live % 64 if isolated else 0) + c <= 1024
        )
        constants = FlowConstants(
            dec,
            times_dt[0],
            client is not None,
            scaled,
            ctx[0].shape[0],
            fold_inputs=perception is not None,
            compute_groups=client.info.get("compute_groups", 1) if client else 1,
        )
        scaled = bool(constants.weights)
        self.precision = "scaled_fp16" if scaled else "tf32"
        if client is None:
            from .torch_tasks import ScaledTorchTasks, TorchTasks, flex_mask

            options.update(
                task_factory=ScaledTorchTasks if scaled else TorchTasks,
                mask_factory=flex_mask,
            )
        elif scaled:
            from dae.row_tasks import NarrowRows

            options["task_factory"] = NarrowRows
        self.constants = constants
        options["constants"] = constants
        mask_plans = []
        self.perception_buffers = ()
        if perception is not None:
            self.perception_buffers = tuple(
                x.contiguous().clone() for x in perception.tensors
            )
            bank_program = RowTasks()
            options["resident_banks"] = bank_program, self.perception_buffers[-1]
            options["resident_masks"] = mask_plans
        self.prepare = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.prepare):
            output, tasks, prefix, steps = lower_flow(
                dec, self.ctx, self.obs, start, count, initialized=init, **options
            )
        self.tasks = tasks  # Retain every captured external operand and view.
        self.results = {key: output[key]["token_data"] for key in ("action", "flow")}
        fixed = list(constants.tensors(dec)) if client is not None else []
        if perception is not None:
            if prefix:
                destination = self.ctx[0]
                init.append(destination)
            else:
                # Uncached decoder starts from a copy of the full context after the live rows.
                destination = init[0][:, live:]
            front, immutable, scene_valid = perception_rows(
                perception,
                self.perception_buffers,
                destination,
                client.info["sms"] if client is not None else 1,
                client.info.get("compute_groups", 1) if client is not None else 1,
            )
            tasks[:0] = (
                bank_program.tasks + front + lower_masks(mask_plans, scene_valid)
            )
            fixed.extend(immutable)
        self.camera = None
        if output_actor is not None:
            self.camera = extrinsics.contiguous().clone()
            suffix, self.results, tables = output_tasks(
                output_actor, output, self.camera, world_points
            )
            tasks.extend(suffix)
            fixed.extend(tables)
        self.raw_buffers = ()
        if perception is not None:
            if perception.raw is None:
                raw_program = RowTasks()
                raw_program.idle(RAW_IMAGE, self.ctx[0].device)
                tasks[:0] = raw_program.tasks
            else:
                rng_bases = torch.empty_like(
                    perception.raw.seed_host, device=self.camera.device
                )
                self.raw_buffers = tuple(
                    torch.empty_like(x, memory_format=torch.contiguous_format)
                    for x in perception.raw.sources
                )
                tasks[:0] = public_rows(
                    perception.raw,
                    self.raw_buffers,
                    self.perception_buffers,
                    self.obs,
                    self.camera,
                    tables,
                    mask_plans,
                    dec,
                    skip,
                    rng_bases,
                )
                # All remaining read-only operands are fixed by the binding. The
                # public frontend refreshes the data-dependent intermediates in situ.
                dynamic = {
                    x.untyped_storage().data_ptr()
                    for x in (
                        *self.raw_buffers,
                        self.camera,
                        rng_bases,
                    )
                }
                fixed.extend(
                    x
                    for task in tasks
                    for x in task.tensors
                    if x is not None and x.untyped_storage().data_ptr() not in dynamic
                )
        once = 0
        if perception is not None:
            text_program = RowTasks()
            if perception.raw is None or perception.raw.text_ids is None:
                text_program.idle(TEXT_IMAGE, self.ctx[0].device)
            else:
                language, mask = self.perception_buffers[-4:-2]
                text_rows(
                    text_program,
                    perception.raw.text_ids,
                    mask[:, 1:].contiguous(),
                    perception.encoder.specification_encoder.language_spec_encoder.cls_token,
                    language,
                )
                fixed.extend(
                    x
                    for task in text_program.tasks
                    for x in task.tensors
                    if x is not None
                )
                once = len(text_program.tasks)
            tasks[:0] = text_program.tasks
        self.prepare.replay()
        self.client = client
        self.graph = torch.cuda.CUDAGraph()
        if client is None:
            # Warm Inductor and cuBLAS before capture. The masks produced by the
            # preparation graph are refreshed for every replay.
            from .torch_tasks import run_torch

            run_torch(tasks)
            with torch.cuda.graph(self.graph):
                run_torch(tasks)
        else:
            raw_external = self.raw_buffers
            if direct and not perception.raw.has_motion:
                # The language-only program uses a fixed invalid motion history.
                self.raw_buffers[-1].zero_()
                fixed.append(self.raw_buffers[-1])
                raw_external = raw_external[:-1]
            self.binding = RowBinding(
                client,
                tasks,
                prefix,
                steps,
                init,
                self.results.values(),
                fixed,
                suffix=self.camera is not None,
                frontend=bool(self.perception_buffers),
                once=once,
                external=(*raw_external, self.camera, rng_bases)
                if self.raw_buffers
                else (),
                fresh_outputs=bool(self.raw_buffers),
                # The direct frontend rewrites all observation-dependent rows.
                # The untouched class rows are fixed for this binding.
                fixed_initializers=bool(self.raw_buffers),
                direct=direct,
            )
            # Capture any mutable seed operands of the compatibility path.
            # Graph capture records these commands without writing the shared slab.
            if self.binding.inputs:
                with torch.cuda.graph(self.graph):
                    self.binding.stage()
        self.event = torch.cuda.Event()
        self.event.record()

    def run(
        self, ctx, obs, profile=False, extrinsics=None, perception=None, frame=None
    ):
        spans = {}

        def timed(name, fn):
            if not profile:
                return fn()
            begin, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            begin.record()
            result = fn()
            end.record()
            spans[name] = begin, end
            return result

        if frame is None or not self.event.query():
            torch.cuda.current_stream().wait_event(self.event)

        def refresh():
            if self.raw_buffers:
                return
            if self.perception_buffers:
                for dst, src in zip(
                    self.perception_buffers, perception.tensors, strict=True
                ):
                    dst.copy_(src)
            if self.camera is not None:
                self.camera.copy_(extrinsics)
            for dst, src in zip(self.sources, operands(ctx, obs), strict=True):
                dst.copy_(src)
            self.prepare.replay()

        timed("operand_refresh_ms", refresh)
        if self.client is None:
            timed("graph_solve_ms", self.graph.replay)
            stats = {}
        else:
            dynamic = ()
            if frame is not None:
                fresh = tuple(
                    frame.empty(x.shape, x.dtype) for x in self.results.values()
                )
                raw = perception.raw
                sources = raw.sources if raw.has_motion else raw.sources[:-1]
                dynamic = (*sources, extrinsics, raw.seed_host, *fresh)

            def stage():
                if self.raw_buffers and frame is None:
                    stream = torch.cuda.current_stream(self.camera.device)
                    runtime.stage_operands(
                        self.binding.external[:-1],
                        (*perception.raw.sources, extrinsics),
                        stream.cuda_stream,
                    )
                    self.binding.external[-1].copy_(
                        perception.raw.seed_host, non_blocking=True
                    )
                if self.binding.inputs:
                    self.graph.replay()

            snapshots, stats = self.client.execute(
                self.binding,
                lambda: timed("stage_ms", stage),
                lambda: timed("retrieve_ms", self.binding.finish),
                dynamic,
                frame,
                measure=profile,
                ready=frame is not None
                and not self.binding.inputs
                and not self.binding.outputs,
            )
            if frame is None:
                fresh = snapshots
        result = dict(obs) if self.camera is None else {}
        if self.raw_buffers:
            result = {
                name: {"token_data": data}
                for name, data in zip(self.results, fresh, strict=True)
            }
        else:
            for name, data in self.results.items():
                result[name] = dict(obs[name], token_data=data.clone())
        if (
            frame is None
            or profile
            or self.binding.outputs
            or not torch.cuda.current_stream().query()
        ):
            self.event.record()
        if profile:
            self.event.synchronize()
            stats.update({k: a.elapsed_time(b) for k, (a, b) in spans.items()})
        return result, stats


class FlowExecutor:
    """Cache the current shape binding. All signatures use the same external instruction image."""

    def __init__(self, socket=None, *, cuda_graph=False, precision="scaled_fp16"):
        if precision not in ("tf32", "scaled_fp16"):
            raise ValueError("precision must be tf32 or scaled_fp16")
        self.precision = precision
        self.socket = socket
        self.cuda_graph = cuda_graph
        self.client = self.plan = self.key = None
        self.lock = threading.Lock()
        self.stats = {}
        self.profile = False

    def frame(self, *, consumer_stream=None):
        with self.lock:
            if self.cuda_graph:
                raise ValueError("resident data slots require the VDCores backend")
            if self.client is None:
                self.client = ResidentClient(self.socket)
            client = self.client
        return client.frame(consumer_stream=consumer_stream)

    @torch.no_grad()
    def run(
        self,
        decoder,
        ctx,
        obs,
        start,
        count,
        cache,
        clip,
        *,
        output_actor=None,
        extrinsics=None,
        perception=None,
        world_points=False,
        public_skip=None,
        frame=None,
        prepare_only=False,
    ):
        with self.lock:
            direct = frame is not None or prepare_only
            skip = flow_skip(obs["flow"]) if public_skip is None else public_skip
            device = ctx[0].device
            key = (
                decoder,
                runtime.module_revision(decoder) or object(),
                self.precision,
                direct,
                world_points,
                perception.signature() if perception is not None else None,
                (normalization_key(output_actor), extrinsics.shape)
                if output_actor is not None
                else None,
                start,
                count,
                cache,
                clip,
                skip,
                decoder.isolate_context,
                decoder.hide_current_pose,
                torch.get_float32_matmul_precision(),
                device,
                tuple((x.shape, x.dtype) for x in operands(ctx, obs)),
            )
            setup_ms = 0.0
            if key != self.key:
                begin = perf_counter()
                times_dt = flow_times(start, count, device)
                if not len(times_dt[0]):
                    self.stats = {}
                    if output_actor is None:
                        return obs
                    output = output_actor.convert_outputs(
                        {"extrinsics": {"token_data": extrinsics}},
                        output_actor.unnormalize(obs),
                    )
                    if world_points:
                        from uma.policy.masked_policy import transform_3d

                        flow = output["flow"]["token_data"]
                        flow[..., :3] = transform_3d(
                            flow[..., :3], extrinsics.float(), is_action=False, inv=True
                        )
                    return output
                if not self.cuda_graph and (
                    self.client is None or self.client.arena.device != device
                ):
                    self.client = ResidentClient(self.socket)
                if self.plan is not None:
                    self.plan.event.synchronize()
                self.plan = PreparedSolve(
                    self.client,
                    decoder,
                    ctx,
                    obs,
                    start,
                    count,
                    cache,
                    clip,
                    skip,
                    times_dt,
                    self.precision,
                    output_actor,
                    extrinsics,
                    perception,
                    world_points,
                    direct,
                )
                self.key = key
                setup_ms = 1000 * (perf_counter() - begin)
            if prepare_only:
                self.plan.event.synchronize()
                return self.plan
            result, self.stats = self.plan.run(
                ctx, obs, self.profile, extrinsics, perception, frame
            )
            self.stats["bind_ms"] = setup_ms
            return result
