"""Bind a static solve to fresh observations and keep its workspaces alive across calls."""

import threading
from time import perf_counter

import torch
from dae.resident import ResidentClient, RowBinding

from .flow import flow_skip, flow_times, lower_flow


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
    def __init__(self, client, dec, ctx, obs, start, count, cache, clip, skip, times_dt):
        self.dec = dec
        self.times_dt = times_dt  # The preparation graph reads this external CUDA allocation.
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
        if client is None:
            from .torch_tasks import TorchTasks, flex_mask

            options.update(task_factory=TorchTasks, mask_factory=flex_mask)

        self.prepare = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.prepare):
            output, tasks, prefix, steps = lower_flow(
                dec, self.ctx, self.obs, start, count, initialized=init, **options
            )
        self.tasks = tasks  # Retain every captured external operand and view.
        self.results = {key: output[key]["token_data"] for key in ("action", "flow")}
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
            self.binding = RowBinding(client, tasks, prefix, steps, init, self.results.values())
            # Capture the transfers, including reinitialization of counted edges.
            # Graph capture records these commands without writing the shared slab.
            with torch.cuda.graph(self.graph):
                self.binding.stage()
        self.event = torch.cuda.Event()
        self.event.record()

    def run(self, ctx, obs, profile=False):
        spans = {}

        def timed(name, fn):
            if not profile:
                return fn()
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            result = fn()
            end.record()
            spans[name] = begin, end
            return result

        torch.cuda.current_stream().wait_event(self.event)

        def refresh():
            for dst, src in zip(self.sources, operands(ctx, obs), strict=True):
                dst.copy_(src)
            self.prepare.replay()

        timed("operand_refresh_ms", refresh)
        if self.client is None:
            timed("graph_solve_ms", self.graph.replay)
            stats = {}
        else:
            _, stats = self.client.execute(
                self.binding,
                lambda: timed("stage_ms", self.graph.replay),
                lambda: timed("retrieve_ms", self.binding.finish),
            )
        result = dict(obs)
        for name, data in self.results.items():
            result[name] = dict(obs[name], token_data=data.clone())
        self.event.record()
        if profile:
            self.event.synchronize()
            stats.update({k: a.elapsed_time(b) for k, (a, b) in spans.items()})
        return result, stats


class FlowExecutor:
    """Cache the current shape binding. All signatures use the same external instruction image."""

    def __init__(self, socket=None, *, cuda_graph=False):
        self.socket = socket
        self.cuda_graph = cuda_graph
        self.client = self.plan = self.key = None
        self.lock = threading.Lock()
        self.stats = {}
        self.profile = False

    @torch.no_grad()
    def run(self, decoder, ctx, obs, start, count, cache, clip):
        with self.lock:
            skip = flow_skip(obs["flow"])
            device = ctx[0].device
            key = (
                decoder,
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
                    return obs
                if not self.cuda_graph and (
                    self.client is None or self.client.arena.device != device
                ):
                    self.client = ResidentClient(self.socket)
                if self.plan is not None:
                    self.plan.event.synchronize()
                self.plan = PreparedSolve(
                    self.client, decoder, ctx, obs, start, count, cache, clip, skip, times_dt
                )
                self.key = key
                setup_ms = 1000 * (perf_counter() - begin)
            result, self.stats = self.plan.run(ctx, obs, self.profile)
            self.stats["bind_ms"] = setup_ms
            return result
