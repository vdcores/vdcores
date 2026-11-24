"""Compare complete predictions in fresh client processes, with a separate phase-timing pass."""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from uma.inference import load_model, predict

from .backend import VDCoresActor
from .execution import FlowExecutor, operands
from .flow import flow_times
from .verify import check_channels, inputs


class ReleasedGraph:
    """Benchmark the released decoder and Euler recurrence at one input signature."""

    def __init__(self):
        self.graph = None
        self.profile = False
        self.stats = {}

    def run(self, decoder, ctx, obs, start, count, cache, clip):
        bind_ms = 0.0
        if self.graph is None:
            begin = perf_counter()
            self.ctx = tuple(x.clone() for x in ctx)
            self.obs = torch.utils._pytree.tree_map(torch.clone, obs)
            self.inputs = operands(self.ctx, self.obs)
            times, dt = flow_times(start, count, ctx[0].device)

            def solve():
                state = dict(self.obs)
                t = torch.full((ctx[0].shape[0],), start, device=ctx[0].device, dtype=torch.float32)
                for _ in range(len(times)):
                    field = decoder(self.ctx, state, pred_t=t)
                    for name in ("action", "flow"):
                        item = state[name]
                        data = item["token_data"]
                        state[name] = dict(
                            item,
                            token_data=torch.where(
                                item["pred_mask"][..., None],
                                data + field[name]["token_data"] * dt,
                                data,
                            ),
                        )
                    t += dt
                return state

            solve()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.results = solve()
            bind_ms = 1000 * (perf_counter() - begin)
        for dst, src in zip(self.inputs, operands(ctx, obs), strict=True):
            dst.copy_(src)
        if self.profile:
            first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            first.record()
        self.graph.replay()
        self.stats = {"bind_ms": bind_ms}
        if self.profile:
            last.record()
            last.synchronize()
            self.stats["graph_solve_ms"] = first.elapsed_time(last)
        return self.results


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample")
    parser.add_argument(
        "backend", choices=("upstream", "vdcores", "cudagraph", "upstream-cudagraph")
    )
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--reference", help="upstream output NPZ to check")
    parser.add_argument("--save", help="write the measured prediction to NPZ")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--language", help="use this instruction in place of the motion prompt")
    parser.add_argument("--no-wrist", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.batch < 1:
        parser.error("repeats and batch must be positive")
    start = perf_counter()
    actor = load_model()
    obs, prompts = inputs(args.sample, args.batch, args.language)
    if args.no_wrist:
        obs.wrist_rgb = None
    torch.cuda.synchronize()
    load_ms = (perf_counter() - start) * 1000
    executor = None
    if args.backend == "upstream-cudagraph":
        executor = ReleasedGraph()
    elif args.backend != "upstream":
        executor = FlowExecutor(cuda_graph=args.backend == "cudagraph")
    runner = actor if executor is None else VDCoresActor(actor, executor=executor)

    def prediction():
        return predict(runner, obs, seed=args.seed, **prompts)

    times = []
    for rep in range(args.repeats + 1):
        begin = perf_counter()
        out = prediction()
        torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - begin))
        print(f"{args.backend} pass {rep} {times[-1]:.2f} ms", flush=True)
        if rep == 0:
            first_bind = executor.stats.get("bind_ms", 0) if executor else 0
    if args.save:
        np.savez(args.save, **{k: v.cpu().numpy() for k, v in out.items()})
    errors = {}
    if args.reference:
        with np.load(args.reference) as saved:
            for k, value in out.items():
                ref = torch.from_numpy(saved[k]).to(value.device)
                if k == "actions":
                    check_channels(value, ref)
                else:
                    torch.testing.assert_close(value, ref, rtol=0, atol=0.001)
                errors[k] = (ref - value).abs().max().item()
    report = defaultdict(list)
    stamps = {}

    def stamp(label):
        torch.cuda.synchronize()
        stamps[label] = perf_counter()

    def mark_first(obj, attr, label):
        original = getattr(obj, attr)

        def wrapped(*a, **kw):
            if label not in stamps:
                stamp(label)
            return original(*a, **kw)

        return patch.object(obj, attr, wrapped)

    for _ in range(args.repeats):
        stamps.clear()
        with ExitStack() as patches:
            if executor is None:
                patches.enter_context(mark_first(actor, "convert_image_to_inputs", "encode"))
                nets = actor.ema_nets if actor.ema_model is not None else actor.nets
                patches.enter_context(
                    mark_first(nets["feature_extractor"].decoder, "forward", "solve")
                )
            else:
                patches.enter_context(mark_first(runner, "_sample", "encode"))
                executor.profile = True
                patches.enter_context(mark_first(executor, "run", "solve"))
            patches.enter_context(mark_first(actor, "unnormalize", "output"))
            stamp("start")
            prediction()
            stamp("end")
        for label, a, b in (
            ("input_and_ema_ms", "start", "encode"),
            ("preprocess_and_encode_ms", "encode", "solve"),
            ("solve_boundary_ms", "solve", "output"),
            ("output_ms", "output", "end"),
        ):
            report[label].append(1000 * (stamps[b] - stamps[a]))
        if executor:
            for k, v in executor.stats.items():
                if k.endswith("_ms"):
                    report[k].append(v)
    print(
        json.dumps(
            {
                "backend": args.backend,
                "model_and_sample_load_ms": load_ms,
                "first_ms": times[0],
                "first_bind_ms": first_bind,
                "warm_ms": median(times[1:]),
                "warm_samples": times[1:],
                "phases": {k: median(v) for k, v in report.items()},
                "max_abs": errors,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
