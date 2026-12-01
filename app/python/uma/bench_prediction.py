"""Compare complete predictions in fresh client processes, with a separate phase-timing pass."""

import argparse
import csv
import json
import os
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from uma.inference import load_model, predict

from .backend import VDCoresActor
from .execution import FlowExecutor, operands
from .flow import flow_times
from .verify import (
    check_channels,
    fill_prepared_frame,
    frame_sample,
    inputs,
)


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
                t = torch.full(
                    (ctx[0].shape[0],), start, device=ctx[0].device, dtype=torch.float32
                )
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
            first, last = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            first.record()
        self.graph.replay()
        self.stats = {"bind_ms": bind_ms}
        if self.profile:
            last.record()
            last.synchronize()
            self.stats["graph_solve_ms"] = first.elapsed_time(last)
        return self.results


def batch_graph_views(actor):
    """Benchmark control: compute all three vision feature maps in one CUDA batch."""
    from uma.tokenizers import language

    original = actor.convert_image_to_inputs

    def convert(context, tokens, *items):
        views = (
            context["image"]["token_data"],
            context["gripper_image"]["token_data"],
            context["flow_spec_context"]["initial_image"],
        )
        joined = language.tokenize_patch_features(
            torch.cat(views), views[0].device, False, actor.encoder_type
        )
        patches = dict(zip(map(id, views), joined.chunk(3), strict=True))
        with patch.object(
            language, "tokenize_patch_features", lambda x, **kw: patches[id(x)]
        ):
            return original(context, tokens, *items)

    actor.convert_image_to_inputs = convert


@torch.no_grad()
def resident_stage_times(plan):
    """Advance the device completion timestamp through the ordered public image."""
    from .depth import DEPTH_IMAGE
    from .masks import MASK_OPS
    from .observation import IMAGE
    from .output import OUTPUT_OP
    from .vision import PATCH

    ops = [t.op for t in plan.tasks]
    clocks = plan.binding.timeline.cpu().numpy()
    completed = np.maximum.accumulate(clocks[:, :, 2].max(axis=1))
    start = clocks[0, :, 0].min()
    masks = ops.index(MASK_OPS[0])
    phases = (
        ("text", ops.index(IMAGE)),
        ("observation_and_noise", ops.index(PATCH)),
        ("vision", ops.index(DEPTH_IMAGE[0])),
        ("geometry_and_prompt", masks),
        ("decoder_masks", masks + 4 * len(MASK_OPS)),
        ("flow_solve", ops.index(OUTPUT_OP)),
        ("output_conversion", len(ops)),
    )
    result = {}
    for name, end in phases:
        elapsed = completed[end - 1] - start
        result[name] = float(elapsed) / 1e6
        start = completed[end - 1]
    return result


def time_prepared_loop(program, observation, prompts, seed, repeats, compare_host):
    """Measure one restart from a populated raw frame through release of its outputs."""
    populated = set()
    stream = torch.cuda.current_stream(observation.rgb.device)
    for _ in program.slots:
        with program.frame() as frame:
            fill_prepared_frame(frame, observation, prompts)
            populated.add(frame.observation.rgb.data_ptr())
        stream.synchronize()
    if len(populated) != len(program.slots):
        raise RuntimeError("loop timing requires a dedicated resident ring")

    def device_step():
        with program.frame() as frame:
            frame.submit(seed=seed)
        stream.synchronize()

    intervals = {"resident_loop": []}
    steps = [(device_step, intervals["resident_loop"])]
    result = {}
    with ExitStack() as stack:
        if compare_host:
            start = perf_counter()
            loop = stack.enter_context(
                program.control_loop(capture=lambda *_: None, consume=lambda _: None)
            )
            result["host_core_bind_ms"] = 1000 * (perf_counter() - start)
            sensor = torch.cuda.Stream(device=observation.rgb.device)
            controller = torch.cuda.Stream(device=observation.rgb.device)

            def stream_step():
                with program.frame(consumer_stream=controller) as frame:
                    frame.publish(sensor)
                    frame.submit(seed=seed)
                controller.synchronize()

            intervals.update(virtual_core_loop=[], ring_loop=[])
            steps.extend(
                (
                    (
                        lambda: loop.submit(seed=seed).result(),
                        intervals["virtual_core_loop"],
                    ),
                    (stream_step, intervals["ring_loop"]),
                )
            )
        for step, _ in steps:
            step()
        for i in range(repeats):
            for step, samples in reversed(steps) if i % 2 else steps:
                start = perf_counter()
                step()
                samples.append(1000 * (perf_counter() - start))
    for name, samples in intervals.items():
        result[name + "_ms"] = median(samples)
        result[name + "_samples"] = samples
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample")
    parser.add_argument(
        "backend", choices=("upstream", "vdcores", "cudagraph", "upstream-cudagraph")
    )
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--reference", help="upstream output NPZ to check")
    parser.add_argument("--save", help="write the measured prediction to NPZ")
    parser.add_argument(
        "--placement-csv", help="write the bound VDCore range for each instruction"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument(
        "--language", help="use this instruction in place of the motion prompt"
    )
    parser.add_argument("--no-wrist", action="store_true")
    parser.add_argument(
        "--stream-completion",
        action="store_true",
        help="wait for prediction output on the calling CUDA stream in the wall-clock samples",
    )
    parser.add_argument(
        "--batch-views",
        action="store_true",
        help="batch all vision towers in the CUDA Graph control",
    )
    parser.add_argument(
        "--precision", choices=("tf32", "scaled_fp16"), default="scaled_fp16"
    )
    parser.add_argument(
        "--resident-phases",
        action="store_true",
        help="instrument resident stage times in a separate benchmark run",
    )
    parser.add_argument(
        "--resident-frame",
        action="store_true",
        help="time the predictor from a populated owner-backed data slot",
    )
    parser.add_argument(
        "--prepared-frame",
        action="store_true",
        help="bind stable sensor and output views and time one frame submission",
    )
    parser.add_argument(
        "--compare-host-cores",
        action="store_true",
        help="also time the host dispatcher and explicit stream adapters on the same slots",
    )
    args = parser.parse_args()
    if args.compare_host_cores and not args.prepared_frame:
        parser.error("--compare-host-cores requires --prepared-frame")
    if args.prepared_frame:
        args.resident_frame = True
    if args.resident_frame and args.backend != "vdcores":
        parser.error("--resident-frame requires vdcores")
    if args.placement_csv and args.backend != "vdcores":
        parser.error("--placement-csv requires vdcores")
    if args.resident_phases:
        if args.backend != "vdcores":
            parser.error("--resident-phases requires vdcores")
        os.environ["VDCORES_PROFILE_ROWS"] = "1"
    if args.repeats < 1 or args.batch < 1:
        parser.error("repeats and batch must be positive")
    start = perf_counter()
    actor = load_model()
    if args.batch_views:
        if args.backend != "cudagraph":
            parser.error("--batch-views requires cudagraph")
        batch_graph_views(actor)
    obs, prompts = inputs(args.sample, args.batch, args.language)
    if args.no_wrist:
        obs.wrist_rgb = None
    torch.cuda.synchronize()
    load_ms = (perf_counter() - start) * 1000
    executor = None
    if args.backend == "upstream-cudagraph":
        executor = ReleasedGraph()
    elif args.backend != "upstream":
        executor = FlowExecutor(
            cuda_graph=args.backend == "cudagraph", precision=args.precision
        )
    runner = actor if executor is None else VDCoresActor(actor, executor=executor)

    prepared = None
    prepare_ms = 0.0
    if args.prepared_frame:
        start = perf_counter()
        prepared = runner.prepare(obs, **prompts)
        prepare_ms = 1000 * (perf_counter() - start)

    @contextmanager
    def sample():
        if prepared is not None:
            with prepared.frame(consumer_stream=torch.cuda.current_stream()) as frame:
                fill_prepared_frame(frame, obs, prompts)
                torch.cuda.synchronize()
                yield None, None, frame
            return
        if args.resident_frame:
            with runner.frame(consumer_stream=torch.cuda.current_stream()) as frame:
                values, task = frame_sample(frame, obs, prompts)
                torch.cuda.synchronize()
                yield values, task, frame
        else:
            yield obs, prompts, None

    def prediction(values, task, frame):
        if prepared is not None:
            return frame.submit(seed=args.seed)
        if args.backend == "vdcores":
            return runner.predict(values, seed=args.seed, frame=frame, **task)
        return predict(runner, values, seed=args.seed, **task)

    wait_complete = (
        torch.cuda.current_stream().synchronize
        if args.stream_completion
        else torch.cuda.synchronize
    )
    times, preparation, submissions = [], [], []
    for rep in range(args.repeats + 1):
        entry = perf_counter()
        with sample() as params:
            begin = perf_counter()
            out = prediction(*params)
            submitted = perf_counter()
            wait_complete()
            times.append(1000 * (perf_counter() - begin))
            if args.resident_frame:
                preparation.append(1000 * (begin - entry))
                submissions.append(1000 * (submitted - begin))
                if rep == args.repeats and (args.save or args.reference):
                    # Comparisons below outlive the data lease.
                    out = {name: value.clone() for name, value in out.items()}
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
    loop_times = (
        time_prepared_loop(
            prepared, obs, prompts, args.seed, args.repeats, args.compare_host_cores
        )
        if prepared is not None
        else {}
    )
    report = defaultdict(list)
    stamps = {}

    def stamp(label):
        torch.cuda.synchronize()
        stamps[label] = perf_counter()

    def mark_first(obj, attr, label, end=None):
        original = getattr(obj, attr)

        def wrapped(*a, **kw):
            if label not in stamps:
                stamp(label)
            result = original(*a, **kw)
            if end is not None:
                stamp(end)
            return result

        return patch.object(obj, attr, wrapped)

    for _ in range(args.repeats):
        stamps.clear()
        if prepared is not None:
            executor.profile = True
            with sample() as params:
                stamp("start")
                prediction(*params)
                stamp("end")
            report["resident_executor_wall_ms"].append(
                1000 * (stamps["end"] - stamps["start"])
            )
            for k, v in executor.stats.items():
                if k.endswith("_ms"):
                    report[k].append(v)
            continue
        with ExitStack() as patches:
            if executor is None:
                patches.enter_context(
                    mark_first(actor, "convert_image_to_inputs", "encode")
                )
                nets = actor.ema_nets if actor.ema_model is not None else actor.nets
                patches.enter_context(
                    mark_first(nets["feature_extractor"].decoder, "forward", "solve")
                )
            else:
                patches.enter_context(mark_first(runner, "_sample", "encode"))
                if args.backend == "vdcores":
                    patches.enter_context(
                        mark_first(runner, "_predict_public", "encode")
                    )
                executor.profile = True
                patches.enter_context(
                    mark_first(
                        executor,
                        "run",
                        "solve",
                        "output" if args.backend == "vdcores" else None,
                    )
                )
            patches.enter_context(mark_first(actor, "unnormalize", "output"))
            with sample() as params:
                stamp("start")
                prediction(*params)
                stamp("end")
        for label, a, b in (
            ("input_and_ema_ms", "start", "encode"),
            ("preprocess_and_encode_ms", "encode", "solve"),
            (
                "resident_executor_wall_ms"
                if args.backend == "vdcores"
                else "solve_boundary_ms",
                "solve",
                "output",
            ),
            ("output_ms", "output", "end"),
        ):
            report[label].append(1000 * (stamps[b] - stamps[a]))
        if executor:
            for k, v in executor.stats.items():
                if k.endswith("_ms"):
                    report[k].append(v)
    if args.placement_csv:
        plan = executor.plan
        with open(args.placement_csv, "w", newline="") as dest:
            writer = csv.writer(dest)
            writer.writerow(
                (
                    "instruction_index",
                    "opcode",
                    "first_vdcore",
                    "participating_blocks",
                    "zero_extent",
                    "binding_reload_only",
                    "logical_tiles",
                    "compute_warpgroups_per_block",
                    "tile_passes",
                )
            )
            groups = plan.client.info.get("compute_groups", 1)
            for i, (task, first, count, once, tiles) in enumerate(
                zip(plan.tasks, *plan.binding.instruction_placement,
                    plan.binding.instruction_tiles, strict=True)
            ):
                writer.writerow(
                    (i, task.op, first, count, int(task.args[0] == 0), int(once),
                     tiles, groups, (tiles + count * groups - 1) // (count * groups))
                )
    print(
        json.dumps(
            {
                "backend": args.backend,
                "batch_views": args.batch_views,
                "wall_completion": "stream" if args.stream_completion else "device",
                **({"prepare_ms": prepare_ms, **loop_times} if prepared else {}),
                **(
                    {
                        "recorded_sample_into_frame_ms": median(preparation[1:]),
                        "submit_wall_ms": median(submissions[1:]),
                    }
                    if preparation
                    else {}
                ),
                "precision": executor.plan.precision
                if isinstance(executor, FlowExecutor)
                else "upstream",
                "model_and_sample_load_ms": load_ms,
                "first_ms": times[0],
                "first_bind_ms": first_bind,
                "warm_ms": median(times[1:]),
                "warm_samples": times[1:],
                "phases": {k: median(v) for k, v in report.items()},
                "max_abs": errors,
                **(
                    {"last_resident_stage_ms": resident_stage_times(executor.plan)}
                    if args.resident_phases
                    else {}
                ),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
