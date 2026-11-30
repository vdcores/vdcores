"""Compare released UMA and VDCores on the recorded sample, including preparation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from pathlib import Path
from statistics import median
from threading import Event
from time import perf_counter, sleep

import numpy as np
import torch
from dae import runtime
from uma.inference import (
    UMAObservation,
    build_inputs,
    load_model,
    predict,
    proprioception_from_pose,
)

from .backend import VDCoresActor
from .execution import FlowExecutor


def inputs(path, batch, language):
    with np.load(path) as f:
        a = {k: torch.from_numpy(f[k]).cuda() for k in f if f[k].dtype.kind != "U"}

    def batched(t):
        return t.unsqueeze(0).expand(batch, *t.shape)

    observation = UMAObservation(
        **{
            k: batched(a[k])
            for k in (
                "rgb",
                "depth",
                "intrinsics",
                "extrinsics",
                "tracked_points",
                "wrist_rgb",
            )
        },
        proprioception=batched(
            proprioception_from_pose(
                a["eef_position"], a["eef_quaternion_wxyz"], a["gripper"]
            )
        ),
    )
    if language:
        return observation, {"language": language}
    return observation, {
        k: batched(a[k]) for k in ("motion_prompt", "prompt_rgb", "prompt_depth")
    }


def frame_sample(frame, observation, prompts):
    """Populate one simulated camera frame, preserving storage offsets and input strides."""

    def put(value):
        if not isinstance(value, torch.Tensor):
            return value
        size = (
            1 + sum((n - 1) * stride for n, stride in zip(value.shape, value.stride()))
            if value.numel()
            else 0
        )
        storage = frame.empty((size,), value.dtype)
        storage.copy_(value.as_strided((size,), (1,)))
        return storage.as_strided(value.shape, value.stride())

    obs = replace(
        observation,
        **{f.name: put(getattr(observation, f.name)) for f in fields(observation)},
    )
    return obs, {key: put(x) for key, x in prompts.items()}


def fill_prepared_frame(frame, observation, prompts):
    """Simulate a producer filling the fixed input views from a recorded sample."""
    fill_sensor_views(frame.observation, frame.prompts, observation, prompts)


def fill_sensor_views(target, target_prompts, observation, prompts):
    for field in fields(observation):
        value = getattr(observation, field.name)
        if value is not None:
            getattr(target, field.name).copy_(value)
    for name, value in prompts.items():
        if isinstance(value, torch.Tensor):
            target_prompts[name].copy_(value)


def check_frame_cores(program, cases, prompts):
    """Exercise overlap, slot lifetime and restart recovery through the public loop."""
    capacity = len(program.slots)
    order = [cases[i % len(cases)] for i in range(capacity * 2 + 1)]
    recording = iter(order)
    captured, consumed, sender_started = Event(), Event(), Event()
    # Simulate completion of asynchronous sensor and controller DMA. Callbacks
    # can return while the private execution stream is still behind its gate.
    gates = torch.zeros(2, dtype=torch.int32, pin_memory=True)
    mailbox = program.client.ring.mailbox
    first_epoch = runtime.ring_load(mailbox, 0)

    def capture(target, target_prompts):
        source, _, _ = next(recording)
        runtime.wait_on_stream(gates, 0, 1, torch.cuda.current_stream().cuda_stream)
        fill_sensor_views(target, target_prompts, source, prompts)
        captured.set()

    def consume(outputs):
        saved = {k: torch.empty_like(v) for k, v in outputs.items()}
        runtime.wait_on_stream(gates, 1, 1, torch.cuda.current_stream().cuda_stream)
        for name, value in outputs.items():
            saved[name].copy_(value)
        consumed.set()
        return saved

    with program.control_loop(capture=capture, consume=consume) as loop:
        receipts = [loop.submit(seed=seed) for _, seed, _ in order[:capacity]]

        def submit_ninth():
            sender_started.set()
            return loop.submit(seed=order[capacity][1])

        with ThreadPoolExecutor(1) as sender:
            ninth = sender.submit(submit_ninth)
            try:
                assert sender_started.wait(10) and captured.wait(10)
                assert runtime.ring_load(mailbox, 0) == first_epoch
                runtime.ring_store(gates, 0, 1)
                assert consumed.wait(30)
                for receipt in receipts:
                    if receipt.done():
                        receipt.result()
                deadline = perf_counter() + 10
                last_epoch = (first_epoch + capacity - 1) % 2147483647 + 1
                while runtime.ring_load(mailbox, 4) != last_epoch:
                    assert perf_counter() < deadline, (
                        "a controller held the GPU workspace"
                    )
                    sleep(0.001)
                assert not ninth.done() and not any(r.done() for r in receipts)
            finally:
                runtime.ring_store(gates, 0, 1)
                runtime.ring_store(gates, 1, 1)
            receipts.append(ninth.result(timeout=30))
        receipts.extend(loop.submit(seed=seed) for _, seed, _ in order[capacity + 1 :])
    # close drains all commands. Receipts and retained copies survive slot reuse.
    for receipt, (_, _, expected) in zip(receipts, order, strict=True):
        assert receipt.done()
        for name, value in receipt.result().items():
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)

    source, seed, expected = cases[0]
    capture_calls = 0
    consume_calls = 0

    def fallible_capture(target, target_prompts):
        nonlocal capture_calls
        capture_calls += 1
        fill_sensor_views(target, target_prompts, source, prompts)
        if capture_calls == 1:
            raise ValueError("capture failure")

    def fallible_consume(outputs):
        nonlocal consume_calls
        consume_calls += 1
        saved = {k: v.clone() for k, v in outputs.items()}
        if consume_calls == 1:
            raise ValueError("controller failure")
        return saved

    with program.control_loop(
        capture=fallible_capture, consume=fallible_consume
    ) as loop:
        receipts = [loop.submit(seed=s) for s in (seed, 1 << 64, seed, seed)]
    for receipt, message in zip(
        receipts[:3], ("capture failure", "seed", "controller failure"), strict=True
    ):
        assert isinstance(receipt.exception(), ValueError) and message in str(
            receipt.exception()
        )
    for name, value in receipts[3].result().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
    assert capture_calls == 4 and consume_calls == 2


def check_channels(actual, reference):
    # Inputs have XYZ in metres followed by unitless channels.
    torch.testing.assert_close(actual[..., :3], reference[..., :3], atol=0.001, rtol=0)
    torch.testing.assert_close(actual[..., 3:], reference[..., 3:], atol=0.01, rtol=0)


@torch.no_grad()
def check_refresh(actor, observation, prompts, seed):
    changed_points = observation.tracked_points.clone()
    changed_points[:, -1, -1, -1] = 0
    changed = replace(
        observation, rgb=observation.rgb.flip([2]), tracked_points=changed_points
    )
    references = [
        predict(actor, obs, seed=seed + i, **prompts)
        for i, obs in enumerate((observation, changed))
    ]
    assert not torch.equal(references[0]["actions"], references[1]["actions"])
    for graph in (False, True):
        runner = VDCoresActor(actor, executor=FlowExecutor(cuda_graph=graph))
        plans = None
        for i, obs in enumerate((observation, changed)):
            actual = (
                predict(runner, obs, seed=seed + i, **prompts)
                if graph
                else runner.predict(obs, seed=seed + i, **prompts)
            )
            check_channels(actual["actions"], references[i]["actions"])
            torch.testing.assert_close(
                actual["future_points"],
                references[i]["future_points"],
                atol=0.001,
                rtol=0,
            )
            current = (
                runner.image_plan if graph else runner.public_plan,
                runner.executor.plan,
            )
            if plans is not None:
                assert current == plans
            plans = current
        print(
            f"{'CUDA Graph' if graph else 'VDCores'} reused both bindings for changed image, point validity and seed."
        )


@torch.no_grad()
def check_rng(actor, observation, prompts, count):
    """Compare independently seeded geometry and noise streams, including their final state."""
    vm = VDCoresActor(actor)
    device = observation.rgb.device
    vm.predict(observation, seed=0, **prompts)
    previous = actor.rng.get_state()
    worst = 0.0
    try:
        with torch.cuda.device(device), torch.random.fork_rng(devices=[device]):

            def reset(seed):
                torch.cuda.manual_seed(seed)
                actor.rng.manual_seed(seed + 1)

            for seed in range(count):
                reset(seed)
                ref = predict(actor, observation, **prompts)
                noise_state = torch.cuda.get_rng_state(device)
                geometry_state = actor.rng.get_state()
                reset(seed)
                actual = vm.predict(observation, **prompts)
                assert torch.equal(noise_state, torch.cuda.get_rng_state(device))
                assert torch.equal(geometry_state, actor.rng.get_state())
                check_channels(actual["actions"], ref["actions"])
                xyz = actual["future_points"]
                torch.testing.assert_close(
                    xyz, ref["future_points"], atol=0.001, rtol=0
                )
                worst = max(worst, (xyz - ref["future_points"]).abs().max().item())
    finally:
        actor.rng.set_state(previous)
    print(
        f"{count} RNG states passed, worst future-point component {1000 * worst:.3f} mm."
    )


@torch.no_grad()
def check_missing_sensors(actor, observation, prompts, seed):
    tracks = observation.tracked_points.clone()
    tracks[:, -1, :, -1] = 0
    empty = replace(
        observation,
        depth=torch.zeros_like(observation.depth),
        tracked_points=tracks,
        wrist_rgb=None,
    )
    ref = predict(actor, empty, seed=seed, **prompts)
    got = VDCoresActor(actor).predict(empty, seed=seed, **prompts)
    check_channels(got["actions"], ref["actions"])
    torch.testing.assert_close(
        got["future_points"], ref["future_points"], atol=0.001, rtol=0
    )
    print("Empty scene depth, missing wrist and invalid tracked points passed.")


@torch.no_grad()
def check_latent(actor, observation, prompts, seed):
    context, tokens = build_inputs(actor, observation, **prompts)
    device = observation.rgb.device
    # Use the actual conditioning network to produce a supplied latent distinct
    # from the learned prompt. Language inputs can also supply specification tokens.
    converted, _, _ = actor.convert_image_to_inputs(context, tokens)
    features = actor.nets["feature_extractor"]
    _, (spec, _) = features.context_encoder(
        converted, features.missing_gripper_embedding
    )
    vm = VDCoresActor(actor)
    for name, supplied, ema in (
        ("learned", None, False),
        ("supplied", spec[:, 0], True),
    ):
        results = []
        for runner in (actor, vm):
            torch.manual_seed(seed)
            actor.rng.manual_seed(seed)
            rng = torch.Generator(device=device).manual_seed(seed)
            results.append(
                runner.get_output_and_task_latent(
                    context, tokens, rng=rng, latent=supplied, use_ema=ema
                )
            )
        (reference, ref_spec), (actual, actual_spec) = results
        torch.testing.assert_close(actual_spec, ref_spec, atol=0, rtol=0)
        for bank in ("action", "flow"):
            expected = reference[bank]["token_data"]
            found = actual[bank]["token_data"]
            check_channels(found, expected)
            xyz_error = (found[..., :3] - expected[..., :3]).abs().max().item()
            print(
                f"{name} latent {bank} max position error {1000 * xyz_error:.3f} mm",
                flush=True,
            )
        for key in ("executable_action", "future_flows", "future_task_flows"):
            check_channels(actual[key], reference[key])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample", type=Path)
    p.add_argument("--checkpoint", default="uma_pretrain")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--language")
    p.add_argument(
        "--no-wrist",
        action="store_true",
        help="use the learned missing-wrist embedding",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--check-latent",
        action="store_true",
        help="check learned and supplied task latents",
    )
    p.add_argument(
        "--uncached",
        action="store_true",
        help="also time the VM with context recomputed",
    )
    p.add_argument(
        "--check-refresh",
        action="store_true",
        help="vary the image, validity and seed within one binding",
    )
    p.add_argument(
        "--check-missing-sensors",
        action="store_true",
        help="check simultaneous empty scene depth, invalid tracks and absent wrist",
    )
    p.add_argument(
        "--rng-cases",
        type=int,
        default=0,
        help="compare consecutive pairs of independent geometry and noise seeds",
    )
    p.add_argument(
        "--check-frames",
        action="store_true",
        help="check in-place ring predictions across wraps",
    )
    p.add_argument(
        "--check-frame-upstream",
        action="store_true",
        help="also enforce upstream model tolerances on the extended frame stress inputs",
    )
    args = p.parse_args()
    if args.batch < 1 or min(args.repeats, args.rng_cases) < 0:
        p.error("batch must be positive and repeats and rng-cases must be nonnegative")
    actor = load_model(args.checkpoint)
    obs, kwargs = inputs(args.sample, args.batch, args.language)
    if args.no_wrist:
        obs.wrist_rgb = None
    runners = [("upstream", actor), ("vdcores", VDCoresActor(actor))]
    if args.uncached:
        runners.append(("vdcores-recompute", VDCoresActor(actor, cache_context=False)))
    for name, runner in runners:
        samples = []
        for rep in range(args.repeats + 1):
            torch.cuda.synchronize()
            begin = perf_counter()
            out = (
                runner.predict(obs, seed=args.seed, **kwargs)
                if isinstance(runner, VDCoresActor)
                else predict(runner, obs, seed=args.seed, **kwargs)
            )
            torch.cuda.synchronize()
            elapsed = (perf_counter() - begin) * 1000
            print(f"{name} pass {rep} {elapsed:.2f} ms", flush=True)
            if rep:
                samples.append(elapsed)
        if samples:
            print(f"{name} warm median {median(samples):.2f} ms")
        if name == "upstream":
            reference = out
        else:
            for key in out:
                diff = (out[key] - reference[key]).abs()
                print(
                    f"{key} shape={list(diff.shape)} max_abs={diff.max().item():.7f} "
                    f"mean_abs={diff.mean().item():.7f}",
                    flush=True,
                )
            torch.testing.assert_close(
                out["future_points"], reference["future_points"], atol=0.001, rtol=0
            )
            check_channels(out["actions"], reference["actions"])
    if args.check_frames or args.check_frame_upstream:
        vm = runners[1][1]
        changed = replace(obs, rgb=255 - obs.rgb)
        cropped = replace(
            obs, rgb=obs.rgb[..., ::2, ::2, :], depth=obs.depth[..., ::2, ::2]
        )
        cropped_changed = replace(cropped, rgb=changed.rgb[..., ::2, ::2, :])
        cases = (obs, changed, cropped, cropped_changed)
        sources = [cases[i % len(cases)] for i in range(10)]
        # Collect staged predictions first so repeated inputs of the same
        # shape can reuse a warm binding on both transports.
        staged = [
            vm.predict(source, seed=args.seed + i, **kwargs)
            for i, source in enumerate(sources)
        ]
        for i, source in enumerate(sources):
            seed = args.seed + i
            with vm.frame() as frame:
                observation, prompts = frame_sample(frame, source, kwargs)
                actual = vm.predict(observation, seed=seed, frame=frame, **prompts)
                for name, value in actual.items():
                    assert (
                        value.untyped_storage().data_ptr()
                        == frame.storage.untyped_storage().data_ptr()
                    )
                    torch.testing.assert_close(value, staged[i][name], rtol=0, atol=0)
                if args.check_frame_upstream:
                    expected = predict(actor, source, seed=seed, **kwargs)
                    check_channels(actual["actions"], expected["actions"])
                    torch.testing.assert_close(
                        actual["future_points"],
                        expected["future_points"],
                        rtol=0,
                        atol=0.001,
                        msg=lambda message, seed=seed: f"seed {seed}: {message}",
                    )
        # Keep two compiled layouts alive and alternate owners of the shared
        # scratch arena. Each prepared slot retains its sensor and output views.
        programs = {s.rgb.shape: vm.prepare(s, **kwargs) for s in (obs, cropped)}
        for i, source in enumerate(sources):
            program = programs[source.rgb.shape]
            with program.frame(consumer_stream=torch.cuda.current_stream()) as frame:
                fill_prepared_frame(frame, source, kwargs)
                actual = frame.submit(seed=args.seed + i)
                for name, value in actual.items():
                    torch.testing.assert_close(value, staged[i][name], rtol=0, atol=0)
        try:
            frame.submit(seed=args.seed)
        except ValueError:
            pass
        else:
            raise AssertionError("a released frame accepted another generation")
        for shape, program in programs.items():
            check_frame_cores(
                program,
                [
                    (source, args.seed + i, staged[i])
                    for i, source in enumerate(sources)
                    if source.rgb.shape == shape
                ],
                kwargs,
            )
        print(
            "Direct, prepared and virtual-core frames passed across ring wrap, changed "
            "seeds and strided crops. Controller backpressure, drain and failure recovery passed."
        )
    if args.rng_cases:
        check_rng(actor, obs, kwargs, args.rng_cases)
    if args.check_missing_sensors:
        check_missing_sensors(actor, obs, kwargs, args.seed)
    if args.check_refresh:
        check_refresh(actor, obs, kwargs, args.seed)
    if args.check_latent:
        check_latent(actor, obs, kwargs, args.seed)


if __name__ == "__main__":
    main()
