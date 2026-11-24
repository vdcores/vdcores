"""Compare released UMA and VDCores on the recorded sample, including preparation."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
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
            for k in ("rgb", "depth", "intrinsics", "extrinsics", "tracked_points", "wrist_rgb")
        },
        proprioception=batched(
            proprioception_from_pose(a["eef_position"], a["eef_quaternion_wxyz"], a["gripper"])
        ),
    )
    if language:
        return observation, {"language": language}
    return observation, {k: batched(a[k]) for k in ("motion_prompt", "prompt_rgb", "prompt_depth")}


def check_channels(actual, reference):
    # Inputs have XYZ in metres followed by unitless channels.
    torch.testing.assert_close(actual[..., :3], reference[..., :3], atol=0.001, rtol=0)
    torch.testing.assert_close(actual[..., 3:], reference[..., 3:], atol=0.01, rtol=0)


@torch.no_grad()
def check_refresh(actor, observation, prompts, seed):
    changed_points = observation.tracked_points.clone()
    changed_points[:, -1, -1, -1] = 0
    changed = replace(observation, rgb=observation.rgb.flip([2]), tracked_points=changed_points)
    references = [
        predict(actor, obs, seed=seed + i, **prompts)
        for i, obs in enumerate((observation, changed))
    ]
    assert not torch.equal(references[0]["actions"], references[1]["actions"])
    for graph in (False, True):
        runner = VDCoresActor(actor, executor=FlowExecutor(cuda_graph=graph))
        plans = None
        for i, obs in enumerate((observation, changed)):
            actual = predict(runner, obs, seed=seed + i, **prompts)
            check_channels(actual["actions"], references[i]["actions"])
            torch.testing.assert_close(
                actual["future_points"], references[i]["future_points"], atol=0.001, rtol=0
            )
            current = runner.image_plan, runner.executor.plan
            if plans is not None:
                assert current == plans
            plans = current
        print(
            f"{'CUDA Graph' if graph else 'VDCores'} reused both bindings for changed image, point validity and seed."
        )


@torch.no_grad()
def check_latent(actor, observation, prompts, seed):
    context, tokens = build_inputs(actor, observation, **prompts)
    device = observation.rgb.device
    # Use the actual conditioning network to produce a supplied latent distinct
    # from the learned prompt. Language inputs can also supply specification tokens.
    converted, _, _ = actor.convert_image_to_inputs(context, tokens)
    features = actor.nets["feature_extractor"]
    _, (spec, _) = features.context_encoder(converted, features.missing_gripper_embedding)
    vm = VDCoresActor(actor)
    for name, supplied, ema in (("learned", None, False), ("supplied", spec[:, 0], True)):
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
        "--no-wrist", action="store_true", help="use the learned missing-wrist embedding"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--check-latent",
        action="store_true",
        help="check learned and supplied task latents",
    )
    p.add_argument(
        "--uncached", action="store_true", help="also time the VM with context recomputed"
    )
    p.add_argument(
        "--check-refresh",
        action="store_true",
        help="vary the image, validity and seed within one binding",
    )
    args = p.parse_args()
    if args.batch < 1 or args.repeats < 0:
        p.error("batch must be positive and repeats must be nonnegative")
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
            out = predict(runner, obs, seed=args.seed, **kwargs)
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
    if args.check_refresh:
        check_refresh(actor, obs, kwargs, args.seed)
    if args.check_latent:
        check_latent(actor, obs, kwargs, args.seed)


if __name__ == "__main__":
    main()
