"""Compare released UMA and VDCores on the recorded sample, including preparation."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from uma.inference import UMAObservation, load_model, predict, proprioception_from_pose

from .backend import VDCoresActor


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
        "--uncached", action="store_true", help="also time the VM with context recomputed"
    )
    args = p.parse_args()
    if args.batch < 1 or args.repeats < 0:
        p.error("batch must be positive and repeats must be nonnegative")
    actor = load_model(args.checkpoint)
    obs, kwargs = inputs(args.sample, args.batch, args.language)
    if args.no_wrist:
        obs.wrist_rgb = None
    kwargs["seed"] = args.seed
    runners = [("upstream", actor), ("vdcores", VDCoresActor(actor))]
    if args.uncached:
        runners.append(("vdcores-recompute", VDCoresActor(actor, cache_context=False)))
    for name, runner in runners:
        samples = []
        for rep in range(args.repeats + 1):
            torch.cuda.synchronize()
            begin = perf_counter()
            out = predict(runner, obs, **kwargs)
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
            # Physical coordinates in metres. Remaining action channels are rotation-6D and gripper.
            torch.testing.assert_close(
                out["future_points"], reference["future_points"], atol=0.001, rtol=0
            )
            torch.testing.assert_close(
                out["actions"][..., :3], reference["actions"][..., :3], atol=0.001, rtol=0
            )
            torch.testing.assert_close(
                out["actions"][..., 3:], reference["actions"][..., 3:], atol=0.01, rtol=0
            )


if __name__ == "__main__":
    main()
