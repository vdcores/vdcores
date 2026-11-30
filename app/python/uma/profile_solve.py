"""Attribute resident elapsed time and CUDA graph device activities on the same normalized solve."""

import argparse
import os
from collections import defaultdict
from unittest.mock import patch

import torch
from uma.inference import build_inputs, load_model, predict
from uma.policy.masked_policy import UMAContextEncoder

from .execution import FlowExecutor
from .verify import inputs


def show_resident(plan):
    clocks = plan.binding.timeline.cpu().numpy()
    groups = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    last = clocks[0, :, 0].min()
    for task, samples in zip(plan.tasks, clocks, strict=True):
        group = task.op.removeprefix("OP_")
        if task.op == "OP_TILED_LINEAR_TF32":
            group = "Scaled FP16 linear" if task.narrow_weight is not None else "TF32 linear"
            group += f" K{task.args[2]} N{task.args[3]}"
        elif task.op == "OP_MASKED_ATTENTION_D32_F32":
            group = (
                "Scaled FP16 attention"
                if task.tensors[0].dtype == torch.float16
                else "FP32/TF32 attention"
            )
            group += f" Q{task.args[1]} K{task.args[13]}"
        finish = max(last, samples[:, 2].max())
        values = groups[group]
        values[0] += 1
        values[1] += (finish - last) / 1e6
        values[2] += (samples[:, 2] - samples[:, 1]).mean() / 1e6
        values[3] += (samples[:, 1] - samples[:, 0]).mean() / 1e6
        last = finish
    print("tasks  critical_ms  mean_work_ms  mean_wait_ms  operator")
    for name, (count, critical, work, wait) in sorted(groups.items(), key=lambda pair: -pair[1][1]):
        print(f"{count:5} {critical:12.3f} {work:13.3f} {wait:13.3f}  {name}")


def show_activities(trace):
    groups = defaultdict(lambda: [0, 0.0])
    for event in trace.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            groups[event.name][0] += 1
            groups[event.name][1] += event.device_time_total / 1000
    print("calls  device_ms  kernel")
    for name, (count, ms) in sorted(groups.items(), key=lambda pair: -pair[1][1]):
        print(f"{count:5} {ms:10.3f}  {name[:220]}")

    print(
        f"Total device activities {sum(n for n, _ in groups.values())}, accumulated device time {sum(ms for _, ms in groups.values()):.3f} ms"
    )


def profile_upstream(actor, obs, prompts, decoder, seed):
    predict(actor, obs, seed=seed, **prompts)
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    trace = torch.profiler.profile(activities=activities)
    started = False
    forward, unnormalize = decoder.forward, actor.unnormalize

    def enter(*args, **kwargs):
        nonlocal started
        if not started:
            torch.cuda.synchronize()
            trace.start()
            started = True
        return forward(*args, **kwargs)

    def leave(*args, **kwargs):
        torch.cuda.synchronize()
        trace.stop()
        return unnormalize(*args, **kwargs)

    with patch.object(decoder, "forward", enter), patch.object(actor, "unnormalize", leave):
        predict(actor, obs, seed=seed, **prompts)
    show_activities(trace)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample")
    parser.add_argument("backend", choices=("upstream", "cudagraph", "vdcores"))
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--language")
    parser.add_argument("--no-wrist", action="store_true")
    parser.add_argument("--precision", choices=("tf32", "scaled_fp16"), default="scaled_fp16")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("batch must be positive")
    graph = args.backend == "cudagraph"
    if args.backend == "vdcores":
        os.environ["VDCORES_PROFILE_ROWS"] = "1"
    actor = load_model()
    obs, prompts = inputs(args.sample, args.batch, args.language)
    if args.no_wrist:
        obs.wrist_rgb = None
    actor._sync_emanet()
    net = (actor.ema_nets if actor.ema_model is not None else actor.nets)["feature_extractor"]
    if args.backend == "upstream":
        profile_upstream(actor, obs, prompts, net.decoder, args.seed)
        return
    ctx, tokens = build_inputs(actor, obs, **prompts)
    torch.manual_seed(args.seed)
    actor.rng.manual_seed(args.seed)
    converted, tokens, _ = actor.convert_image_to_inputs(ctx, tokens)
    norm = actor.generate_inference_action_noise(actor.normalize(tokens), pred_t=0.001)
    hidden, (spec, valid) = net.context_encoder(
        converted, actor.feature_extractor.missing_gripper_embedding
    )
    hidden = UMAContextEncoder.stack_spec_tokens(spec[:, 0], valid[:, 0], hidden)
    executor = FlowExecutor(cuda_graph=graph, precision=args.precision)
    for _ in range(4):
        executor.run(net.decoder, hidden, norm, 0.001, actor.timesteps_test, True, None)
    plan = executor.plan
    if not graph:
        show_resident(plan)
        print(executor.stats)
        return
    plan.prepare.replay()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        plan.graph.replay()
        torch.cuda.synchronize()
    show_activities(trace)


if __name__ == "__main__":
    main()
