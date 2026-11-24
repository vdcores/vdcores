"""Separate solve execution, host submission and model-level reuse on the recorded input."""

import argparse
from functools import partial, wraps
from statistics import median
from time import perf_counter

import torch
from dae.row_tasks import RowProgram
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from uma.inference import build_inputs, load_model
from uma.policy.masked_policy import UMAContextEncoder

from .flow import lower_flow
from .verify import inputs


def record(fn):
    @wraps(fn)
    def append(self, *args, **kwargs):
        self.tasks.append(partial(fn, *args, **kwargs))

    return append


compiled_flex = torch.compile(flex_attention, dynamic=True)


def flex_mask(allowed):
    b, r, k = allowed.shape

    def mask(batch, head, row, key):
        return allowed[batch, row, key]

    return create_block_mask(mask, b, None, r, k, device=allowed.device)


class TorchTasks:
    """Same cached rows and loop operands using cuBLAS, FlexAttention and Inductor."""

    def __init__(self):
        self.tasks = []

    @record
    def linear(x, weight, bias, out, activation=None):
        if x.shape[0] == 1:
            torch.addmm(bias, x[0], weight.T, out=out[0])
        else:
            torch.baddbmm(bias, x, weight.T.expand(x.shape[0], -1, -1), out=out)
        if activation == "relu":
            out.relu_()
        elif activation == "gelu":
            torch.ops.aten.gelu.out(out, out=out)

    @record
    @torch.compile(dynamic=True)
    def norm(x, out, layer, mask, predicted, known):
        scale, shift = (
            torch.where(mask[..., None], p, k) for p, k in zip(predicted, known, strict=True)
        )
        out.copy_(layer(x) * (1 + scale) + shift)

    def combine(self, base, value, out, mask=None, selected=1.0, other=0.0, *, value_clip=None):
        if base is None:
            self.tasks.append(partial(out.copy_, value))
        elif isinstance(selected, torch.Tensor):
            self.tasks.append(partial(gated_residual, base, value, out, mask, selected, other))
        else:
            self.tasks.append(partial(masked_euler, base, value, out, mask, selected, value_clip))

    @record
    def attention(q, k, v, out, mask, scale=None, tf32=False):
        def heads(x):
            return x.unflatten(-1, (-1, 32)).transpose(1, 2)

        result = compiled_flex(heads(q), heads(k), heads(v), block_mask=mask, scale=scale)
        out.copy_(result.transpose(1, 2).flatten(2))


@torch.compile(dynamic=True)
def gated_residual(base, value, out, mask, selected, other):
    out.copy_(base + torch.where(mask[..., None], selected, other) * value)


@torch.compile(dynamic=True)
def masked_euler(base, value, out, mask, dt, value_clip):
    if value_clip is not None:
        value = value.clamp(*value_clip)
    out.copy_(torch.where(mask[..., None], base + dt * value, base))


def run_torch(tasks):
    for op in tasks:
        op()


def measure_preparation(inputs_flow, repetitions):
    lowering, assembly = [], []
    for rep in range(repetitions + 1):
        torch.cuda.synchronize()
        begin = perf_counter()
        outputs, tasks, prefix, steps = lower_flow(*inputs_flow)
        torch.cuda.synchronize()
        lowered = perf_counter()
        program = RowProgram(tasks, prefix, steps)
        torch.cuda.synchronize()
        built = perf_counter()
        if rep:
            lowering.append(1000 * (lowered - begin))
            assembly.append(1000 * (built - lowered))
        if rep < repetitions:
            del outputs, tasks, program
    print(
        f"preparation from encoded inputs: lower_flow {median(lowering):.2f} ms, "
        f"RowProgram {median(assembly):.2f} ms (synchronized wall medians)",
        flush=True,
    )
    return outputs, tasks, prefix, steps, program


def measure(label, run, restore, outputs, repetitions):
    device_ms, wall_ms = [], []
    for rep in range(repetitions + 1):
        restore()
        torch.cuda.synchronize()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin = perf_counter()
        start.record()
        run()
        end.record()
        end.synchronize()
        elapsed = 1000 * (perf_counter() - begin)
        if rep:
            device_ms.append(start.elapsed_time(end))
            wall_ms.append(elapsed)
    print(
        f"{label}: median stream {median(device_ms):.2f} ms, wall {median(wall_ms):.2f} ms",
        flush=True,
    )
    return {k: outputs[k]["token_data"].clone() for k in ("action", "flow")}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample")
    p.add_argument(
        "--count-launches", action="store_true", help="verify the DAE2 launch counts with CUPTI"
    )
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    actor = load_model()
    obs, kw = inputs(args.sample, 1, None)
    context, tokens = build_inputs(actor, obs, **kw)
    actor._sync_emanet()
    net = (actor.ema_nets if actor.ema_model is not None else actor.nets)["feature_extractor"]
    torch.manual_seed(0)
    actor.rng.manual_seed(0)
    converted, obs_tokens, _ = actor.convert_image_to_inputs(context, tokens)
    normalized = actor.generate_inference_action_noise(actor.normalize(obs_tokens), pred_t=0.001)
    encoded, (spec, valid) = net.context_encoder(
        converted, actor.feature_extractor.missing_gripper_embedding
    )
    encoded = UMAContextEncoder.stack_spec_tokens(spec[:, 0], valid[:, 0], encoded)
    inputs_flow = (net.decoder, encoded, normalized, 0.001, actor.timesteps_test)
    outputs, tasks, prefix, steps, full = measure_preparation(inputs_flow, args.repeats)

    def restore(target):
        for key in ("action", "flow"):
            target[key]["token_data"].copy_(normalized[key]["token_data"])

    upstream = dict(normalized)
    for key in ("action", "flow"):
        upstream[key] = dict(normalized[key], token_data=normalized[key]["token_data"].clone())

    def upstream_solve():
        clock = torch.full((obs.rgb.shape[0],), 0.001, device=obs.rgb.device)
        dt = 1.0 / actor.timesteps_test
        for _ in range(steps):
            velocity = net.decoder(encoded, upstream, clock)
            for key in ("action", "flow"):
                item = upstream[key]
                data = item["token_data"]
                item["token_data"] = torch.where(
                    item["pred_mask"][..., None], data + velocity[key]["token_data"] * dt, data
                )
            clock += dt

    raw = measure(
        "released decoder loop", upstream_solve, partial(restore, upstream), upstream, args.repeats
    )
    ref = measure(
        "one VDCores launch", full.launch, partial(restore, outputs), outputs, args.repeats
    )
    for key in ref:
        torch.testing.assert_close(raw[key], ref[key], atol=0.02, rtol=0.01)
    body = (len(tasks) - prefix) // steps
    pieces = [RowProgram(tasks[: prefix + body])]
    pieces.extend(RowProgram(tasks[i : i + body]) for i in range(prefix + body, len(tasks), body))

    def run_split():
        for part in pieces:
            part.launch()

    split = measure(
        f"{steps} VDCores launches",
        run_split,
        partial(restore, outputs),
        outputs,
        args.repeats,
    )
    for key in ref:
        torch.testing.assert_close(split[key], ref[key], atol=0, rtol=0)
    uncached, all_tasks, pre, count = lower_flow(*inputs_flow, cache_context=False)
    recompute = RowProgram(all_tasks, pre, count)
    uncached_result = measure(
        "VDCores recomputing context",
        recompute.launch,
        partial(restore, uncached),
        uncached,
        args.repeats,
    )
    for key in ref:
        torch.testing.assert_close(uncached_result[key], raw[key], atol=0.02, rtol=0.01)
    print(
        f"whole-loop schedule: {prefix} prefix tasks, {body} tasks/step, {steps} steps", flush=True
    )
    tout, ops, _, _ = lower_flow(*inputs_flow, task_factory=TorchTasks, mask_factory=flex_mask)
    solve = partial(run_torch, ops)
    result = measure("cached PyTorch", solve, partial(restore, tout), tout, args.repeats)
    graph = torch.cuda.CUDAGraph()
    restore(tout)
    with torch.cuda.graph(graph):
        solve()
    replay = measure(
        "cached PyTorch CUDA graph", graph.replay, partial(restore, tout), tout, args.repeats
    )
    for key in ref:
        torch.testing.assert_close(replay[key], result[key], atol=1e-5, rtol=1e-5)
        diff = (ref[key] - result[key]).abs()
        print(
            f"{key}: normalized VDCores vs cached PyTorch max {diff.max().item():.5f}, "
            f"mean {diff.mean().item():.5f}",
            flush=True,
        )
        torch.testing.assert_close(ref[key], result[key], atol=0.02, rtol=0.01)

    if args.count_launches:
        for label, run, expected in (("whole", full.launch, 1), ("split", run_split, steps)):
            restore(outputs)
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as trace:
                run()
                torch.cuda.synchronize()
            kernels = [
                e.name for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA
            ]
            count = sum("dae2(" in n for n in kernels)
            print(f"{label} solve: {count} DAE2 launches, {len(kernels)} total GPU activities")
            assert count == expected, kernels


if __name__ == "__main__":
    main()
