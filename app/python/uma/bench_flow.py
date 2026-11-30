"""Compare steady-state normalized solves on identical encoded observations."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch
from uma.inference import build_inputs, load_model
from uma.policy.masked_policy import UMAContextEncoder

from .execution import FlowExecutor
from .verify import inputs


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--backend", choices=("vdcores", "cudagraph"), default="vdcores")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--language")
    parser.add_argument("--no-wrist", action="store_true")
    parser.add_argument("--group-graph-rows", action=argparse.BooleanOptionalAction)
    parser.add_argument("--graph-block-size", type=int, choices=(64, 128))
    parser.add_argument("--count-launches", action="store_true")
    parser.add_argument("--precision", choices=("tf32", "scaled_fp16"), default="scaled_fp16")
    args = parser.parse_args()
    if args.repeats < 1 or args.batch < 1:
        parser.error("repeats and batch must be positive")
    if args.count_launches and args.backend != "vdcores":
        parser.error("--count-launches requires a resident owner")
    if args.backend == "cudagraph":
        from .torch_tasks import TorchTasks

        if args.group_graph_rows is not None:
            TorchTasks.sort_rows = args.group_graph_rows
        if args.graph_block_size is not None:
            TorchTasks.block_size = args.graph_block_size
    elif args.group_graph_rows is not None or args.graph_block_size is not None:
        parser.error("graph mask options require --backend cudagraph")
    actor = load_model()
    obs, kw = inputs(args.sample, args.batch, args.language)
    if args.no_wrist:
        obs.wrist_rgb = None
    context, tokens = build_inputs(actor, obs, **kw)
    actor._sync_emanet()
    net = (actor.ema_nets if actor.ema_model is not None else actor.nets)["feature_extractor"]
    torch.manual_seed(args.seed)
    actor.rng.manual_seed(args.seed)
    converted, obs_tokens, _ = actor.convert_image_to_inputs(context, tokens)
    normalized = actor.generate_inference_action_noise(actor.normalize(obs_tokens), pred_t=0.001)
    encoded, (spec, valid) = net.context_encoder(
        converted, actor.feature_extractor.missing_gripper_embedding
    )
    encoded = UMAContextEncoder.stack_spec_tokens(spec[:, 0], valid[:, 0], encoded)
    inputs_flow = (net.decoder, encoded, normalized, 0.001, actor.timesteps_test)
    executor = FlowExecutor(cuda_graph=args.backend == "cudagraph", precision=args.precision)

    def run():
        return executor.run(*inputs_flow, True, None)

    for _ in range(4):
        run()
    times = []
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        begin = perf_counter()
        run()
        torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - begin))
    executor.profile = True
    device = []
    clock = "gpu_ms" if args.backend == "vdcores" else "graph_solve_ms"
    for _ in range(args.repeats):
        run()
        device.append(executor.stats[clock])
    print(
        json.dumps(
            {
                "backend": args.backend,
                "repeats": args.repeats,
                "precision": executor.plan.precision,
                "batch": args.batch,
                "seed": args.seed,
                "grouped": TorchTasks.sort_rows if args.backend == "cudagraph" else None,
                "graph_block_size": TorchTasks.block_size if args.backend == "cudagraph" else None,
                "device_ms": median(device),
                "host_ms": median(times),
                "device_samples_ms": device,
            }
        ),
        flush=True,
    )
    if args.count_launches:
        previous = executor.stats["epoch"]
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
        assert not any("dae2" in name for name in kernels), kernels
        assert executor.stats["epoch"] == previous + 1
        print(
            "CUPTI recorded zero DAE2 launches in the inference process. The owner advanced one epoch."
        )


if __name__ == "__main__":
    main()
