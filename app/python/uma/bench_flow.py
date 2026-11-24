"""Time repeated normalized solves submitted to an already running UMA owner."""

import argparse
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
    parser.add_argument("--count-launches", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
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
    executor = FlowExecutor()

    def run():
        return executor.run(*inputs_flow, True, None)

    run()
    times = []
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        begin = perf_counter()
        run()
        torch.cuda.synchronize()
        times.append(1000 * (perf_counter()-begin))
    print(f"Normalized resident solve including staging, restart and retrieval {median(times):.2f} ms")
    if args.count_launches:
        previous = executor.stats["epoch"]
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as trace:
            run()
            torch.cuda.synchronize()
        kernels = [e.name for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        assert not any("dae2" in name for name in kernels), kernels
        assert executor.stats["epoch"] == previous + 1
        print("CUPTI recorded zero DAE2 launches in the inference process. The owner advanced one epoch.")


if __name__ == "__main__":
    main()
