"""Measure lane issue-to-use intervals in a private graph capture."""

import copy
import statistics
from functools import partial

import torch
from inst_donors import lower, streams
from inst_length_tune import rewind


@torch.inference_mode()
def probe(session, program, index, steps, length, seed):
    body = session._bodies[index][1]
    target = [m for m in body.macros if m["kind"] == "fragment" and m["attrs"]["phase"] == 0]
    plan = copy.deepcopy(body.plan["fragment_layout"]["macros"][0])
    capacity, splits, _ = program.extent
    code = streams.scan(program, plan, capacity, splits, plan["execution"], profile=True)
    loaded = [dict(m, code=code, ports=[*m["ports"], ("timer", m["id"])]) for m in target]
    lib = lower.compile_many(loaded, body.plan["model"], 1, capacity)
    runner = copy.copy(body)
    runner.graph = None
    runner.calls = list(body.calls)
    buffers = dict(body.buffers)
    _, x, z, _ = program.geometry
    counters = torch.zeros((len(target), program.blocks, x * z // 8, 8), dtype=torch.long, device="cuda")
    for m, c in zip(loaded, counters, strict=True):
        buffers["timer", m["id"]] = c
        runner.calls[body.order.index(m["id"])] = partial(lib.run, m, buffers)
    ids = torch.randint(32, 10000, (length + 1,), generator=torch.Generator().manual_seed(seed))
    ids[0] = 128000
    session.reset(ids)
    token = ids[-1:].cuda()
    rewind(session, length, token)
    runner.capture(replay=False)
    samples = []
    for _ in range(steps):
        rewind(session, length, token)
        runner.graph.replay()
        data = counters.sum(dim=(0, 1, 2))
        samples.append((data[:4] / data[4:].clamp_min(1)).tolist())
    return {
        "samples": samples,
        "cycles": [statistics.median(col) for col in zip(*samples, strict=True)],
        "fields": ["ready_wait", "qk", "online", "pv"],
        "length": length,
    }
