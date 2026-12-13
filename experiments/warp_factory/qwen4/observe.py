"""Collect physical kernel costs from an instrumented copy of a decode graph."""

import tempfile
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

from .runtime import compile_graph, index_stage


def observe(model, policy, points=(16, 1024), repeats=3, *, snapshots=None, dense=False, edges=False):
    from inst_bench import instrument, trace_summaries
    from profile_plan import build_tracer, check

    tracer = build_tracer()
    check(tracer, tracer.attach())
    stream = model.stream
    calls = compile_graph(model, policy)
    if dense:
        if max(points) + repeats > 2051:
            raise ValueError("Cannot omit live index selection")
        # Mirror Decoder.capture(_dense=True) in the instrumented graph.
        calls = [c for c in calls if not index_stage(c)]
    macros = []
    tiles = {}
    for i, c in enumerate(calls):
        incoming = [dict(source=i - 1, transport="pdl" if c.flags & 1 else "cuda")] if i else []
        role = "pv_dense" if c.name == "dense_values" else c.name
        if snapshots is not None:
            role = str(c.first)
        if role.startswith("mv"):
            m, k = model.buf[model.regions_by_pc[c.first].reads[0]].shape
            role += "/" + str(m)
            if k == 2048:
                tiles[f"{m}x{k}"] = dict(rows=m, label=role, **model.lib.resources[f"{c.name}/{c.threads}"])
        macros.append(dict(id=i, kind=role, incoming=incoming))
    model.capture(policy, _dense=dense)
    runner = SimpleNamespace(macros=macros, calls=[c.invoke for c in calls], graph=torch.cuda.CUDAGraph())
    instrument(runner, tracer)
    model.reset([42])
    with torch.cuda.graph(runner.graph, stream=stream):
        for c in runner.calls:
            c(stream.cuda_stream)
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        for point in sorted(set(points)):
            if snapshots is not None:
                snapshots[point].rewind(model)
            else:
                if point < model.pos:
                    model.reset([42])
                model.run(point - model.pos)
            samples = []
            for _ in range(min(repeats, model.capacity - point)):
                torch.cuda.synchronize()
                roles, meta = trace_summaries(runner, tracer, Path(tmp) / "trace")
                samples.append(
                    dict(
                        roles=roles,
                        span=meta["span_us"],
                        idle=meta["idle_us"],
                        overlap=meta["concurrent_kernel_us"],
                    )
                )
                if edges:
                    # Summed edge intersections are diagnostic, not latency saved.
                    samples[-1]["pdl_us"] = sum(e["overlap_us"] for e in meta["pdl_edges"])
                    samples[-1]["active_edges"] = sum(e["overlap_us"] > 0 for e in meta["pdl_edges"])
                model.pos += 1
            costs = {k: median(s["roles"][k] for s in samples) for k in roles}
            rows[point] = dict(cost=costs, samples=samples)
            print(
                point,
                {k: round(costs[k], 1) for k in sorted(costs, key=costs.get, reverse=True)[:12]},
                flush=True,
            )
    return dict(
        policy=policy,
        rows=rows,
        tiles=tiles,
        sms=torch.cuda.get_device_properties(0).multi_processor_count,
        resources=dict(model.lib.resources),
        calls=len(calls),
        pdl=sum(c.flags & 1 for c in calls),
    )
