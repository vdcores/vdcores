"""Collect physical kernel costs from an instrumented copy of a decode graph."""

import tempfile
from collections import Counter
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

from .runtime import compile_graph, index_stage


def intervals(lines):
    """Compact a CUPTI trace to relative nanoseconds and logical issue order."""
    rows = []
    for line in lines:
        start, end, _, _, _, label, _ = line.split("\t")
        index, pc = label.split("/", 1)
        rows.append((int(index), pc, int(start), int(end)))
    first = min(row[2] for row in rows)
    return [(i, pc, a - first, b - first) for i, pc, a, b in rows]


def exposed(rows):
    """Attribute the kernel union to logical launches, giving prior launches first claim.

    Kernels with an earlier issue number need not start first on the GPU.
    Split at each endpoint so gaps and arbitrary nesting are handled exactly.
    """
    endpoints = []
    for j, (i, pc, start, end) in enumerate(rows):
        if end < start:
            raise ValueError("Negative kernel duration")
        if end > start:
            endpoints.extend(((start, 1, i, j, pc), (end, 0, i, j, pc)))
    active = set()
    retired = 0
    share = Counter()
    for t, add, i, j, pc in sorted(endpoints):
        if active:
            share[min(active)[2]] += t - retired
        if add:
            active.add((i, j, pc))
        else:
            active.remove((i, j, pc))
        retired = t
    return dict(share)


def observe(
    model, policy, points=(16, 1024), repeats=3, *, snapshots=None, dense=False, edges=False, trace=False
):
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
                if trace:
                    data = intervals((Path(tmp) / "trace").read_text().splitlines())
                    assert sum(exposed(data).values()) == round(meta["busy_us"] * 1000)
                    samples[-1]["intervals"] = data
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
