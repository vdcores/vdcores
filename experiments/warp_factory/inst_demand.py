"""Estimate resource pressure for a set of warp instructions on a calibrated GPU."""

from collections import Counter
from math import ceil

from inst_mapping import compile_mapping
from inst_schedule import estimate


def demand(costs, access, hw, ns):
    """Lower bounds for throughput. The inputs are issued work, never operation names."""
    requests = Counter()
    hide = 0
    for c, a in zip(costs, access, strict=True):
        v = c.value
        units = dict(v.service)
        issued = units.get("issue", max(units.values(), default=1))
        requests["dispatch"] += issued * a.rows * v.width / hw.device.issue
        for unit, t in units.items():
            if unit != "issue":
                requests[unit] += t * a.rows
        requests["hbm"] += a.rows * v.traffic / hw.device.bandwidth
        requests["l2"] += a.rows * (v.traffic + c.l2) / hw.l2
        requests["sectors"] += a.rows * c.transactions / 4
        hide += a.rows * max(0, v.latency - issued)
    scale = 1000 / (hw.mhz * hw.device.sms)
    bounds = {k: round(n * scale, 3) for k, n in requests.items() if n}
    unit = max(bounds, key=bounds.get)
    return {
        "bounds_ns": bounds,
        "dominant": unit,
        "ratio": bounds[unit] / max(1, ns),
        "pending": round(hide * scale / max(1, ns), 3),
    }


def assess(tile, plan, hw, actual=()):
    """Charge async sector transfers to LSU and shared memory. Keep TMA distinct.

    In addition to tile execution, bound time by the busiest dispatch
    partition and the live data handed off by the physical mapping.
    """
    m = compile_mapping(tile.graph, plan)
    copies = plan.get("copies", 1)
    stages = plan.get("stages", 0)
    stats = estimate(tile.graph, tile.costs, plan, hw, tile.tiles, copies, actual)
    spill = m["stride"] * tile.tiles
    if spill > 80 * 1024**2:
        raise ValueError("Global scratch overflow")
    transfers = Counter()
    for e in m["edges"]:
        transfers[e["transport"]] += 1
    total = 0
    for macro, s in zip(m["macros"], stats, strict=True):
        ports = set()
        dispatch = Counter()
        count = 0
        rows = 0
        op_ids = {i for i, _ in macro["ops"]}
        for i, w in macro["ops"]:
            e = tile.expressions[i]
            rows = max(rows, e.extent)
            c = tile.costs[i]
            units = dict(c.value.service)
            issue = units.get("issue", max(units.values(), default=1))
            for k in range(w, w + c.value.width):
                for r in range(copies):
                    begin = 32 * k + r * macro["threads"]
                    dispatch[(begin // 32) % hw.device.issue] += issue * max(
                        0, (e.extent + copies - 1 - r) // copies
                    )
            if stages and e.address:
                ports.add(w)
                count += 512 * e.extent
        local = remote = 0
        for e in m["edges"]:
            if e["data"] and e["dst"] in op_ids:
                i = e["src"]
                size = (
                    tile.graph[i].size
                    * tile.graph[i].width
                    * 32
                    * tile.expressions[i].extent
                )
                if e["transport"] == "shared":
                    local += size
                if e["transport"] == "dsm":
                    remote += size
        barriers = len(macro["sync"]) + len(macro.get("remote_sync", ()))
        stage_bytes = len(ports) * copies * stages * 512
        old_waves = ceil(s["blocks"] / (s["resident"] * hw.device.sms))
        if not actual:
            s["shared"] += stage_bytes
            if s["shared"] > 48 * 1024:
                raise ValueError("Shared scratch overflow")
            if plan.get("mode") == "resident":
                s["shared"] += 120 * 1024
            s["resident"] = hw.device.resident(s["warps"], s["registers"], s["shared"])
        if not s["resident"]:
            raise ValueError("No resident CTA")
        blocks = ceil(rows / copies) * macro.get("ranks", 1)
        wave = min(blocks, hw.device.sms * s["resident"], plan.get("workers", blocks))
        if not wave:
            raise ValueError("Empty wave")
        used_sms = min(wave, hw.device.sms)
        smem = 2 * (local + count) / 128 + remote / 32
        dispatch_limit = max(dispatch.values(), default=0)
        service = max(smem, dispatch_limit) / used_sms
        projected = s["cycles"] * ceil(blocks / wave) / old_waves
        cycles = ceil(max(service, projected))
        s.update(
            rows=rows,
            workers=wave,
            blocks=blocks,
            cycles=cycles,
            ns=ceil(cycles * 1000 / hw.mhz) + hw.global_ns,
            tail=((blocks - 1) % wave + 1) / wave,
            occupancy=s["resident"] * s["warps"] / hw.device.warps,
            handoffs=barriers,
            stage_bytes=stage_bytes,
            async_bytes=count,
            local_exchange=local,
            dsm_exchange=remote,
            issue_partitions=[dispatch[i] for i in range(hw.device.issue)],
        )
        total += s["ns"]
    return {
        "ns": round(
            total + 2 * spill * 1000 / (hw.mhz * hw.device.sms * hw.device.bandwidth)
        ),
        "spill": spill,
        "grids": stats,
        "edges": dict(transfers),
    }
