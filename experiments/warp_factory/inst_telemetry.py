"""Sample real CUDA graph launches and calibrate the anonymous resource scheduler."""

import ctypes as C
import hashlib
import os
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median

import torch
from inst_resources import Device
from inst_schedule import Machine

HERE = Path(__file__).resolve().parent


def check(t, rc):
    if rc:
        raise RuntimeError(f"CUPTI status {rc} {t.reason(rc)!r}")


@lru_cache(None)
def tracer():
    source = HERE / "inst_telemetry.cu"
    nvcc = Path(shutil.which("nvcc")).resolve()
    cuda = nvcc.parent.parent
    key = hashlib.sha256(
        source.read_bytes()
        + (HERE / "llama/profile_activity.cu").read_bytes()
        + subprocess.check_output([nvcc, "--version"])
    ).hexdigest()
    lib = HERE.parents[1] / "build/warp_factory" / f"telemetry-{key}.so"
    lib.parent.mkdir(parents=True, exist_ok=True)
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=lib.parent) as root:
            path = Path(root) / lib.name
            subprocess.run(
                [
                    nvcc,
                    "-O3",
                    "-std=c++17",
                    "-arch=sm_90a",
                    "-shared",
                    "-Xcompiler=-fPIC",
                    source,
                    "-I" + str(cuda / "targets/x86_64-linux/include"),
                    "-L" + str(cuda / "lib"),
                    "-lcupti",
                    "-o",
                    path,
                ],
                check=True,
            )
            os.replace(path, lib)
    t = C.CDLL(str(lib))
    p = C.c_void_p
    t.snapshot.argtypes = [p, C.c_char_p, C.c_bool]
    t.begin_trace.argtypes = [C.c_char_p]
    t.reason.restype = C.c_char_p
    t.reference_read.argtypes = [p, p, C.c_size_t, C.c_int, p]
    t.measure.argtypes = [p, p, C.c_int, C.c_int, p]
    check(t, t.attach())
    return t


def calibrate():
    """Cold streaming bandwidth, warmed working set and dependent load latencies.

    Return the samples too. These are effective device rates and include
    contention during this run. They are not architectural peak rates.
    """
    t = tracer()
    device = torch.cuda.get_device_properties(0)
    sm = device.multi_processor_count
    stream = torch.cuda.current_stream().cuda_stream
    result = dict(uuid=str(device.uuid), sms=sm)
    dest = torch.empty(sm * 16 * 256, dtype=torch.int32, device="cuda")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for key, n in (("dram", 2**27), ("hit", 2**22)):
        data = torch.randint(0, 2**31 - 1, (n,), dtype=torch.int, device="cuda")
        rates = {}
        for blocks in (sm * 4, sm * 8, sm * 16):
            samples = []
            for _ in range(9):
                start.record()
                for _ in range(8):
                    if t.reference_read(
                        data.data_ptr(), dest.data_ptr(), data.nbytes, blocks, stream
                    ):
                        raise RuntimeError("Bandwidth measurement failed")
                end.record()
                end.synchronize()
                samples.append(data.nbytes * 8 / start.elapsed_time(end) / 1e9)
            rates[str(blocks)] = samples[2:]
        indices = torch.randperm(n // 2, dtype=torch.int, device="cuda")
        samples = []
        for _ in range(6):
            # Repeatedly chasing the same addresses keeps a 512-load
            # chain hot even when the entire array exceeds cache.
            if key == "dram" and t.reference_read(
                data.data_ptr(), dest.data_ptr(), data.nbytes, sm * 8, stream
            ):
                raise RuntimeError("Cache displacement failed")
            if t.measure(
                indices.data_ptr(), dest.data_ptr(), sm, len(indices) // sm, stream
            ):
                raise RuntimeError("Chase failed")
            rows = dest[: sm * 4].view(sm, 4).cpu().tolist()
            samples.append(
                [
                    median(r[0] / 512 for r in rows),
                    median(r[0] * 1000 / r[1] for r in rows),
                    len({r[2] for r in rows}),
                ]
            )
        result[key] = dict(tb_s=rates, cycles_mhz_sms=samples[1:])
        del indices, data
    exchanges = []
    for _ in range(6):
        if t.measure(None, dest.data_ptr(), sm, 0, stream):
            raise RuntimeError("Barrier measurement failed")
        exchanges.append(median(dest[:sm].cpu().tolist()) / 512)
    result["exchange"] = exchanges[1:]
    return result


def machine(stats):
    sm = stats["sms"]

    def samples(key):
        return stats[key]["cycles_mhz_sms"]

    def rate(key):
        return max(map(median, stats[key]["tb_s"].values())) * 1e6 / mhz / sm

    mhz = round(median(x[1] for k in ("dram", "hit") for x in samples(k)))
    return Machine(
        device=Device(sms=sm, bandwidth=rate("dram")),
        l2=rate("hit"),
        mhz=mhz,
        dram=round(median(x[0] for x in samples("dram"))),
        hit=round(median(x[0] for x in samples("hit"))),
        local=round(median(stats["exchange"])),
    )


def intervals(lines, count):
    """Split the interval union exactly once, by the earliest active issue."""
    events = []
    attributes = defaultdict(list)
    total = Counter()
    names = ("blocks", "threads", "registers", "shared", "local", "cluster")
    for j, line in enumerate(lines):
        begin, end, label, *fields, _ = line.split("\t")
        start, stop, i = int(begin), int(end), int(label)
        if not 0 <= i < count or stop <= start:
            raise ValueError("Unexpected graph activity")
        attributes[i].append(dict(zip(names, map(int, fields), strict=True)))
        total[i] += stop - start
        events.extend(((start, 1, i, j), (stop, 0, i, j)))
    if len(attributes) != count:
        raise ValueError("Missing CUDA graph activities")
    events.sort()
    active = set()
    share = Counter()
    prev = events[0][0]
    for now, add, i, j in events:
        if active:
            share[min(active)[0]] += now - prev
        (active.add if add else active.remove)((i, j))
        prev = now
    elapsed = prev - events[0][0]
    return dict(
        duration_ns=elapsed,
        gap_ns=elapsed - sum(share.values()),
        kernels=[
            dict(ns=total[i], exposed=share[i], launches=attributes[i])
            for i in range(count)
        ],
    )


def profile(model, calls, snapshot, repeats=3):
    """Capture the real launch sequence. Restore the same prefix before every trace."""
    t = tracer()
    t.reset_labels()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=model.stream):
        stream = model.stream.cuda_stream
        for i, call in enumerate(calls):
            name = str(i).encode()
            check(t, t.snapshot(stream, name, True))
            call.invoke(stream)
            check(t, t.snapshot(stream, name, False))
    rows = []
    try:
        snapshot.rewind(model)
        g.replay()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "trace"
            for _ in range(repeats):
                snapshot.rewind(model)
                torch.cuda.synchronize()
                check(t, t.begin_trace(os.fsencode(path)))
                try:
                    g.replay()
                    torch.cuda.synchronize()
                finally:
                    check(t, t.end_trace())
                rows.append(intervals(path.read_text().splitlines(), len(calls)))
    finally:
        snapshot.rewind(model)
    kernels = []
    for i, c in enumerate(calls):
        samples = [r["kernels"][i] for r in rows]
        kernels.append(
            dict(
                pc=c.first,
                pcs=list(c.instructions()),
                flags=c.flags,
                ns=median(v["ns"] for v in samples),
                exposed=median(v["exposed"] for v in samples),
                launches=samples[0]["launches"],
            )
        )
    return dict(
        length=snapshot.pos,
        durations=[r["duration_ns"] for r in rows],
        gaps=[r["gap_ns"] for r in rows],
        kernels=kernels,
    )
