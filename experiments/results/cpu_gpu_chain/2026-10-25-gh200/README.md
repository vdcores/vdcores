# First matched CPU/GPU chain

Run: 2026-10-25T235335Z (UTC).

This measures the standalone shared-counter bridge on GH200. The VDCores GPU VM does not run.

GPU computes `a=sum(x*x)` over 1,024 values; CPU computes `b=2a+1`; GPU computes `c=3b`.

Traditional uses CUDA-event polling and then launches a plain consumer. Custom uses counter notification and a prequeued waiting consumer. Both use identical coherent scalar buffers and arithmetic.

| Trial | Traditional median / p95 (us) | Custom median / p95 (us) | Latency reduction |
| --- | ---: | ---: | ---: |
| 1 | 16.352 / 17.376 | 12.352 / 13.216 | 24.46% |
| 2 | 16.480 / 17.568 | 12.448 / 13.056 | 24.47% |
| 3 | 16.737 / 17.793 | 12.320 / 13.024 | 26.39% |

Custom median latency was lower across these trials. Negative reduction means a regression.

| Trial | Traditional host-thread CPU median (us) | Custom host-thread CPU median (us) |
| --- | ---: | ---: |
| 1 | 16.672 | 12.640 |
| 2 | 16.768 | 12.768 |
| 3 | 17.056 | 12.640 |

CPU time covers host submission, polling, arithmetic, and completion observation.
Its clock brackets the wall-clock reads too, so the CPU interval includes a
little extra timer overhead and can be slightly larger than the reported latency.

Correctness: 6,608 chains checked, including warmup and two distinct validation fixtures. Every producer, CPU result, and final GPU result matched the exact CPU oracle.

Each trial has 100 warmup pairs and 1000 measured pairs. Allocation, input upload, stream/event creation, reference checks, Python dispatch, and result storage are outside latency timing. Native host submission, polling, CPU arithmetic, both GPU operations, and final stream completion are inside.

The input is resident on the GPU. The payload scalars live in coherent host memory in both methods. No explicit bulk copy is benchmarked; coherent accesses still generate memory/interconnect traffic.

Limits: one tiny fixed chain on one idle GH200; synthetic CPU arithmetic; no contention study. The custom producer publishes a system-scope atomic and its consumer waits on the CPU. These costs are included, not isolated. This does not establish a VDCores runtime speedup or performance on other workloads.

The comparison changes both notification (CUDA event versus shared counter)
and when the consumer is launched. It establishes the net difference between
these complete paths, not which individual mechanism accounts for the saving.

Reproduce from the matching source snapshot:

```bash
TORCH_CUDA_ARCH_LIST=9.0 python3 setup_handoff.py build_ext --inplace --build-temp build/handoff
python3 experiments/scripts/benchmark_cpu_gpu_chain.py --iterations 1000 --warmup 100 --trials 3 --output-dir /tmp/cpu-gpu-chain-new
```

If distro Torch lacks PyBind headers, add the installed `pybind11.get_include()` directory to `CPATH` for the build.

[Raw samples, environment, and source hashes](results.json).
