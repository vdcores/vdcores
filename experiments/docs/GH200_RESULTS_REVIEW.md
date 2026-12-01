# GH200 results review — November 1, 2026

The prepared experiments now have hardware evidence. The full scalar chain
reproduced its earlier advantage, both component experiments passed, and the
actual VDCores attention feedback loop produced a numerically checked conventional
baseline. The custom bridge is not yet integrated into that attention baseline.

Implementation and hardware execution were delegated to a GPT-6.1 Sol agent as
requested. The parent agent independently inspected the execution paths, updated
runner, raw samples and source archives before writing this review and the slides.

## What ran

One NVIDIA GH200 480GB host, driver 580.105.08, CUDA 12.8, PyTorch 2.7.0, ARM64
Linux. Recorded GPU utilization was 0% before each experiment; that is an idle
snapshot, not a continuous contention trace. The installed toolkit was retained.

The bridge build needed missing PyBind headers. The full runtime additionally
needed CUTLASS headers. Version 3.9.2 lacked `tensor_reduce.hpp`; its failed build
log was preserved. Pinned v4.0.0 (`b995f933179c22d3fe0d871c3a53d11e4681950f`)
built successfully. The selected compute operators were split attention, split
post-reduction and termination. No new VM operator was implemented for these tests.

## Bridge results

Each experiment used three trials, each with 100 warmup pairs and 1,000 measured
pairs, alternating method order. Two exact integer-valued fixtures were checked
before the trials. All timed and warmup operations were checked after timing.

| Experiment | Trial | Traditional median / p95 (µs) | Custom median / p95 (µs) | Median reduction |
| --- | ---: | ---: | ---: | ---: |
| Full chain | 1 | 16.416 / 17.471 | 12.096 / 13.088 | 26.32% |
| Full chain | 2 | 16.096 / 17.280 | 11.968 / 12.736 | 25.65% |
| Full chain | 3 | 16.448 / 17.440 | 11.936 / 12.800 | 27.43% |
| Notification | 1 | 8.544 / 9.344 | 7.616 / 8.384 | 10.86% |
| Notification | 2 | 8.576 / 9.311 | 7.680 / 8.287 | 10.45% |
| Notification | 3 | 8.672 / 9.408 | 7.744 / 8.384 | 10.70% |
| Continuation | 1 | 7.488 / 8.064 | 2.880 / 3.200 | 61.54% |
| Continuation | 2 | 7.520 / 8.192 | 3.040 / 3.584 | 59.57% |
| Continuation | 3 | 7.456 / 8.096 | 3.040 / 3.104 | 59.23% |

There were 6,608 successful exact checks in each experiment, or 19,824 total.
This includes validation and warmup; the measured sample count is 6,000 per
experiment, not 6,608.

The full chain runs GPU `a=sum(x*x)` over 1,024 values, CPU `b=2a+1`, and GPU
`c=3b`. Its timer includes both kernel submissions, coordination, arithmetic and
final stream completion. The new 25.65–27.43% reduction is consistent in direction
with October's 24.46–26.39% reduction; this is replication on a new host, not a
claim that intervening code edits improved performance.

Notification measures submission through CPU reading the GPU result, with the
final stream drain outside timing. It includes launch and computation. Counter
publication can precede kernel exit; CUDA-event observation waits for preceding
stream work to finish. These numbers are not isolated atomic-operation latency.

Continuation measures CPU publication through stream completion. Its custom
consumer is confirmed running before timing. Prelaunch and readiness polling
are excluded, so the roughly 60% reduction is not a total-cost claim. The full
chain includes preparing the waiting consumer. Waiting consumes GPU resources.

The smaller notification saving and larger continuation saving are consistent
with prelaunching being useful when the next operation is known in advance.
This is an interpretation, not a measured additive breakdown: component medians
must not be added or subtracted to assign exact portions of the chain speedup.

Host-thread CPU time was also lower within the recorded intervals. It includes
wall-clock timer-read overhead. No energy, whole-process CPU utilization, or
contention claim follows, and the continuation CPU interval excludes preparation.

## Actual attention feedback baseline

This runs actual VDCores split attention with one request, 32 query heads,
8 KV heads, head dimension 128, 32,768 KV positions, two splits and 16 scheduled
runtime blocks. Each block requests 206,848 bytes (202 KiB) of shared memory.
K/V remain on the GPU. Each iteration uploads an 8 KiB BF16 query and reads back
16 KiB of float32 output, computes an RMS-based synthetic control value, and
uses that value to change the next query in place.

| Trial | Median (ms) | p95 (ms) | Final normalized mean error |
| --- | ---: | ---: | ---: |
| 1 | 2.88318 | 3.015268 | 0.00206327 |
| 2 | 2.88243 | 3.012613 | 0.00206327 |
| 3 | 2.88317 | 3.014980 | 0.00206327 |

Each trial used 10 warmup and 100 measured iterations from the same initial
query and control state. Three changing-query prechecks produced reference errors
0.00200238, 0.00195938 and 0.00196148. The existing 0.05 threshold was unchanged.
Thus all six recorded reference comparisons passed, at about 0.20% normalized
mean error. The 300 measured and 30 warmup frames were checked for finite output;
full numerical references were checked on the three precheck frames and the
last frame of each trial, not on every timed iteration.

Timing includes query preparation/copy, output clearing, Launcher instruction
setup and launch, attention, output conversion/readback, CPU control and Python.
It is not isolated attention-kernel time, and there is no custom attention
comparator yet. This is a validated baseline for later integration.

## Review and reproducibility

- Recomputed every bridge trial's median and nearest-rank p95 from raw arrays,
  verified 1,000 positive samples per method/trial, and checked operation counts.
- Recomputed attention medians/p95 from 100 raw frames per trial, verified warmup
  exclusion, finite control/RMS values and all six reported reference errors.
- Verified every recorded source hash against its archived bytes: 5 bridge-chain
  files, 6 component files and 104 attention/runtime files (overlap is intentional).
  External CUTLASS is identified by pinned revision and build instructions.
- Inspected the native publish/acquire protocol, plain traditional consumer,
  waiting-consumer readiness, exception cleanup, and timing boundaries. Inspected
  the attention runner's provenance, trial reset, error recording and checks.
- Retained CPU feedback tests pass locally and on the host (3 tests). These test
  data flow/reference rejection; the hardware run supplies the GPU evidence.
- No blocking review finding remains within this scope. Remaining limitations
  are experimental scope, not evidence of a general application speedup.

Evidence and exact commands:

- [Full chain](../results/cpu_gpu_chain/2026-11-01T204345Z-gh200/README.md)
- [Notification and continuation](../results/bridge_components/2026-11-01T204515Z-gh200/README.md)
- [Actual attention feedback](../results/vdcores_feedback/2026-11-01T205000Z-gh200/README.md)

Each result directory contains `results.json`, `measured-source.tar.gz`, hashes,
build logs and reproduction commands (in the README or linked `REPRODUCE.md`).
The bridge log records a successful incremental build check; the wrapper
overwrote the initial verbose build log. Historical September/October results were not
modified. Current working source can evolve; use the archived version to reproduce
these exact measurements. The new attention runner supports three trials and
file-hash provenance without requiring a remote Git checkout, and records
validation errors instead of discarding them.

## Next decision

Use the measured bridge result to motivate, not assume, an application benefit.
Next compare a few payload/residency cases and define the proposed transfer path;
then build a matched custom attention feedback path. Choose a realistic workload
with Zhiyuan and test contention before considering a scheduler or placement policy.
