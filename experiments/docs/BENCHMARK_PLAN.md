# Component-first benchmark plan

## Direction from Anant's discussion with Zhiyuan Guo

First map the components and their boundaries, then establish small realistic
baselines covering custom and traditional mechanisms. Once those baselines
exist, isolate handoff versus kernel launch, data movement/residency, and custom
versus CPU-issued copies. Zhiyuan is investigating realistic workloads and will
share conclusions; do not treat a camera demo as an agreed target application.

This is a measurement specification, **not an implemented benchmark matrix or
new results**. No hardware run is required to read/review it. Existing scripts
cover some composite cases; the missing microbenchmarks are explicitly pending.
Use the [system map](SYSTEM_MAP.md) to identify ownership and implementation.

## 1. Freeze a small task set and correctness rules

Proposed starting set, to review before hardware implementation:

| Task | Why include it | Correctness / scope |
| --- | --- | --- |
| One-word signal and tiny payload | Makes notification/submission costs visible | Sequence-tagged acknowledgement plus payload check; include a payload publication case, not only a counter change |
| Vector dot/reduction over several fixed sizes | Existing CPU/GPU arithmetic; varies useful work without changing the chain | Same inputs, dtype, output, and tolerance across compared paths; keep reduction order/tolerance explicit |
| Small existing GEMV or split-attention operation | Reuses actual VDCores code rather than a substitute Torch experiment | Select supported operators/build/resources first; compare against a conventional implementation with the same math and inputs |
| GPU -> CPU scalar control -> GPU successor | A small application-shaped dependency chain | CPU consumes producer output; verify successor uses the CPU result, not an unrelated dot product |

Start with one chain on an idle host. Keep seed, input data, task shape, arithmetic,
stream count, worker count, and output requirement fixed within each comparison.
Scaling, contention, and adaptive placement come after a valid baseline.

## 2. Isolate launch and handoff

| Case | Conventional path | Custom/comparison path | Exact endpoint and current gap |
| --- | --- | --- | --- |
| Host issue overhead | Submit a minimal kernel from the same C++/PyBind entry point | Submit an equivalent signal operation | CPU entry -> submission return; NOT device completion; dedicated matched harness pending |
| Observed launch-to-completion | Minimal kernel plus stream/event completion | Equivalent work plus counter completion | CPU start -> CPU observes completion, including launch and polling; dedicated matched harness pending |
| GPU -> CPU notification | Producer followed by CUDA event observation (blocking and query modes) | Same producer followed by coherent release/CPU acquire | Start after producer work using a valid protocol, or label launch-inclusive if start is on CPU; isolated no-relaunch measurement pending |
| CPU -> GPU continuation | CPU publishes result and launches a non-waiting consumer | Already-queued consumer waits for dependency then reads same result | CPU publication -> consumer completed; report waiting-consumer residency/resource cost; matched traditional consumer pending |
| Full small chain | Producer -> CPU result read/control -> later consumer launch | Same useful work with prequeued dependency release | End-to-end host-observed response; legacy fixed-chain evidence exists, output-dependent matched baseline still required |

Use the same language/binding layer for the primary component comparison.
Report a Python API comparison separately if useful; do not call a Python versus
C++ dispatch difference an atomic-mechanism improvement. Keep allocation and
setup outside steady-state timing and report startup separately.

The existing standalone counter script launches signal/wait kernels each
iteration. Its roughly 536/540 us historical result is launch-inclusive, not an
isolated atomic handoff. The existing GH200 chain's post-acknowledgement span
also includes consumer work and completion observation, not only notification.

## 3. Separate payload placement from notification

| Payload mode | What happens in each timed iteration | Required conventional comparator / caveat |
| --- | --- | --- |
| Notification-only, no payload transfer | Signal a dependency; no large output is needed by CPU | Event/stream notification for same producer; says nothing about bulk data access |
| Transfer to GPU | CPU updates a preallocated input; host issues asynchronous H2D copy, then computation | Same input update, bytes, allocation class, stream ordering, and completion endpoint; include required D2H result read consistently |
| Keep on GPU | Upload once and reuse for K iterations, without CPU changing that resident input | GPU-resident conventional path with same reuse; disclose upload and amortization by K; not equivalent if the other case needs new CPU input every iteration |
| Coherent shared input/output | CPU and GPU directly access supported shared allocation with release/acquire ownership | Explicit-copy path with identical producer/consumer semantics; no explicit copy does not mean zero interconnect/cache traffic |

GPU-resident output with no CPU read is a device-only lower bound if the target
application needs a CPU decision. Label it that way; it cannot be sold as an
end-to-end CPU-feedback replacement. One readback scalar is not the same as
copying the whole tensor. State exactly what crosses the boundary.

Sweep payload bytes independently from arithmetic work and dependency count.
Preallocate/reuse buffers equally; separate pageable and pinned memory cases.
First validate one producer/consumer ownership cycle and stale-frame rejection.

## 4. Define "custom copy" before comparing it

Two distinct transfers must not be mixed:

- **CPU host memory <-> GPU global memory:** conventional CPU-issued
  `cudaMemcpyAsync` (or an explicitly identified Torch wrapper) versus a future
  coherent/custom path moving or accessing the same bytes. The current shared
  counter is notification, not a bulk-copy implementation.
- **GPU global memory <-> GPU shared-memory tiles:** VDCores memory virtual
  cores/TMA versus a conventional GPU kernel with the same tile movement and
  computation. CPU-issued H2D copy is not an equivalent comparator here.

Confirm with Zhiyuan which boundary "custom versus traditional CPU-issued
copy" refers to. Until a custom bulk-data path is specified and implemented,
record that comparison as pending, not as already provided by the counter.

## 5. Measurement and result contract

- Record CPU issue time, host-observed completion, device service time, and
  whole-chain response as distinct quantities. Never subtract a CPU timestamp
  from a GPU timestamp without a validated common clock. CUDA events measure
  device-stream spans, not CPU work or CPU observation time.
- Record warmup, repeated trials, rotated/alternating method order, input hashes,
  exact source/binary revisions, hardware/coherence capabilities, Torch/CUDA
  versions, polling mode, and affinity/thread/stream settings. Save raw samples,
  p50/p95/p99/max, trial spread, and counts; do not infer reliable p99 from a tiny run.
- Check output/payload ownership and every sequence identity. Compare numerical
  results against an independent reference with declared tolerances. Keep costly
  reference validation out of timing or include it equally and disclose it.
- Do not infer component costs by subtracting medians of different runs. Measure
  the boundary directly; do not sum unrelated medians into a fictitious total.
- A polling waiter may use CPU time or GPU residency. Report that resource cost,
  timeouts, failures, and competing-load effects instead of latency alone.
- Mark unsupported hardware/cases as blocked. Offline plans and mocks produce
  no timing findings. No A100 number is a GH200 prediction or a VDCores VM gain.
- Keep raw historical measurements and their original source hashes unchanged.
  Put future component results in a new clearly labeled result directory.

## Execution order and acceptance gates

- [x] Document component boundaries and evidence scope.
- [x] Inventory existing scripts, with the gaps below.
- [ ] Review task set, exact endpoints, and copy boundary with Zhiyuan.
- [ ] Implement missing traditional minimal-kernel/event and non-waiting-consumer baselines.
- [ ] Implement isolated dependency-release and payload copy/residency cases.
- [ ] CPU-test argument validation, schemas, failure handling, and ownership contracts.
- [ ] Validate capabilities and correctness on authorized hardware, then collect paired trials.
- [ ] Validate the prepared actual-VDCores attention feedback loop separately.
- [ ] Select realistic workloads using Zhiyuan's conclusions; expand only after baseline evidence.

Existing entry points, all under `experiments/scripts/`:

- `cpu_gpu_handoff.py`: coherent notification/round trip; includes fresh launches.
- `check_attention_handoff.py`: actual attention + CPU dot + queued GPU dot;
  legacy blocking comparison, not an output-dependent CPU control application.
- `check_attention_placement.py`: middle-operation placement crossover;
  coherent hardware calibration still pending.
- `run_embedded_loop.py`, `run_camera_control.py`: reference workloads and
  transport/placement comparisons, not isolated original-VM microbenchmarks.
- `run_vdcores_feedback.py`: prepared output-dependent original-attention
  binding, stream/readback transport; real execution still pending.
