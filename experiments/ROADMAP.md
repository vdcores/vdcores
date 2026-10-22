# VDCores-Embedded research roadmap

This section tracks the experimental work on the `anant/cpu-gpu-handoff` branch as of October 21, 2026. The goal is to extend VDCores from GPU-only virtual cores into a dependency-driven CPU–GPU runtime: work becomes eligible when its inputs are ready, and CPU/GPU-capable operations can be placed late using measured cost and current resource availability. Experiment runners, isolated prototypes, result data, tests, and research notes live in this directory; shared schedulers and the original runtime remain in their existing locations.

Checklist convention: checked items are complete within the scope stated. Unchecked items still need work. Coherent-attention experiments specifically require compatible GH200 hardware; the separate CUDA-event loop has now been tested on A100.

## Immediate priority: components and matched baselines

Follow the [component map](docs/SYSTEM_MAP.md) and
[benchmark plan](docs/BENCHMARK_PLAN.md), based on Anant's discussion with
Zhiyuan Guo. Establish small, matched traditional baselines before expanding
placement, GPU sharing, or application features. Realistic workload selection
remains open pending Zhiyuan's conclusions.

## Prepared actual-Launcher feedback path, hardware validation pending

- [x] Bind CPU query preparation -> existing VDCores split attention -> CPU
  control consuming attention output -> next-query feedback.
- [x] Preserve existing tensor addresses/shapes, own CPU readback copies, and
  drain on failure. Do not replace attention with a Torch GPU fallback.
- [x] Prepare matched blocking and asynchronous stream-completion trials,
  separate attention-reference validation, readiness checks, and failure records.
- [x] Add CPU fake-Launcher tests and an explicit opt-in real-VM test. Current
  local focused suite: 101 passed, 10 skipped before the organization checks.
- [ ] Execute and validate repeated launches on compatible Hopper hardware.
- [ ] Record paired hardware timings; no speedup is established for this path.
- [ ] Integrate the coherent-counter transport into this new feedback graph.

This is stream completion plus CPU readback, not the earlier coherent counter.
Start with `python experiments/scripts/run_vdcores_feedback.py --plan-only`.
The [implementation plan](docs/workflows/vdcores-feedback-preparation.md)
describes its scope. Hardware-free source preparation was committed at
`343af59`; hardware behavior remains unvalidated.

## Completed

- [x] Build a coherent CPU/GPU counter backed by a CPU-resident PyTorch tensor.
- [x] Use `std::atomic_ref` on the CPU and system-scope CUDA atomics on the GPU through a PyBind bridge.
- [x] Validate CPU-to-GPU, GPU-to-CPU, and round-trip signaling on GH200 hardware.
- [x] Integrate the signal into a real VDCores chain: split-attention completion → CPU dot product → CPU acknowledgement → GPU dot product → final completion.
- [x] Compare the integrated chain with a host-blocking baseline and save reproducible [results](results/cpu_gpu_handoff/2026-09-22-attention-chain.md). The handoff path reduced median latency from 3.389 ms to 2.847 ms in the recorded 1,000-iteration run, while preserving the benchmark's correctness checks.
- [x] Add unit coverage for placement, dependency scheduling, adaptive planning, and the embedded loop. The earlier fixed-loop suite passed 48 tests on A100; that revision passed 43 locally and skipped five real-CUDA cases.

The later reference-graph/camera milestone passed 69 focused tests on A100;
its local runs passed 60 and skipped nine real-CUDA cases. These historical
test counts do not establish that the original Hopper VM runs on A100. The
October 21 suite, including organization checks, passes 109 locally and skips
10 hardware-dependent/opt-in cases; no new GPU tests ran during this cleanup.

## Implemented, but not finished

- [x] Add a measured CPU/GPU [placement policy](../python/dae/placement.py) that considers work size, estimated execution time, queue delay, deadlines, and a switch margin.
- [x] Add a backend-independent [reference scheduler](../python/dae/heterogeneous.py) for dependency validation, ready/running/complete states, and fixed or flexible placement.
- [x] Add a same-operation CPU-versus-GPU [crossover benchmark](scripts/check_attention_placement.py).
- [x] Add a calibration-driven [adaptive attention runner](scripts/run_adaptive_attention_handoff.py) with an offline planning mode.
- [ ] **Hardware run pending:** measure the crossover curve on compatible coherent GH200 hardware and commit the raw JSON plus a readable summary.
- [ ] **Hardware run pending:** execute the adaptive chain at small, near-crossover, and large work sizes; verify correctness and compare its choice with both static CPU and static GPU placement.
- [ ] **Hardware run pending:** repeat the placement experiment under controlled CPU and GPU queue pressure and report median and tail latency.

The general scheduler is a Python reference/control model. The new native loop below advances a fixed graph directly, while arbitrary graph lowering remains unfinished.

## Embedded feedback loop: first executable prototype

- [x] Add persistent C++ CPU workers for a repeating sensor/preprocess → external feature reduction → controller → next-frame feedback graph.
- [x] Bound buffer use to one slot per independent loop and validate frame-tagged completion tokens before releasing dependent CPU work.
- [x] Add real CPU-reference execution and an independent numerical oracle for every frame's feature and feedback action.
- [x] Add cancellation, failure propagation, ownership checks, and standalone sanitizer stress tests.
- [x] Add and hardware-test an ordinary Torch CUDA adapter using pinned transfers, streams, and completion events, plus a matched blocking-service baseline, on A100-SXM4-80GB without building the Hopper extension.
- [x] Record [local CPU validation](results/embedded_loop/2026-10-18-local-validation.md): 3,300 correct feedback frames across one-loop and four-loop experiments, with raw per-frame records.
- [x] Execute both CUDA adapter modes on A100 and collect size, shared-loop, polling, and longer tail-latency experiments.
- [x] Execute CPU feature work on the persistent native worker pool and expose live queued/running counts for preprocessing, feature, and control work.
- [x] Calibrate native CPU versus GPU event-transport cost on the same host, integrate the measured policy into the running loop, and test held-out sizes against both fixed-device baselines.
- [x] Add linear cost interpolation for bandwidth-bound work after held-out tests exposed early GPU selection from the original log-size interpolation.
- [x] Produce a reproducible [figure gallery](results/embedded_loop/figures/README.md) with raw samples, trial spread, stage breakdowns, and clearly separated historical GH200 results.
- [x] Capture and hardware-test the fixed GPU stage with CUDA Graph replay to reduce repeated Python/driver submission work, retaining event-based buffer ownership.
- [ ] Reduce adaptive-selection overhead and improve queue estimates near the crossover; current adaptive execution can regress against the best fixed placement.
- [ ] Replace the synthetic reduction with a real embedded workload and integrate a compatible VDCores GPU launcher.

Build and run the portable validation:

```bash
python experiments/scripts/build_embedded.py
python experiments/scripts/run_embedded_loop.py --backend cpu --lanes 4 \
  --output experiments/results/embedded_loop/local-check.json
```

See the [reviewed implementation plan](docs/workflows/embedded-loop-plan.md) and [experiment workflow](docs/workflows/embedded-loop-experiments.md) for CUDA runs and measurements. This fixed-graph prototype uses synthetic sensor data; it does not yet lower arbitrary operations into the original VDCores GPU VM or implement coherent GH200 handoffs inside the new loop.

## A100 reference studies — not a VDCores port

The A100 is a reference/data-collection platform. **The original VDCores CUDA
runtime, kernels, instruction encoding, launcher, and Hopper build target remain
unchanged.** The added host-side experiments must not become a replacement
runtime or be described as measured VDCores GPU-VM benefits. Python stays in the
reference execution path intentionally; removing it is not the current priority.

- [x] Add executable reference task graphs with declared inputs, dependencies,
  CPU/GPU capabilities, branching/joining, and bounded feedback contexts.
- [x] Add a separate original-Launcher adapter contract and fake-Launcher tests;
  a concrete split-attention binding is now prepared, but Hopper execution is still pending (see below).
- [x] Add a camera-to-control reference workload using classical lane/obstacle
  processing, previous-command feedback, and an independent NumPy oracle.
- [x] Support user-provided RGB NPZ recordings. Current experiments use generated
  scenes, not validated real-world recordings, learned inference, or a robot.
- [x] Add matched CPU-only, serial GPU, ready-task GPU, and adaptive comparisons,
  with separate calibration/evaluation frames, trial ordering, CPU/GPU background
  load, periodic-arrival backlog, per-loop tails, throughput, and CPU-use reporting.
- [x] Complete a nine-configuration A100 reference study: 108 evaluation runs,
  117,600 checked frames, exact input fixtures, and a [seven-figure gallery](results/camera_control/figures/README.md).
  The [report](results/camera_control/README.md) documents benefits, regressions,
  overload, and what these results can/cannot imply for actual VDCores.
- [ ] Use the reference measurements to propose specific changes to actual
  VDCores; validate any performance claim on the real runtime later.
- [ ] Choose a representative application and evaluate recorded inputs/accuracy.
- [ ] Add optimized GPU-resident/fused and camera-stage CUDA Graph baselines
  before claiming an advantage over an optimized GPU implementation.

See the [reviewed reference plan](docs/workflows/embedded-graph-plan.md) and
[camera experiment workflow](docs/workflows/camera-control-experiments.md).

## Still to build

- [ ] Define the native CPU micro-operation descriptor, capabilities, dependencies, buffers, and completion-token format.
- [x] Add persistent native CPU workers for the fixed embedded-loop prototype.
- [ ] Connect those workers to general VDCores operation descriptors and the original attention handoff graph.
- [ ] Optional later optimization: lower a heterogeneous graph into compact runtime metadata without Python in the steady-state path. Python removal is deferred, not required for the current reference studies.
- [ ] Generalize the shared-memory protocol beyond one counter, including buffer ownership, release/acquire ordering, error propagation, and timeouts.
- [x] Define fixed-loop input-slot ownership, event completion publication, generation checks, error propagation, and terminal cancellation.
- [x] Feed live native CPU-stage counts and outstanding GPU requests into placement for the fixed loop, with measured service-cost estimates.
- [ ] Extend that telemetry and placement to arbitrary VDCores operation graphs.
- [ ] Calibrate the CUDA Graph transport before combining graph replay with adaptive placement.
- [x] Run independent fixed feedback loops on one A100 through CUDA streams and measure per-loop latency and aggregate throughput.
- [ ] Run two or more independent graphs through a shared GPU VCore pool and evaluate contention, fairness, median latency, and tail latency.
- [ ] Integrate a representative embedded/robotics pipeline and measure sensor-to-action latency on the selected target platform.
- [ ] Add full integration tests, operator documentation, and a merge-ready design note for the upstream runtime.
- [x] Add fixed-loop integration/failure tests, CPU CI, and a documented [native completion/ownership contract](docs/knowledge/embedded-loop-native.md).

## Plan to finish

1. **Agree on boundaries.** Review the component map and specify the exact start,
   end, data ownership, and correctness condition for each comparison.
2. **Establish small baselines.** Implement the missing launch, notification,
   and copy/residency cases in the benchmark plan. First test one dependency
   chain with small fixed tasks; do not start with a whole robot application.
3. **Measure components on authorized compatible hardware.** Keep host issue,
   observed completion, GPU service time, and application response separate.
   Record distributions, raw trials, capability information, and blocked cases.
4. **Connect to the real runtime.** Validate the prepared original attention
   binding and repeated launches, then compare matched blocking and asynchronous
   paths. Calibrate the coherent chain separately on compatible GH200 hardware.
5. **Choose realistic workloads with Zhiyuan.** Add recorded inputs and explicit
   accuracy/control criteria. Generated scenes remain reference-only evidence.
6. **Consider further runtime features after evidence.** Improve placement and
   investigate actual VCore-pool sharing only once component costs justify it.
   Python removal and an A100 VM port remain outside the current priority.

Historical GH200 results, A100 reference results, and future component baselines
must retain separate labels. CPU-tested preparation does not establish GPU
correctness, a performance improvement, or a complete embedded runtime.
