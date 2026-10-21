# VDCores-Embedded agent handoff, October 19, 2026

## Start here and preserve the working tree

Local repository: `/Users/agupta/Desktop/Projects/vdcores`.
GitHub: https://github.com/vdcores/vdcores.
Branch: `anant/cpu-gpu-handoff`.

The last pushed commit at this handoff is `9a89a8c`, which records the A100
reference findings and actual-runtime validation gates. Local HEAD is
`e0407c7`, `add offline readiness contract for actual VDCores feedback
experiments`. The new concrete attention binding, hardware experiment
orchestrator, expanded CLI/tests, and CI additions are still uncommitted.
This handoff file is also new local work. Check status before changing anything;
do not discard these files or assume GitHub contains them. No new work was
pushed as part of the truth-file/handoff request.

Read `AGENTS.md`, `README.md`, and the required runtime model, operator semantics,
and inspection workflow before runtime changes. Detailed task notes are in
`.agentlog/2026-10-18-vdcores-feedback-preparation.md`. The reviewed latest plan
is `experiments/docs/workflows/vdcores-feedback-preparation.md`.

## User intent and limits

Anant wants dependency-driven CPU/GPU embedded execution connected to actual
VDCores. Keep Python for now. Do not rewrite/port the original Hopper runtime
to make it work on A100. A100 experiments are reference/data collection to
inform later design. The latest implementation request was to complete what
can be done without GH200 or any GPU hardware, preparing future experiments.
No remote hardware was used for that preparation. Do not provision instances,
use old SSH access, or start GPU workloads without current user direction.
Split future changes into understandable commits. Explain mechanisms and
limitations in plain language; Anant has repeatedly asked what is actually
happening and whether results establish VDCores benefits.

## What the project is doing

Original VDCores decouples GPU memory and compute work into virtual cores with
explicit dependencies. The embedded extension explores CPU tasks participating
in dependency-driven execution and repeated feedback. Work should start when
its inputs are ready, with placement informed by actual costs and contention.
Distinguish three evidence levels: the original GPU VM, host/reference
experiments, and code prepared for future hardware validation. They are not
interchangeable.

## Earlier actual-VDCores/GH200 work

Implemented a CPU-resident PyTorch int32 counter with CPU `std::atomic_ref`,
system-scope CUDA atomics, and a PyBind bridge. Capability checks gate coherent
host-memory use. GPU-to-CPU notification and CPU-to-GPU acknowledgement were
compiled and run on GH200.

The real fixed chain was VDCores split-KV attention -> CPU dot product ->
prequeued GPU dot product. A shared coherent counter carries completion and
acknowledgement. Across 1,000 recorded iterations, median end-to-end latency
fell from 3.389 to 2.847 ms (15.97%); p95 fell from 3.579 to 3.034 ms. Attention
normalized mean error was 0.002002, below 0.05; both dot products matched exactly.
See `experiments/results/cpu_gpu_handoff/2026-09-22-attention-chain.md`.

The mechanism was avoiding a later host launch/synchronization step by queuing
a known successor early. This does not prove a general heterogeneous scheduler,
arbitrary VCore sharing, or intrinsic atomic latency. Earlier notification and
round-trip timings around 536/540 microseconds included fresh Python/PyBind and
kernel-launch overhead. A separate user-confirmed 20% claim predates this fixed
benchmark; do not merge its scope with the repository-recorded 15.97% result.

Also implemented measured placement policy, a backend-independent dependency
scheduler, coherent crossover benchmark, and adaptive attention runner. Real
coherent calibration and adaptive execution remain pending.

## October fixed-loop and A100 reference work

`experiments/native/embedded_loop.cpp` implements persistent native CPU workers for a fixed
preprocess -> external reduction -> CPU control -> next-frame feedback loop.
It bounds slots per lane, checks frame/generation ownership, and drains on
failure/cancellation. Apple M4 Pro runs checked 3,300 frames against an
independent oracle. Address/undefined-behavior and thread sanitizer stress runs
each passed 4,000 frames and 100 cancellation/destruction cycles. This is not
general native CPU operation lowering into VDCores.

Ordinary Torch pinned-transfer/stream/event and CUDA Graph adapters were tested
on A100, with native CPU/GPU calibration, live work counts, held-out sizes,
blocking baselines, and tail studies. Linear interpolation was added after
log-size interpolation selected GPU too early for bandwidth-bound work.
Adaptive overhead and queue estimates remain imperfect. See
`experiments/results/embedded_loop/` and its `figures/README.md`.

`python/dae/graph_execution.py` adds reusable named-buffer task DAGs,
CPU/GPU capability constraints, branching/joining, bounded feedback contexts,
CPU futures, completion events, and terminal drain behavior. Its original
Launcher adapter calls `launch_async()`, observes stream completion, and then
calls `synchronize()` to release retained launch metadata before reuse.

The camera-control reference performs CPU ROI/normalization -> parallel
lane/obstacle perception -> CPU steering/speed -> next-frame ROI/controller
feedback. It uses generated classical-image-processing scenes, supports RGB NPZ
recordings, and is not learned perception or physical robot validation. The
recorded scene does not move in response to commands.

The final A100 study used nine configurations, four methods, and three trials:
108 runs, 117,600 checked frames, 110,400 measured after warmup. Raw traces,
exact fixtures, hashes, and seven PNG/SVG plots are under
`experiments/results/camera_control/`. All 69 focused tests passed on that A100 at the time.

Important findings:

- Small images favored CPU on that host.
- Large images/four loops: ready-task GPU median response was 7.773 ms versus
  serial GPU's 12.098 ms, a 35.7% reduction against that serial baseline.
- In the longer large/four-loop run, adaptive median was 7.384 ms versus
  ready-task GPU's 7.957 ms, but p99 worsened from 9.541 to 14.919 ms; 10 ms
  deadline misses rose from 32 to 2,013 out of 12,000 measured frames.
- At 2,000 requested frames/s all methods overloaded. Arrival-to-output latency
  includes backlog. Faster active processing alone does not guarantee deadlines.

These are ordinary Torch reference results. They do not measure the original
VDCores memory/compute virtual cores, establish a VDCores speedup, or predict
GH200 thresholds. Serial GPU was not an optimized fused/resident baseline.
Do not hide adaptive tail regressions behind median gains.

## Latest hardware-free preparation

The new concrete binding targets the existing
`app/python/attention_split_kv.py` rather than substituting a new Torch GPU
attention kernel. It prepares this feedback path:

CPU query preparation -> original VDCores split attention -> CPU controller
using the attention output -> changed query for the next frame.

Files:

- `experiments/python/dae_experiments/vdcores_readiness.py`: standard-library-only plan/capability
  contract. Separates GPU VM execution eligibility from coherent host-memory
  atomics. Rejects Ampere and Blackwell for the current Hopper build. Checks
  required operator exports and the selected app's resources. A supplied JSON
  snapshot is offline assessment, never permission to execute.
- `experiments/python/dae_experiments/attention_feedback.py`: loads the existing app without launching
  its CLI; restores argv/import paths; updates the existing BF16 query buffer
  in place so tensor/TMA addresses and shapes stay stable. After completion it
  publishes an owned CPU output copy. CPU control computes an output-dependent
  state, and that state changes the next query. One Launcher operation is
  outstanding at a time. It drains on failures and has no Torch GPU fallback.
- `experiments/python/dae_experiments/vdcores_feedback_experiment.py`: prepares a separate all-frame
  attention-reference validation phase and alternating paired blocking/async
  trials. Uses the original app's GQA reference. Records raw frames/tasks,
  feedback hashes, environment, source hashes, runtime binary hash, and partial
  failure reports. Warmup is excluded from summaries; the final attention
  output of each timed trial is checked after timing stops.
- `experiments/scripts/run_vdcores_feedback.py`: explicit mutually exclusive plan,
  preflight, and execute modes. Execution requires a fresh output path and live
  preflight. Unsupported hardware produces a blocked report without timings.
  No existing output overwrite and no silent simulated success.
- `experiments/tests/test_vdcores_readiness.py`, `experiments/tests/test_attention_feedback.py`:
  CPU-only contract tests, including fake Launcher behavior, owned output,
  failure/drain, repeat-trial reset, feedback, and refusal to fall back.
- `experiments/tests/test_attention_feedback_hardware.py`: opt-in real-runtime test,
  requiring `VDCORES_RUN_HARDWARE_TESTS=1`; implemented but NOT run.
- `.github/workflows/embedded-loop.yml`: local edit adding these tests to CPU
  CI. This is configuration preparation, not a remotely passing workflow.

Crucially, this new integration uses CUDA stream completion plus CPU readback,
NOT the coherent counter protocol. H100-class Hopper can be a future GPU-VM
validation target if live screening/build/execution pass; it does not establish
ordinary CPU-tensor coherence. The chosen attention app requests 16 SMs and
202 KiB dynamic shared memory. Do not apply the whole Llama demo's 132-SM
assumption to this small app. H200 remains a candidate subject to verification;
GB200 is not a drop-in target for the architecture-specific sm_90a binary.

The original CUDA sources, kernels, instruction encoding, Launcher, and Hopper
build target were not changed in this preparation. A single causal feedback
chain has no assumed asynchronous speedup. Timings will include query copying,
output zeroing/readback, Python coordination, and the audited CPU controller.
The scalar audit is intentionally included equally in both modes. Separate
initial reference checks plus final trial checks do not independently verify
every GPU attention output during timing. No new GPU results exist yet.

## Verification and safe commands

Latest local focused test run on October 19: **101 passed, 10 skipped**.
Nine skips are existing CUDA cases, one is the new opt-in real-VM test.
CPU doubles validate contracts only. Live local preflight correctly reports no
CUDA and exits 2. Plan mode imports no Torch/CUDA and creates no measurements.

From the repository root:

```bash
python experiments/scripts/run_vdcores_feedback.py --plan-only
python experiments/scripts/run_vdcores_feedback.py --preflight
python -m pytest -q experiments/tests/test_placement.py experiments/tests/test_heterogeneous.py experiments/tests/test_adaptive_plan.py experiments/tests/test_embedded_loop.py experiments/tests/test_graph_execution.py experiments/tests/test_camera_control.py experiments/tests/test_vdcores_readiness.py experiments/tests/test_attention_feedback.py experiments/tests/test_attention_feedback_hardware.py
git diff --check
```

Do not run `--execute` on this Mac or fake eligibility to bypass preflight.
Future authorized hardware work should build matching Torch/CUDA with the
required original attention/reduction/termination operators, pass live
preflight, run validation-only first, then paired trials under the existing
external launch-timeout wrapper. Host-side timeout cleanup cannot preempt a
hung CUDA driver/kernel. Inspect runner flags and existing workflows before use.

## Remaining work and suggested continuation

1. Review the uncommitted binding/orchestrator and CPU tests, including failure
   handling, partial-result serialization, stream ownership, and repeat-launch
   behavior. CPU tests passing does not settle the actual Launcher/GPU behavior.
2. Finish the hardware runbook and root README checklist update. The README and
   `experiments/docs/knowledge/python-task-graphs.md` still describe concrete
   workload binding as pending; source preparation now exists, hardware
   validation remains pending. Preserve historical A100 report scope.
3. Commit code/tests and documentation in separate readable chunks. Readiness
   commit `e0407c7` already exists locally. Do not claim push without verifying
   a successful push; none was requested/performed in this latest handoff task.
4. When hardware is available and authorized: validate original attention,
   repeated reset/relaunch, both completion modes, CPU feedback, and failure
   behavior. Collect full latency, tails, throughput, stage costs, and repeat
   variation. Compare equal workloads and report regressions.
5. Separately return to GH200 coherent placement calibration and decide how to
   connect coherent signaling to the new feedback graph. Do not relabel the
   stream/readback path as coherent zero-copy execution.
6. General CPU descriptors/native graph lowering, generalized shared-buffer
   ownership, calibrated queue/deadline policy, actual GPU VCore-pool sharing,
   representative recorded application data/accuracy, and stronger GPU-resident
   baselines remain incomplete. Python removal is deferred.

## Resume truth update

Canonical fact bank:
`/Users/agupta/Desktop/Career-Job/Anant-Resumes/README.md`, Capra/VDCores section.
Updated October 19 with the native loop, A100 reference findings and regressions,
new actual-attention preparation, CPU test result, local/uncommitted status,
and outstanding validation gates. Generic variants in both graduation-year
trees and company VDCores entries were reviewed; resume PDFs were intentionally
unchanged because the measured GH200 result remains the strongest direct
VDCores claim and the new binding has no hardware result. Never transfer the
A100 35.7% to VDCores or describe the new code as deployed/validated on Hopper.
