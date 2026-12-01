# CPU/GPU additions: cleanup review

October 25, 2026. Scope: the CPU/GPU research additions, their callers, tests,
build/CI hooks, and documentation. The original GPU VM and model implementations
are outside this cleanup. Pre-cleanup source is recoverable at Git commit
`82fca6e`; historical reports identify the revisions actually measured.

## Findings and changes

| Added code | Finding | Change |
| --- | --- | --- |
| `python/dae/placement.py`, `heterogeneous.py`, `graph_execution.py` | Policy interpolation, graph state, worker pools, futures, queue estimates, and multiple transports grew into a separate framework. No original model app calls these modules. The feedback binding depended on them unnecessarily. | Removed; feedback now uses a direct serial loop. |
| `experiments/native/embedded_loop*.cpp` and `embedded*.py` | Fixed synthetic sensor/energy/control runtime, not integrated CPU virtual cores. Its workers, ctypes ABI, telemetry, cancellation, and adapter hierarchy were only needed by that prototype. | Removed with build/calibration/sweep runners and associated tests. |
| `camera_control.py` and camera runners | Generated image-processing application added before an agreed research workload or matched mechanism baseline. Used ordinary Torch, not the VDCores GPU VM. | Removed execution/calibration/load-generation/sweep code and its tests. |
| `check_attention_placement.py`, `run_adaptive_attention_handoff.py` | Device-selection work preceded the basic coordination comparison; coherent calibration remained pending. CPU/GPU placements also used different reduction implementations. | Removed with placement and planning tests. |
| `vdcores_readiness.py`, `vdcores_feedback_experiment.py` | Saved hardware snapshots, plan manifests, multi-mode orchestration, and repeated eligibility checks added more machinery than a single hardware experiment needs. | Removed. Kept a simple Hopper check and the existing Launcher's own resource/operator checks. |
| `attention_feedback.py` and its runner | Blocking versus async stream observation was not a custom-counter comparison. One dependent chain supplied no independent work to overlap. Timed control also repeated the RMS calculation through a Python list purely for auditing. | Replaced with a conventional blocking loop, separate reference validation, and raw per-frame timing. Removed graph adapters, hashes, synthetic task traces, and async comparison. |
| Plotters, result compression helper | Maintained the removed reference studies. The figures and compressed data already exist. | Removed scripts; preserved their output. Recover scripts at the recorded Git revision if needed. |
| Native stress CI | Included `../../src/embedded_loop.cpp`, which no longer existed after relocation. The Python test suite did not exercise this CI step. | Removed the obsolete native CI step together with its runtime. |
| Repository boundary/documentation tests | Enforced an architecture created by the extra framework. | Removed. Retained focused checks of actual feedback data flow and numerical-reference failure. |
| Overlapping roadmaps and old handoff notes | Described removed components as current work and buried the basic research question. | Replaced with one current overview and one short benchmark proposal. |

These were mostly connected side projects, not literally unreferenced functions.
Removing them is a scope correction. Their historical results are still evidence
for the particular Torch experiments that produced them.

## Retained code

- `src/torch_handoff.cu` and `setup_handoff.py`: actual signaling mechanism.
  All exported bridge operations are used by the two retained handoff runners.
  Tensor/device checks, atomic memory ordering, and wait timeouts remain because
  they are needed for the protocol's correctness. CUDA implementation is unchanged.
- `cpu_gpu_handoff.py`: useful signaling proof, now explicitly labeled
  launch-inclusive and retaining raw samples in new output.
- `check_attention_handoff.py`: measured legacy chain, with its control-only
  dependency and custom-consumer comparator made explicit. New output includes
  raw samples. Archived measurements are unchanged.
- `attention_feedback.py` and `run_vdcores_feedback.py`: conventional actual-VM
  feedback baseline, with no general executor or placement policy.
- Lazy package imports and Launcher async buffer retention: still needed by
  the standalone extension and prequeued handoff runner, respectively.

## What remains missing

The next implementation is the small matched, output-dependent chain in the
[benchmark proposal](BENCHMARK_PROPOSAL.md), including a normal consumer baseline.
Then collect real paired hardware measurements. The simplified feedback path
still needs Hopper validation, especially repeated launches with changing input.
There is no new speedup result from this cleanup.

Counter notification, kernel-launch cost, and bulk-data movement still need
separate measurements after the basic baseline. Defining a custom bulk-copy
path and choosing a realistic workload remain open research decisions.

## Local verification

CPU/GPU source and tests went from 6,695 lines in 40 files to 985 lines in
8 files, including the unchanged CUDA bridge and its build script. The retained
three CPU data-flow/reference tests pass. Python source parsing, CLI help, and
current documentation links were checked. All 135 historical result files
match their pre-cleanup hashes. The original GPU runtime, Launcher, model apps,
and build implementation are unchanged. No GPU compilation or execution ran.
