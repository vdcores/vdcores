# Embedded VDCores: project overview

Status updated November 1, 2026. This is the current project overview.

## What is the idea?

Original VDCores organizes memory work and computation inside a GPU into
separate software workers called virtual cores. They coordinate through
dependencies. They are not extra physical GPU cores.

Our research asks whether that approach can help when CPU work sits between
GPU operations. Normally the CPU waits for GPU work to finish, processes the
result, and launches the next GPU operation. If we queue the next GPU operation
early and release it with a shared signal, can we reduce the total time?

That is the first question to test. A general CPU/GPU scheduler or robotics
system would be a later project, if these measurements justify it.

**Current hardware validation:** the cleaned chain rebuilt on GH200 and passed
6,608 exact checks, with **25.6–27.4% lower custom median latency** across three
trials. Notification showed **10.5–10.9% lower** custom medians; continuation
showed **59.2–61.5% lower**, with prelaunch/readiness outside its timer.
Actual original VDCores split-attention feedback also passed changing-query
reference checks and ran at **2.882–2.883 ms median** as a conventional baseline.
There is no custom attention-feedback comparison yet. Each new result includes
raw samples, measured source archives, source hashes and reproduction commands:
[chain](results/cpu_gpu_chain/2026-11-01T204345Z-gh200/README.md),
[components](results/bridge_components/2026-11-01T204515Z-gh200/README.md),
[attention](results/vdcores_feedback/2026-11-01T205000Z-gh200/README.md).
The [October 25 chain](results/cpu_gpu_chain/2026-10-25-gh200/README.md)
remains historical evidence from its earlier source snapshot.

## Progress at a glance

| Part | Status | What it establishes |
| --- | --- | --- |
| Original VDCores GPU runtime | Existing foundation | GPU memory/compute virtual cores and model operators |
| Shared-counter bridge | Implemented; exercised on GH200 | CPU and GPU can signal each other using coherent host memory |
| Historical attention handoff | Measured, with limited comparator | Control ordering around actual VDCores attention |
| Matched scalar dependency chain | Cleaned source rebuilt; all 6,608 checks passed November 1 | A small real data dependency can benefit from the bridge |
| Notification experiment | Measured; 6,608 exact checks passed | Event versus counter submission-to-observation latency |
| Continuation experiment | Measured; 6,608 exact checks passed | Fresh launch versus releasing an already-running consumer |
| Actual attention feedback baseline | GH200 reference checks and three timing trials passed | Conventional full feedback latency; no custom comparator |
| Custom data transfer and realistic workload | Not established | Research questions for subsequent work |

The embedded project currently consists of a bridge and experiments around it.
There is no integrated CPU virtual core inside the original VDCores instruction
runtime yet. Here, “embedded” describes the intended CPU/GPU feedback use case;
we have not demonstrated a deployed embedded application.

## What components do we have?

| Component | Job | Location |
| --- | --- | --- |
| Existing VDCores GPU runtime | Executes attention and other GPU computation; not used in the first standalone benchmark | `src/runtime.cu`, `include/dae/`, `include/task/` |
| Shared-counter bridge | Signals readiness between CPU and GPU using release/acquire atomics | `src/torch_handoff.cu`; new experiment follows the same protocol |
| CPU calculation | Reads GPU scalar `a`, writes `b = 2a + 1` | `native/cpu_gpu_chain.cu` |
| GPU successor | Reads CPU scalar `b`, writes `c = 3b`; plain or prequeued waiting version | `native/cpu_gpu_chain.cu` |
| Benchmark runner | Executes both methods and records correctness, raw latency, and CPU time | `scripts/benchmark_cpu_gpu_chain.py` |

The bridge is separate from the GPU runtime. Its signal and waiting consumer
are separate CUDA kernels. We have not added CPU virtual-core instructions to
VDCores. The counter communicates readiness; it does not copy the output tensor.

The first benchmark fuses the producer's signal into its reduction kernel.
Input values stay in GPU memory. The result, CPU response, and final output are
three scalars in coherent host memory, accessed directly in **both** methods.
The counter is a separate integer. There is no explicit bulk copy in this test.

```text
GPU: a = sum(x*x) over 1,024 values
    ↓ a is in shared coherent memory; event or counter tells CPU it is ready
CPU: b = 2a + 1
    ↓ b is in the same shared buffer; launch or acknowledgement releases GPU
GPU: c = 3b
```

Traditional uses CUDA-event polling followed by a normal consumer launch.
Custom uses counter polling and an already-queued consumer waiting for the CPU.
Both run inside native code. Their total coordination costs differ; the result
does not isolate notification cost from launch cost.

The conventional feedback loop's CPU calculation is a small synthetic RMS and
control formula, not a robotics algorithm. Its timing includes the Launcher's
per-call instruction setup, output conversion/readback, and Python overhead.

## Earlier attention experiment

On GH200, the recorded experiment ran:

```text
VDCores attention finishes
  → GPU changes counter to 1
  → CPU sees 1 and computes a dot product
  → CPU changes counter to 2
  → prequeued GPU consumer sees 2, computes a dot product, and signals completion
```

The final recorded run took **2.847 ms median versus 3.389 ms** for its blocking
comparison, about **16% lower latency**. See the
[original report](results/cpu_gpu_handoff/2026-09-22-attention-chain.md).

There are two important limitations: the CPU dot uses prepared input, not the
attention output, and the GPU dot does not use the CPU result. This demonstrates
a control dependency, not a full data-dependent application. The blocking
comparison also uses the custom wait-and-dot kernel with its wait already
satisfied. The new standalone benchmark supplies a plain consumer and real data
dependencies, but does not change or rerun that historical attention experiment.

## The first clean comparison

The October 25 run held the arithmetic and payload location fixed while changing
coordination. CUDA 12.8 and PyTorch 2.7.0 ran on one idle GH200. Each of three
trials used 100 warmup pairs and 1,000 measured pairs, alternating method order.
Two different input fixtures checked correctness, and every timed operation was
also checked after timing.

| Trial | Traditional median | Custom median | Reduction |
| --- | ---: | ---: | ---: |
| 1 | 16.352 µs | 12.352 µs | 24.46% |
| 2 | 16.480 µs | 12.448 µs | 24.47% |
| 3 | 16.737 µs | 12.320 µs | 26.39% |

The timer starts before submitting the GPU producer and stops after the GPU
consumer completes. It includes native submission, polling, CPU arithmetic and
GPU work. Allocation, input upload, Python dispatch and correctness assertions
are outside it. Raw samples, p95, host-thread CPU time, versions and source hashes
are in the [recorded report](results/cpu_gpu_chain/2026-10-25-gh200/README.md).

This is a useful positive result for one small bridge task. It does not establish
an application speedup, reduced CPU usage, or a universal advantage. A percentage
on a roughly 16 µs chain also says little about the benefit on millisecond-scale
computation. We need the next measurements to explain where the saving comes from.

## Two component experiments, measured November 1

Both live in the same small native benchmark source, reuse its arithmetic, and
have one Python runner: `scripts/benchmark_bridge_components.py`. No full VM
build is needed. Both rebuilt and passed on the same idle GH200 as the new
chain. Their [report](results/bridge_components/2026-11-01T204515Z-gh200/README.md)
records three trials, raw samples and the exact measured source.

### 1. GPU-to-CPU notification

**Question:** how quickly can the CPU observe and read a GPU-produced result?

Both methods sum the same 1,024 squared GPU-resident values into a coherent host
scalar. Traditional records and polls a CUDA event. Custom publishes a shared
counter from the producer, and the CPU polls that counter before reading the scalar.

Time starts before producer submission and ends after the CPU reads the result.
The final stream drain is outside the timer. There is no CPU calculation or GPU
successor. This removes the successor-launch difference from the comparison.
It still includes producer launch and computation: it is not raw atomic latency.
The custom notification occurs just before kernel exit; event completion occurs
after kernel completion. That is part of the distinction being measured.

### 2. CPU-to-GPU continuation

**Question:** once a CPU result is available, how much does prelaunching the next
GPU operation reduce the remaining time?

CPU writes `b`; GPU computes `c=3b`. Traditional launches the plain consumer.
Custom launches the waiting consumer ahead of time, waits for its readiness
signal, then starts timing and publishes `b` plus the release signal. Both timers
end at the same stream-completion boundary, with identical scalar payload access.

Prelaunch and readiness polling are outside this timer. The custom case therefore
measures a condition we might arrange in a pipeline, not a free replacement for
launching kernels. The waiting kernel occupies GPU resources. The original full
chain remains necessary because it includes the prelaunch cost in total latency.

For each experiment, defaults are three trials, 100 warmup pairs, 1,000 measured
pairs, alternating method order, two correctness fixtures, raw samples, median,
p95 and host-thread CPU time. A slower or mixed custom result is reported directly.
Do not add the component medians to reconstruct the full-chain timing: their
execution conditions and timing boundaries differ.

## What is unproven?

Two smaller notification controls are now prepared in the existing component
runner. `matched_notification` makes **both** producers publish the counter, so
the comparison no longer includes an extra counter store only on the custom
side. `empty_notification` also replaces the reduction with one scalar write,
so it asks how the event/counter difference behaves with almost no producer
work. Both still include kernel launch and completion semantics: neither is a
pure atomic latency measurement. No new hardware measurements have been made.
Run them together with `--experiment all` or individually by name after
rebuilding the optional handoff extension. The host wrapper accepts `micro`
to run all four component cases on a new coherent GH200.

- Whether the standalone chain's improvement carries over to actual VDCores
  attention and meaningful CPU work. The first matched chain now works; this
  application-level result is still missing.
- The isolated cost of handoff versus launch. Historical counter timings
  include Python dispatch and fresh GPU launches.
- Benefits from different transfer/residency paths. No custom bulk-copy
  mechanism has been defined by the counter implementation.
- The resource cost of a GPU consumer waiting for the CPU, especially when
  other work competes for the GPU.
- A custom bridge benefit for actual attention feedback. The conventional
  baseline now passes three changing-query reference checks and trial-final
  checks on GH200; it does not compare mechanisms or reference-check every
  timed iteration.

The A100 camera and worker-pool experiments used ordinary Torch operations.
They explored other scheduling questions, but did not run the VDCores GPU
runtime. Their [results](results/camera_control/README.md) remain as historical
evidence. Their execution frameworks have been removed from the active project.

## What should we do next?

Review the [first comparison](results/cpu_gpu_chain/2026-10-25-gh200/README.md)
before expanding the benchmark. It checked 6,608 chains, including two validation
fixtures and warmup; all three stages matched the exact CPU reference.

The component experiments and conventional actual-attention feedback baseline
now pass on GH200. Review their raw results before integrating the custom bridge
into the matched actual-attention loop. Compare a few fixed payload/residency
cases only after defining the proposed custom copy path.
Choose a larger workload after Zhiyuan shares his findings. There is no need
for a placement policy, general graph executor, or camera demo before this.
The [benchmark proposal](docs/BENCHMARK_PROPOSAL.md) specifies this comparison.

## Runners

On a prepared coherent GH200 host, rebuild and rerun the first
comparison from the local checkout with one command:

```bash
bash experiments/scripts/run_chain_on_host.sh USER@HOST /path/to/key.pem
```

This copies the working source (including uncommitted changes) to
`~/vdcores-bench`, builds only the optional handoff extension, runs the two
correctness fixtures and three paired trials, and retrieves the report/raw
samples into a fresh timestamped local result directory. It uses the host's
installed CUDA/PyTorch and installs PyBind headers only if missing. It does
not build the full VM. Add `components` to run the two new experiments instead:

```bash
bash experiments/scripts/run_chain_on_host.sh USER@HOST /path/to/key.pem components
```

On a host with the extension already rebuilt, select either experiment directly:

```bash
python3 experiments/scripts/benchmark_bridge_components.py --experiment notification
python3 experiments/scripts/benchmark_bridge_components.py --experiment continuation
```

The November 1 source was rebuilt and CUDA-validated, including the original
chain regression check. Rebuild and rerun after subsequent native changes.
Historical results retain their original hashes; they do not describe this newer
source snapshot.
The host and key are arguments so a replacement machine can be used.

| Runner | Purpose | Hardware |
| --- | --- | --- |
| `scripts/benchmark_cpu_gpu_chain.py` | First matched data-dependent chain, event/relaunch versus counter/prequeued consumer | Coherent host memory and native host atomics; tested on GH200 |
| `scripts/benchmark_bridge_components.py` | Notification and continuation experiments; GH200 validation passed | Same coherent GH200 requirements |
| `scripts/cpu_gpu_handoff.py` | Launch-inclusive signaling/round trip, no payload | CUDA system supporting the bridge's host-memory atomics; GH200 was tested |
| `scripts/check_attention_handoff.py` | Historical attention + independent dots comparison | Compatible Hopper build and coherent host memory; GH200 was tested |
| `scripts/run_vdcores_feedback.py` | Conventional output-dependent attention baseline, GH200 validation passed | Hopper build; uses explicit readback, not shared-counter signaling |

Build the counter extension with `make handoff`. Actual attention also needs
the main runtime built with split-attention and post-reduce operators.
The feedback runner uses the existing app's 16-SM schedule and 202 KiB shared
memory request. All these resource requirements must fit the target GPU.
November 1 built the three selected split-attention/post-reduce/terminate
operators under the existing CUDA 12.8 using CUTLASS v4.0.0 headers; see its
[result/reproduction report](results/vdcores_feedback/2026-11-01T205000Z-gh200/README.md).

Example for a prepared Hopper machine, from the repository root:

```bash
python experiments/scripts/run_vdcores_feedback.py --iterations 100 --warmup 10 --trials 3 --output /tmp/vdcores-feedback.json
```

This records a conventional baseline, not a custom-mechanism speedup. Run the
small CPU wiring test with `python -m pytest -q experiments/tests`.

## Why the code became smaller

Earlier work added synthetic CPU workers, camera demos, placement policies and a
generic graph executor. These explored other questions before we had a clean
baseline for the central mechanism. The A100 studies used ordinary Torch rather
than the VDCores VM, so they could not establish the intended integration benefit.

The October 25 cleanup removed those execution frameworks and overlapping plans,
while preserving historical results and the original GPU runtime. At that point,
the CPU/GPU source/test scope shrank from 6,695 lines across 40 files to 985 lines
across 8 files, before adding the new matched benchmarks. This was a scope
correction: much of the removed code was connected but premature, not literally
unused. See the [cleanup review](docs/CLEANUP_REVIEW.md).

The current additions use shared arithmetic, buffer validation, polling, sample
formatting and environment recording. The timed paths remain explicit. The
November 1 host run rebuilt and exercised the native cleanup on GH200, passed
three CPU feedback tests, and validated the actual split-attention baseline.
These are fixed workload results on an idle coherent host, not general
memory-ordering proofs or an application-level custom speedup.
