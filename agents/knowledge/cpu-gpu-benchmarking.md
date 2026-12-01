# CPU/GPU benchmarking scope

Current entry point: [experiments/README.md](../../experiments/README.md).
The October 25 cleanup removes general host scheduling/placement, native
synthetic worker loops, camera workloads, and hardware-snapshot orchestration.
Do not restore those frameworks as prerequisites for the basic benchmark.

Retained: optional `src/torch_handoff.cu` bridge, counter and historical attention
handoff runners, and a direct conventional actual-attention feedback baseline.
The old GH200 chain has control dependencies between prepared dots, not payload
dependencies. Its blocking comparison still uses the custom waiting consumer.
The new direct feedback loop uses explicit readback and is hardware-unvalidated.

The first matched chain is implemented in `experiments/native/cpu_gpu_chain.cu`
and `experiments/scripts/benchmark_cpu_gpu_chain.py`, built into the optional
handoff extension. It uses a GPU reduction of 1024 float64 values, CPU b=2a+1,
and GPU c=3b, with the same coherent payload buffers in both methods. Native
event polling/relaunch is compared with counter/prequeued continuation.
Three GH200 trials reduced median latency by 24.46%, 24.47%, and 26.39%; 6608
chains were checked including warmup and two fixtures. Evidence is under
`experiments/results/cpu_gpu_chain/2026-10-25-gh200/`. This is standalone bridge
evidence, not original-VM execution. CUDA 12.8/PyTorch 2.7.0 built successfully
with only missing PyBind headers installed. The archived hashes identify that measured source snapshot; current source has since changed.

October 27: added `benchmark_bridge_component` in the same native source and
`benchmark_bridge_components.py`. Notification times producer submission through
CPU read, with final drain excluded. Continuation confirms the custom consumer
is running before timing CPU publication through common stream completion;
prelaunch is excluded. Both reuse arithmetic, validation and sample helpers.
The one-command host wrapper accepts optional `components` (default `chain`).
These additions are locally checked only; no CUDA compiler/host run this turn.
Rerun the original chain after rebuilding. Do not claim the component medians
sum to the full chain. Next: run these, then copy/residency and actual attention.
Historical result files remain unchanged. Removed code is recoverable at
`82fca6e`; measured reports carry their own original implementation revisions.

Readability follow-up: benchmark stream/event lifetime is owned by one small
`BenchmarkResources` object, which releases a GPU waiter before draining on exit.
Timed paths remain explicit. Consumer modes are named (Plain, WaitForCpu,
AnnounceAndWait); event polling has one helper. The legacy counter runner now
imports the optional extension through the lazy package, with no direct-binary
fallback or module-global runtime. CUDA rebuild/run remains pending.


November 1 hardware validation supersedes the pending status above. The cleaned
native chain/RAII/ConsumerMode implementation rebuilt under system CUDA 12.8 and
Torch 2.7.0 on ubuntu@192.222.50.29, with no native source changes needed. New
result directories are `experiments/results/cpu_gpu_chain/2026-11-01T204345Z-gh200`,
`experiments/results/bridge_components/2026-11-01T204515Z-gh200`, and
`experiments/results/vdcores_feedback/2026-11-01T205000Z-gh200`. All have raw
samples, source hashes, exact measured-source archives and reproduction notes.
The first two each check 6,608 operations per experiment with exact references.
Chain custom medians were 25.6–27.4% lower; notification 10.5–10.9% lower;
continuation 59.2–61.5% lower with prelaunch/readiness excluded. Never sum these
component medians. GPU was idle before each experiment; runs were sequential.

Actual split-attention uses exactly
`OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim_split`,
`OP_ATTN_SPLIT_POST_REDUCE`, and `OP_TERMINATEC` in this app. An explicit
`DAE_COMPUTE_OPS` list bootstraps the runtime, then the app's `-w` emits that same
list. Existing source requires CUTLASS's `cute/algorithm/tensor_reduce.hpp`:
v3.9.2 lacks it, v4.0.0 (`b995f933179c22d3fe0d871c3a53d11e4681950f`)
works on existing CUDA 12.8 via its include directory in CPATH. No toolkit update
or runtime changes were required. PyBind11 headers were also missing; system
Torch's build fell back to distutils because ninja was absent, which worked.

The direct feedback runner supports `--trials` (default 3), records file hashes
without requiring `.git`, preserves failed phase/error metadata, and records
per-frame reference errors for the three changing-query validation frames.
Three 10-warmup/100-measured trials gave 2.882–2.883 ms medians, with normalized
reference errors around 0.20%, below unchanged 5% tolerance. Full reference checks
cover three validation frames plus each trial's final output; timed frames are
otherwise only checked finite. This is a conventional baseline, not custom
attention-feedback speedup. The three retained CPU wiring tests passed on host.

Independent parent review of the November data is in
`experiments/docs/GH200_RESULTS_REVIEW.md`; raw medians/p95, operation counts,
attention reference errors and every recorded hash against source archives were
verified. The 26-slide explanation is `experiments/docs/vdcores-project-slides/`.
It includes editable LaTeX, vector figures and copies of the reviewed raw JSON.

The slideshow was shortened to 11 slides. CPU-pause sensitivity is prepared
(`benchmark_cpu_pause.py`, optional native cpu_pause_us argument, default zero).
This simulates delay with sleep; no new CUDA build/run completed. SSH host identity
changed and user confirmed the .29 instance is gone. Do not reconnect to it.

November 2: slide deck reorganized into 13 pages: component map and protocol,
then setup/comparison and results pairs for each of the four experiments, followed
by next work and evidence. Attention remains baseline-only. PDF and LaTeX bundle refreshed.

Presentation delivery: `experiments/docs/vdcores-project-slides/presenter.html`
embeds the 13 slide images and speaker notes, with a separate audience popup.
Share the audience window only. `speaker-notes.md` stores the spoken script.
Regenerate embedded images if the PDF changes; the HTML is a snapshot.

December 1: prepared two smaller notification controls within the existing native
component routine and Python runner. `matched_notification` has both producer
variants publish the counter; `empty_notification` additionally replaces the
reduction with a scalar read/write. Existing `notification`, `continuation`, and
`both` defaults remain. Run `--experiment all` or host wrapper `micro` on a new
coherent GH200. These variants have no hardware results yet; they still include
kernel launch and different event-versus-counter completion semantics.
