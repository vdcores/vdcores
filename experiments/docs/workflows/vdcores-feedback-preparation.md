# Actual VDCores feedback integration: hardware-free preparation

## Scope and reviewed plan (2026-10-18)

User requests the steps that can be completed without GH200 or any GPU machine.
Keep Python and the existing Hopper VM/kernels/build target. Do not expand the
A100 reference executor or run cloud experiments. Start from the existing
`app/python/attention_split_kv.py` workload, not a new Torch GPU replacement.

1. Add a pure-Python hardware contract and experiment manifest. Distinguish
   running the sm_90a GPU VM from the stronger coherent-counter requirements.
   Support plan-only and offline capability assessment without Torch/CUDA import.
2. Bind actual split attention to the existing host graph: CPU query preparation
   -> original VDCores Launcher -> CPU controller -> next query. The CPU controller
   must consume the attention output, not an unrelated dot product.
3. Prepare matched blocking-launch and asynchronous-stream-completion modes.
   Use one exclusive Launcher/feedback lane; do not claim arbitrary VCore sharing.
   Validate attention against the app's existing GQA reference separately from
   measured trials, plus final-frame checks after each trial.
4. Add CPU-only fake-Launcher tests of data binding, feedback, output lifetime,
   failure/drain, and missing/unsupported hardware. Add an explicit execution CLI
   that refuses CPU/Torch fallback and produces no timing data in plan-only mode.
5. Update checklist, CI, hardware runbook, and commit in readable chunks. Clearly
   distinguish prepared code, CPU contract coverage, and pending real execution.

## Review before implementation

- H100/H200-class Hopper can target sm_90a; an A100 cannot. Blackwell is not an
  automatic substitute for an architecture-specific Hopper binary. Inspect
  capability and compiled operator exports rather than matching product names.
- The chosen existing app uses 16 SMs and a 202 KiB requested dynamic shared
  memory allocation, not a hard-coded requirement to own every 132-SM device.
- H100 GPU execution does not establish support for atomically sharing an ordinary
  CPU tensor. The existing coherent attention test requires host page tables;
  retain that gate and report native host atomics/pageable access separately.
- Stream completion is a separate transport, not a silent replacement for the
  coherent-counter experiment. It can prepare useful real-VM integration for H100
  while GH200 is unavailable, but requires its own measurements later.
- `launch_async()` keeps launch metadata alive; stream completion must precede
  `synchronize()` cleanup and host output publication. CPU readers receive owned
  output copies before the next launch can overwrite the reusable GPU output.
- Query feedback updates existing tensors in place, preserving TMA pointers and
  shapes. Restore CLI arguments/import paths after loading the original app.
- Full GQA checks must not be timed as application performance. Single-chain
  asynchronous execution may be slower; this first integration is a correctness
  target, not an assumed speedup. No numerical performance claims from CPU doubles.
- Failure/timeout drains already-submitted work; a host timeout cannot preempt a
  hung CUDA call/kernel. Use the existing external timeout wrapper for hardware.
- Outcome: proceed with additive host code and CPU tests only. Actual attention
  correctness, repeat-launch reset behavior, coherence, and performance remain
  explicitly hardware-pending until run on a compatible system.
