# GH200 validation plan — November 1, 2026

Goal: turn the prepared CPU/GPU experiments into checked hardware evidence, then
explain the complete project in a LaTeX slide deck. Keep the scope small.

1. Use ubuntu@192.222.50.29, ~/vdcores-bench, and the existing GH200 CUDA/PyTorch.
   Copy working source including uncommitted changes, excluding old binaries,
   caches, .git and archived results. Install only missing build dependencies.
2. Rebuild the optional bridge. Run the full chain: two correctness fixtures,
   three trials, 100 warmup pairs and 1,000 measured pairs per trial, alternating
   method order. Save raw samples, median/p95, host-thread CPU time, environment
   and source hashes. This checks the simplified implementation too.
3. Run the prepared notification and continuation experiments with those same
   counts. Preserve their distinct timing boundaries; do not add their medians
   to claim an exact decomposition of the full chain.
4. Build the actual VDCores runtime with only the operators needed by split
   attention. Validate repeated attention with changing queries using the app's
   reference. Run the conventional feedback baseline (three trials, 10 warmup
   iterations and 100 measured iterations) if correctness passes. Save reference
   errors, raw samples, environment, source hashes and exact reproduction steps.
   Fix small build/runner issues as needed. A numerical failure is a finding;
   do not relax the reference tolerance to obtain a passing result.
5. Independently review Sol's code changes and raw results. Check numerical
   correctness, timing definitions, trial consistency, source provenance and
   idle-host context. Report limitations or regression directly.
6. Produce and visually inspect a self-contained LaTeX/PDF slide deck explaining
   original VDCores, the embedded extension, component boundaries, payload versus
   notification, historical evidence, the cleanup, current experiments/results,
   what is unproven and the next decisions.

Deliverables: working source, new result directories, a short reviewed report,
this plan, editable LaTeX and a compiled PDF deck. No group messages, scheduler,
placement policy, new application framework or toolkit upgrade unless a concrete
build failure demonstrates the need. Sol performs implementation/hardware work;
the parent agent reviews evidence and produces the deck.

## Execution status

Steps 1–4 completed on November 1: all three bridge experiments passed, and
actual attention feedback passed the existing numerical checks. Independent
review of raw samples and source archives passed; see GH200_RESULTS_REVIEW.md.
The LaTeX deck is the final explanation of this evidence and its limits.
