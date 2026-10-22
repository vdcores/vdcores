# Experiment boundary

Read the root AGENTS.md first. Keep runners, reference workloads, standalone
prototypes, experiment-only tests, results, and research roadmaps here.
Shared Python scheduling helpers remain in python/dae; the original GPU runtime,
operators, Launcher, and model apps retain their locations and build behavior.
The optional coherent bridge is shared protocol implementation, not a reason
to import experiment workloads into the normal package.

- Read docs/SYSTEM_MAP.md and docs/BENCHMARK_PLAN.md before adding benchmarks.
- Establish matched component baselines before adding more runtime features.
- Keep custom versus conventional execution, notification versus payload access,
  and host-device versus GPU-local data movement explicit.
- No fake performance data from CPU mocks or plan-only runs. Preserve archived
  raw measurements and their original hashes; use new directories for new runs.
- No GPU/remote runs just to verify documentation or organization. Hardware
  correctness and performance require separately authorized compatible hardware.
- Keep dependency direction one-way: experiment code may use dae, never reverse.
- Run python -m pytest -q experiments/tests for CPU regression coverage. Hardware
  cases remain explicitly gated. Record actual pass/skip counts and no-run limits.
