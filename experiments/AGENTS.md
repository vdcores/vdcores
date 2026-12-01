# CPU/GPU benchmarking

Read the root AGENTS.md and this directory's README.md.

- Keep the scope to the counter bridge and small matched CPU/GPU baselines.
- Do not add general schedulers, placement policies, or application demos before
  the basic comparison justifies them.
- Keep notification, payload transfer, and launch costs distinct.
- Preserve historical results and their source revisions. Old A100 studies
  measure Torch execution, not the VDCores GPU runtime.
- Use `python -m pytest -q experiments/tests` for the retained CPU wiring tests.
  Do not run GPU/remote workloads to verify a local cleanup.
