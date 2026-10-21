# Experiments

This directory contains research and validation work that is intentionally
separate from the normal VDCores package and core GPU runtime.

## Layout

- `scripts/`: experiment entry points, build helpers, and plotting tools.
- `python/dae_experiments/`: experiment-specific workloads, hardware probes,
  and adapters. Shared scheduling and placement APIs remain in `python/dae/`.
- `native/`: standalone experiment runtime code; it is not part of the VDCores
  CUDA extension.
- `tests/`: tests for the experiment code. The opt-in hardware tests remain
  disabled during ordinary CPU test runs.
- `experiments/results/`: raw measurements, reports, fixtures, and generated figures.
- `docs/`: experiment plans, workflows, and implementation notes.

The experiment Python modules are not installed as part of `dae`. Scripts add
`experiments/python/` to `sys.path` explicitly and import them from
`dae_experiments`, so normal package imports do not load experiment code.

## Run a local CPU check

```bash
python experiments/scripts/build_embedded.py
python experiments/scripts/run_embedded_loop.py --backend cpu --lanes 4 \
  --output experiments/results/embedded_loop/local-check.json
```

Run the isolated test suite with:

```bash
python -m pytest -q experiments/tests
```

Some experiment modes require CUDA or a compatible Hopper system. Check each
experiment's workflow documentation before running hardware measurements.
