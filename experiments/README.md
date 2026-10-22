# Experiments

This directory contains research and validation work that is intentionally
separate from the normal VDCores package and core GPU runtime.

## Start here

The research question is: **when a CPU step and a GPU step depend on each
other, can we advance the work more cheaply than having the CPU wait, copy,
and submit the next GPU operation each time?** Correct execution comes first;
a benefit must be measured against the same useful work on a conventional path.

- [System map](docs/SYSTEM_MAP.md): what each component does, where it lives,
  and the difference between a completion signal and moving the actual data.
- [Benchmark plan](docs/BENCHMARK_PLAN.md): the component-first comparisons
  from Anant's discussion with Zhiyuan Guo, with explicit measurement boundaries.
- [Research roadmap](ROADMAP.md): completed work and remaining validation gates.

## Three experiment families, with different evidence

| Family | What runs | Current evidence |
| --- | --- | --- |
| [GH200 handoff](results/cpu_gpu_handoff/2026-09-22-attention-chain.md) | Original VDCores attention, CPU dot, prequeued GPU dot | One recorded fixed chain reduced median response from 3.389 to 2.847 ms; not an isolated intrinsic-atomic measurement |
| [A100 reference studies](results/camera_control/README.md) | Ordinary Torch execution and synthetic camera/control tasks | Reference scheduling/placement data, not execution of the VDCores GPU VM |
| [Original-attention feedback preparation](docs/workflows/vdcores-feedback-preparation.md) | Prepared binding: CPU query -> original Launcher -> CPU output-dependent control -> next query | CPU contract tests pass; real Hopper execution and timings remain pending |

The first family uses a coherent shared counter. The newest binding uses
stream completion and CPU readback instead. Neither should silently stand in
for the other. The next priority is small baselines, not another application
or a larger placement policy. Realistic workload selection remains open while
Zhiyuan investigates candidates.

## Layout

- `scripts/`: experiment entry points, build helpers, and plotting tools.
- `python/dae_experiments/`: experiment-specific workloads, hardware probes,
  and adapters. Shared scheduling and placement APIs remain in `python/dae/`.
- `native/`: standalone experiment runtime code; it is not part of the VDCores
  CUDA extension.
- `tests/`: tests for the experiment code. The opt-in hardware tests remain
  disabled during ordinary CPU test runs.
- `results/`: raw measurements, reports, fixtures, and generated figures.
- `docs/`: experiment plans, workflows, and implementation notes.
- `ROADMAP.md`: branch-specific research checklist, separate from the core README.

## Boundary with the rest of the repository

The original GPU runtime, operators, and model apps stay under `src/`,
`include/`, `python/dae/`, and `app/python/`. Shared host scheduling helpers
(`graph_execution.py`, `heterogeneous.py`, `placement.py`) also remain in
`python/dae/`; their presence does not mean they are part of the GPU VM's
instruction interpreter. Experiment-specific workloads/adapters stay here.

The coherent protocol implementation is the optional `src/torch_handoff.cu`
bridge built by `setup_handoff.py` / `make handoff`; it is not linked into the
default `make pyext` extension. It stays in place as shared implementation,
while its benchmark runners and evidence live here. No normal runtime module
may import `dae_experiments`. Tests check this one-way dependency boundary.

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

Hardware-free planning for the prepared original-attention binding:

```bash
python experiments/scripts/run_vdcores_feedback.py --plan-only
```

This writes a plan, not measurement data. Existing archived source hashes and
historical paths describe the measured revision; reorganizing files does not
revalidate old results against new code. Do not edit raw measurements to make
their provenance look current.
