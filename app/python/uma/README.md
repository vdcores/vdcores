# UMA inference on Hopper

UMA calls its policy object an *actor*. The client owns the loaded policy, upstream input conversion, SigLIP2, PointNet++, normalization and output conversion. A separate owner process starts the VDCores grid and installs its static instruction image once. Both processes use the same physical GPU.

Install the tested upstream revision and build the extension from the VDCores root.

```sh
git clone https://github.com/realquantumcookie/UMA ../UMA
git -C ../UMA checkout b847c1887226cdc4232eb831cb26db83d6895a8d
python -m pip install -e ../UMA
make pyext DAE_COMPUTE_OPS_FILE=app/python/uma/compute_ops.txt
```

Start the owner in its own terminal, or under the job supervisor that owns the GPU allocation. Wait for `READY`. The default image has the released model's six decoder pairs. Use `--sms` to set the grid size and `--arena-mib` to size its GPU workspace.

```sh
python -m app.python.uma.worker
```

In the inference process, attach the policy and use UMA's usual API. The released checkpoint and SigLIP2 weights download on first use. Set the same `VDCORES_SOCKET` in both processes to choose a different Unix socket.

```python
from uma.inference import load_model, predict
from app.python.uma.backend import VDCoresActor

policy = VDCoresActor(load_model(device="cuda"))
result = predict(policy, observation, motion_prompt, seed=0)
```

Each prediction stages fresh masks, context, model operands and initial action and flow into a CUDA IPC workspace. The client signals one restart. The resident prefix computes isolated context K/V once per layer, then the same instruction body advances all flow steps. A single memory instruction, `BarrierThenJumpTo`, drains the prior execution, publishes completion and waits for a new generation. The client retrieves the result before releasing the workspace. Stopping the owner while parked retires the grid.

The client caches the most recent shape binding and its CUDA operand-preparation graph. A different batch size, flow-row extent, cache mode, timestep setup or decoder rebinds data to the same instruction image. The task-latent API uses the supplied or learned latent and clips velocity to ±2. Public `predict` uses the specification encoder and raw velocity. Both support fresh observations and noise at each execution.

## Verification and timing

Run these commands sequentially. `check_resident.py` starts its own small test owner. The prediction and prepared-solve checks attach to the six-pair owner described above. `check_flow` uses a synthetic two-pair decoder and an owner started with `--layers 2`.

```sh
python tests/script/check_resident.py
python -m app.python.uma.verify ../UMA/examples/sample_insertion.npz --uncached --check-latent --check-refresh
python -m app.python.uma.bench_flow ../UMA/examples/sample_insertion.npz --count-launches
```

For the three-way comparison, run the upstream and graph controls on an idle GPU. Start the owner for the VDCores measurement. Each command runs the full public predictor and reports the first prediction, warm wall-clock samples and separately instrumented phases.

```sh
python -m app.python.uma.bench_prediction ../UMA/examples/sample_insertion.npz upstream --save /tmp/uma-reference.npz
python -m app.python.uma.bench_prediction ../UMA/examples/sample_insertion.npz upstream-cudagraph --reference /tmp/uma-reference.npz
python -m app.python.uma.bench_prediction ../UMA/examples/sample_insertion.npz cudagraph --reference /tmp/uma-reference.npz
python -m app.python.uma.bench_prediction ../UMA/examples/sample_insertion.npz vdcores --reference /tmp/uma-reference.npz
```

The `upstream-cudagraph` control captures the released decoder and Euler recurrence. The `cudagraph` control replays the same cached model computation as VDCores using cuBLAS, FlexAttention and compiled elementwise operations. All three optimized clients capture the upstream image conversion and context encoder and supply fresh images, masks and RNG draws at each call. Coordinates are checked to 1 mm per component and rotation-6D and gripper channels to 0.01. [Dependency audit and measurements](../../../agents/knowledge/uma/inference.md)

For operator attribution, run `python -m app.python.uma.profile_solve SAMPLE BACKEND`, where `BACKEND` is `upstream`, `vdcores` or `cudagraph`. The upstream and graph controls use CUPTI. The resident path records per-CTA task timestamps. The published primary comparison uses `--repeats 21` and sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 4. The benchmark also accepts `--batch`, `--language`, `--no-wrist` and `--seed`.
