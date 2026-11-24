# UMA inference on Hopper

Use the VDCores CUDA environment and install the tested upstream revision alongside this repository. The released checkpoint and SigLIP2 encoder download on first use. Run from the VDCores root.

```sh
git clone https://github.com/realquantumcookie/UMA ../UMA
git -C ../UMA checkout b847c1887226cdc4232eb831cb26db83d6895a8d
python -m pip install -e ../UMA
make pyext DAE_COMPUTE_OPS_FILE=app/python/uma/compute_ops.txt
python tests/script/check_row_tasks.py
python -m app.python.uma.check_flow
python -m app.python.uma.verify ../UMA/examples/sample_insertion.npz --uncached --check-latent
python -m app.python.uma.bench_flow ../UMA/examples/sample_insertion.npz --count-launches
```

UMA calls its loaded policy object an *actor*. It owns the checkpoint weights, observation normalization, sampling settings and action conversion. Wrap it once and pass it to the upstream prediction API.

```python
from uma.inference import load_model, predict
from app.python.uma.backend import VDCoresActor

actor = VDCoresActor(load_model(device="cuda"))
result = predict(actor, observation, motion_prompt, seed=0)
# Alternatively: predict(actor, observation, language="put the spatula in the holder", seed=0)
```

The adapter targets the released FP32 flow-matching policy in evaluation mode. The CUDA extension is compiled once. Each prediction prepares a program for its observation.

| Stage | Work |
| --- | --- |
| Prepare inputs | The original CUDA kernels convert RGB-D and compute SigLIP2, PointNet++ and specification features. The caller stream normalizes tokens and samples starting noise. The solve waits for both streams. |
| Describe the solve | Python calls `lower_flow` to allocate GPU workspace, pack spatial and temporal masks, concatenate projection weights and compute timestep conditioning. It emits row tasks for a context prefix and each Euler step. |
| Build and launch | `RowProgram` derives dependencies from tensor reads and writes, encodes operand addresses and TMA descriptors, and uploads memory and compute instructions. A counter initialization and one cooperative `dae2` launch run on the calling stream. |
| Execute on device | The prefix produces each layer's reusable context K/V. The loop re-encodes live rows, executes twelve masked-DiT blocks, decodes velocity and advances the masked state each step. Upstream postprocessing converts the result into actions and future points. |

The wrapped actor also supports upstream's `get_output_and_task_latent(context, tokens, latent=..., use_ema=...)`. It uses the supplied latent or the selected model's learned task tokens, returns that latent with the output, and clamps each velocity component to ±2 before the Euler update. Public `predict` uses the specification encoder's tokens and raw velocity.

The counted dependencies and the loop are device-side. Workspace, packed attention masks and per-observation K/V are private to the prediction. Calling `VDCoresActor(actor, cache_context=False)` recomputes context at every step for comparison. Turning off the decoder's own isolation changes model semantics and automatically disables the cache. Only a leading flow prefix that is both invalid and unpredicted in every batch element is elided, since no other row can read it and its update is the identity. Invalid predicted rows retain their self edge and Euler updates.

`verify` reports first-call and warm end-to-end latency separately, including preprocessing, plan construction and output conversion. It checks every output coordinate against upstream, with absolute tolerances of 1 mm in positions and 0.01 in the unitless action channels. `bench_flow` times task-list preparation and VM instruction assembly from encoded inputs. It then restores identical normalized inputs and compares whole-loop execution, stepwise launches, equivalent cached PyTorch and CUDA graph replay. [Dependency audit and measurements](../../../agents/knowledge/uma/inference.md)
