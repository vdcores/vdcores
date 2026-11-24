# UMA inference on Hopper

Install [upstream UMA](https://github.com/realquantumcookie/UMA/tree/b847c1887226cdc4232eb831cb26db83d6895a8d) and its inference dependencies in the VDCores environment. The released checkpoint and SigLIP2 encoder are downloaded on first use. From the VDCores root:

```sh
make pyext DAE_COMPUTE_OPS_FILE=app/python/uma/compute_ops.txt
python tests/script/check_row_tasks.py
python -m app.python.uma.check_flow
python -m app.python.uma.verify /path/to/UMA/examples/sample_insertion.npz --uncached
```

Use the upstream observation, pose conventions, conditioning, seed and output API:

```python
from uma.inference import load_model, predict
from app.python.uma.backend import VDCoresActor

actor = VDCoresActor(load_model(device="cuda"))
result = predict(actor, observation, motion_prompt, seed=0)
# Alternatively: predict(actor, observation, language="put the spatula in the holder", seed=0)
```

The adapter targets the released FP32 flow-matching policy in evaluation mode. Original GPU kernels handle RGB-D conversion, SigLIP2, PointNet++, specification encoding, normalization and coordinate transforms. A CUDA stream dependency joins context features to the solve. A single cooperative `dae2` launch evaluates the context prefix and the entire recurrent computation, including input projections, twelve masked-DiT blocks, output projections and the masked Euler update at every step.

The counted dependencies and the loop are device-side. Workspace, packed attention masks and per-observation K/V are private to the prediction. Calling `VDCoresActor(actor, cache_context=False)` recomputes context at every step for comparison. Turning off the decoder's own isolation changes model semantics and automatically disables the cache. Only a leading flow prefix that is both invalid and unpredicted in every batch element is elided, since no other row can read it and its update is the identity. Invalid predicted rows retain their self edge and Euler updates.

`verify` reports first-call and warm end-to-end latency separately, including preprocessing, plan construction and output conversion. It checks every output coordinate against upstream, with absolute tolerances of 1 mm in positions and 0.01 in the unitless action channels. See [the inference audit](../../../agents/knowledge/uma/inference.md) for the dependency proof.
