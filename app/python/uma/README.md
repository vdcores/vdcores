# UMA inference on Hopper

UMA calls the loaded robot policy an *actor*. Its VDCores client accepts camera images, depth, pose and tracked points, plus a motion or language prompt. An external owner launches a persistent grid once on the same GPU. It uses the full grid for observation processing, encoding, flow inference and conversion back to the robot base frame.

Install the tested upstream revision and build the extension from the VDCores root.

```sh
git clone https://github.com/realquantumcookie/UMA ../UMA
git -C ../UMA checkout b847c1887226cdc4232eb831cb26db83d6895a8d
python -m pip install -e ../UMA
make pyext DAE_COMPUTE_OPS_FILE=app/python/uma/compute_ops.txt
```

Start the owner in its own terminal, or under the job supervisor that owns the GPU allocation. Wait for `READY`. The default image has the released model's six decoder pairs. The default row image uses two resident CTAs per H100 SM. Use `--sms` to set the total CTA count and `--arena-mib` to size its GPU workspace.

```sh
python -m app.python.uma.worker
```

In the inference process, attach the loaded policy and pass the raw observation to its method. The released checkpoint and SigLIP2 weights download on first use. Set `VDCORES_ENDPOINT` in both processes to choose a different discovery path for the shared command ring. The worker also accepts `--endpoint`. The older `VDCORES_SOCKET` environment variable is an alias for the path.

```python
from uma.inference import load_model
from app.python.uma.backend import VDCoresActor

policy = VDCoresActor(load_model(device="cuda"))
result = policy.predict(observation, motion_prompt, seed=0)
```

For a control loop with a fixed model and sensor layout, call `policy.prepare` once. It binds the model and creates observation, prompt and output views for each of eight GPU ring slots. Capture directly into these views. Each submission signals one complete prediction on the existing grid.

```python
program = policy.prepare(example_observation, **example_prompt)
with program.control_loop(capture=camera.write_into, consume=controller.consume) as loop:
    for seed in seeds:
        loop.submit(seed=seed).result()
```

The loop installs three persistent host virtual cores. The capture core calls `camera.write_into(observation, prompts)` with the leased input tensors. The publisher acquires capture completion, packs operands and signals the external GPU grid. The controller acquires that slot's GPU completion and calls `controller.consume(outputs)` with `actions` and `future_points`. The returned future resolves with the controller's return value after its device reads finish and the slot is released. Keep a copy inside the controller if you need the tensors later.

You can submit up to eight frames before waiting for their futures. The next submission waits for a free slot. Closing the loop drains accepted frames. A callback exception is delivered through the corresponding future. A failed capture skips prediction and a failed prediction skips consumption.

Camera and controller callbacks may do synchronous I/O or enqueue CUDA work on the current execution stream that the runtime supplies inside the callback. An adapter using an independent device or SDK queue must complete its transfer or join that stream before returning. Fill all present observation and tensor-valued prompt fields, including the reference RGB and depth of a motion prompt. The lower-level `program.frame(consumer_stream=...)` and `frame.publish(producer_stream)` interface remains available for existing adapters. The owner's `--frame-mib` sets each slot's capacity.

Prepare a new handle after changing weights, model settings, input shapes, sensor presence or language text. Observation, motion prompt and seed values may change each iteration. The dynamic `policy.frame()` and `predict(..., frame=frame)` API accepts input views allocated with `frame.empty(shape, dtype)` and checks the model on each call. For callers that pass ordinary tensors, `predict` stages the inputs and returns independently owned results.

The host reserves RNG offsets and sends 96 bytes of Philox state in the operand packet. The grid builds noise, image and geometric features, task tokens, attention masks and per-layer context K/V. It advances all ten Euler steps and converts the results into the robot base frame. Sharded device counters release dependent operations. One terminal `BarrierThenJumpTo` publishes the completed generation and parks the grid for the next restart.

The owner keeps one instruction image for both motion and language. The client binds weights and descriptors when the shape, prompt or model changes. New text is tokenized on the CPU. The owner runs the text transformer on the first execution of that binding and reuses its result on subsequent executions. Switching clients reloads the binding and recomputes its cached text.

The integrated path covers the released SigLIP2 policy with CUDA uint8 RGB and FP32 observation fields. The upstream function `uma.inference.predict(policy, ...)` remains available for clients using upstream preprocessing and its camera-frame flow contract. Other encoder or input formats can also use the compatibility path. The task-latent API accepts a supplied or learned latent and clips velocity to ±2.

The released 384-channel inference decoder uses scaled FP16 internal panels for the transformer projections and attention, with FP32 accumulation, softmax, residuals and Euler state. Token encoder and decoder projections use the FP32/TF32 path. The binding checks weight, normalization and projected activation bounds across all timesteps before selecting scaled operands. Unsupported shapes and out-of-range parameters use the FP32/TF32 path. Select it explicitly with `FlowExecutor(precision="tf32")`. Both VDCores and the matched CUDA Graph expose these settings.

## Verification and timing

Run these commands sequentially. `check_resident.py` starts its own small test owner. The prediction and prepared-solve checks attach to the six-pair owner described above. `check_flow` uses a synthetic two-pair decoder and an owner started with `--layers 2`.

```sh
python tests/script/check_resident.py
python -m app.python.uma.verify ../UMA/examples/sample_insertion.npz --uncached --check-latent --check-refresh --check-missing-sensors --rng-cases 32
python -m app.python.uma.verify ../UMA/examples/sample_insertion.npz --check-frames
python -m app.python.uma.bench_flow ../UMA/examples/sample_insertion.npz --count-launches
```

Use `--check-frame-upstream` to check changed scenes and strided crops against upstream, including the batch-one motion crop at seed 6. The frame checks also compare the dynamic and prepared ring paths with staged VDCores output bit for bit, across slot wrap and shape changes.

For the three-way comparison, run the upstream and graph controls on an idle GPU. Start the owner for the VDCores measurement. Each command runs the full public predictor and reports the first prediction, warm wall-clock samples and separately instrumented phases.

```sh
python -m app.python.uma.bench_prediction ../UMA/examples/sample_insertion.npz upstream --repeats 21 --save /tmp/uma-reference.npz
python -m app.python.uma.bench_prediction ../UMA/examples/sample_insertion.npz cudagraph --repeats 21 --reference /tmp/uma-reference.npz
python -m app.python.uma.bench_prediction ../UMA/examples/sample_insertion.npz cudagraph --batch-views --repeats 21 --reference /tmp/uma-reference.npz
python -m app.python.uma.bench_prediction ../UMA/examples/sample_insertion.npz vdcores --repeats 21 --reference /tmp/uma-reference.npz
python -m app.python.uma.bench_prediction ../UMA/examples/sample_insertion.npz vdcores --resident-frame --repeats 21 --reference /tmp/uma-reference.npz
python -m app.python.uma.bench_prediction ../UMA/examples/sample_insertion.npz vdcores --prepared-frame --repeats 21 --reference /tmp/uma-reference.npz
```

For a prepared frame, `warm_ms` times submission through completed GPU output. On the dedicated benchmark owner, `virtual_core_loop_ms` times slot acquisition, host instruction dispatch, GPU execution and controller retirement through completion of the future. The timer for `ring_loop_ms` uses the milestone's explicit producer and consumer streams. These two measurements alternate on the same populated slots and exclude physical capture and controller work. The benchmark reports one-time preparation and fixture loading separately. Add `--stream-completion` to time completed output on the calling CUDA stream for upstream, CUDA Graph and VDCores. By default the populated-input wall samples synchronize the client device. The matched graph uses cuBLAS, FlexAttention and compiled elementwise operations. `--batch-views` additionally batches the upstream SigLIP camera calls. `upstream-cudagraph` captures the released decoder and Euler recurrence. For the second benchmark case, add `--batch 2 --language 'insert the key' --seed 7` to each command and use a separate reference file. Set the OpenMP, MKL and OpenBLAS thread counts to four to reproduce the comparison. [Integrated prediction measurements and stage timings](../../../agents/knowledge/uma/full-gpu-port.md)

To measure the resident vision, geometry, decoder and output stages, add `--resident-phases` in a separate benchmark run. Its trace transfers affect wall time. The `resident_executor_wall_ms` interval includes execution of the whole resident program. The `gpu_ms` interval uses the timestamps inside the resident grid.

For decoder-only profiling, run `python -m app.python.uma.profile_solve SAMPLE BACKEND` or `python -m app.python.uma.bench_flow SAMPLE --backend BACKEND --precision scaled_fp16 --repeats 31`. The prepared device interval covers the context prefix and Euler loop. The public benchmark measures from raw observation to both returned tensors. [Prepared-solve measurements](../../../agents/knowledge/uma/inference.md#optimized-resident-comparison-on-h100)
