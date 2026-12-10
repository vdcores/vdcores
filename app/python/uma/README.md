# UMA inference on VDCores

UMA calls the loaded robot policy an *actor*. Its VDCores client accepts camera images, depth, pose and tracked points, plus a motion or language prompt. An external owner launches a persistent grid once on the same GPU. It uses the full grid for observation processing, encoding, flow inference and conversion back to the robot base frame.

Install the tested upstream revision and build the extension from the VDCores root.

```sh
git clone https://github.com/realquantumcookie/UMA ../UMA
git -C ../UMA checkout b847c1887226cdc4232eb831cb26db83d6895a8d
python -m pip install -e ../UMA
make pyext DAE_COMPUTE_OPS_FILE=app/python/uma/compute_ops.txt
```

The default H100 build uses WGMMA. To build the UMA instruction set with warp-level FP16 and TF32 MMA on H100, run `make pyext DAE_ROW_BACKEND=mma`. For the RTX PRO 6000 Blackwell Workstation Edition, cross-build with `make pyext DAE_CUDA_ARCH=120`. Both MMA targets select the UMA operator manifest by default. Each build installs one target into the current Python environment. With the SM120 build installed, `PYTHONPATH=. python tests/script/check_uma_sm120.py` checks the full instruction image, CTA assignment and linked cubin's shared-memory footprint without launching a GPU. It requires the upstream UMA package and CUDA's `cuobjdump` on PATH.

On H100 the UMA owner defaults to one 384-thread block per SM. Two compute warpgroups take distinct tiles of each instruction and share the four VM memory warps. Use `--compute-warpgroups 1` for the original 256-thread layout. With two compute warpgroups, `--memory-warps 1` selects a 288-thread block whose memory warp executes the row program’s descriptor loads, repeat and restart. Both memory layouts use the same ring, instruction image and per-block dependency publication. The SM120 owner uses one compute warpgroup and the four VM memory warps in a 256-thread block on each SM. Use `--sms` to select fewer SMs and `--arena-mib` to size the workspace.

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
for seed in seeds:
    with program.frame() as frame:
        camera.write_into(frame.observation, frame.prompts)
        outputs = frame.submit(seed=seed)
        controller.consume(outputs)
```

This direct loop issues one restart per raw frame. GPU compute instructions prepare the random states, generate Gaussian noise, process the cameras, encode the task, advance the flow solver and convert both outputs. Their dependencies are GPU counters. The owner loads one static compute instruction sequence and its companion memory instructions at startup. The terminal `BarrierThenJumpTo` parks the grid between frames. [Instruction image](worker.py) · [GPU noise instructions](../../../include/task/flow_prepare.cuh)

The sensor and controller in the example are external I/O. Use synchronous adapters or enqueue their CUDA work on the calling stream. For an independent producer queue, publish its completed writes with `frame.publish(producer_stream)`. A controller with its own CUDA stream can lease with `program.frame(consumer_stream=controller_stream)` and enqueue its reads there. Data remains in the slot through the final read. Fill every present observation and tensor-valued prompt field, including the motion prompt's reference RGB and depth. The owner's `--frame-mib` sets the capacity of each slot.

The separate `program.control_loop(capture=..., consume=...)` API is an optional adapter for applications that want CPU callback workers. The direct example runs without that dispatcher.

Prepare a new handle after changing weights, model settings, input shapes, sensor presence or language text. Observation, motion prompt and seed values may change each iteration. The dynamic `policy.frame()` and `predict(..., frame=frame)` API accepts input views allocated with `frame.empty(shape, dtype)` and checks the model on each call. For callers that pass ordinary tensors, `predict` stages the inputs and returns independently owned results.

With an explicit seed the input packet carries that seed with zero base offsets. With `seed=None` the host reserves two ranges from the existing PyTorch generators to preserve their progression. In both modes the packet carries 32 bytes of RNG input. `OP_PREPARE_PHILOX` expands those inputs into the three states for depth, action and flow. `OP_DEPTH_RUNS` draws depth keys and the two `OP_FLOW_NOISE` instructions draw Gaussian values directly in the resident program.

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

For a prepared frame, `warm_ms` times submission through completed GPU output. On the dedicated benchmark owner, `resident_loop_ms` measures slot acquisition, one GPU program execution and slot release on prefilled inputs. Add `--compare-host-cores` to interleave that measurement with the earlier CPU dispatcher (`virtual_core_loop_ms`) and explicit stream adapter (`ring_loop_ms`). Physical capture and actuation are outside these timers. The benchmark reports one-time preparation and fixture loading separately. Add `--stream-completion` to time completed output on the calling CUDA stream for upstream, CUDA Graph and VDCores. By default the populated-input wall samples synchronize the client device. The matched graph uses cuBLAS, FlexAttention and compiled elementwise operations. `--batch-views` additionally batches the upstream SigLIP camera calls. `upstream-cudagraph` captures the released decoder and Euler recurrence. For the second benchmark case, add `--batch 2 --language 'insert the key' --seed 7` to each command and use a separate reference file. Set the OpenMP, MKL and OpenBLAS thread counts to four to reproduce the comparison. [Integrated prediction measurements and stage timings](../../../agents/knowledge/uma/full-gpu-port.md)

Add `--placement-csv FILE` to export every bound instruction, including the repeated Euler steps. Each row gives the first VDCore, participating block count, logical tile count, compute warpgroups per block and tile passes. A tile pass is one grid-stride iteration. Zero-extent instructions have zero tiles and still relay dependencies. The binding-reload flag identifies work executed only when the binding changes.

To measure the resident vision, geometry, decoder and output stages, add `--resident-phases` in a separate benchmark run. Its trace transfers affect wall time. The `resident_executor_wall_ms` interval includes execution of the whole resident program. The `gpu_ms` interval uses the timestamps inside the resident grid.

For decoder-only profiling, run `python -m app.python.uma.profile_solve SAMPLE BACKEND` or `python -m app.python.uma.bench_flow SAMPLE --backend BACKEND --precision scaled_fp16 --repeats 31`. The prepared device interval covers the context prefix and Euler loop. The public benchmark measures from raw observation to both returned tensors. [Prepared-solve measurements](../../../agents/knowledge/uma/inference.md#optimized-resident-comparison-on-h100)
