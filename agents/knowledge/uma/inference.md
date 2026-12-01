# UMA inference on VDCores

The current raw-observation implementation moves the complete released policy into one owner generation. The current owner assigns blocks per instruction and overlaps camera and geometry. The decoder and earlier integration measurements below describe the preceding implementation. [Integrated path, timings and source map](full-gpu-port.md)


Source revision [b847c188](https://github.com/realquantumcookie/UMA/tree/b847c1887226cdc4232eb831cb26db83d6895a8d). The target is the public `uma.inference.predict` path with the released configuration.

- `predict → predict_executable_action → get_output_with_nets` selects the requested weights, converts images, normalizes, samples initial noise, and runs the scene/wrist/specification encoder once. SigLIP2 patch features feed PointNet++ fusion. The original camera transforms, RNG, sampling order and postprocessing belong at the boundary. The separate task-latent API clamps velocity to ±2. The public predictor uses the raw velocity.
- Ten steps start at 0.001 with dt = 0.1. Only prediction-mask positions take an Euler update, including predicted positions whose validity is false. The decoder clamps its timestep embedding input. The actor advances the scalar stopping condition in Python precision and the embedding clock in FP32.
- Each step re-encodes action and flow using the evolving data, fixed anchor and absolute-time embedding, and the predicted or learned known-time embedding. Decoder rows are CLS, time-major flows, action, then context. At 24 tracked points there are 27 × (1 + 24 + 1) = 702 decoder rows before pruning, plus 128 scene, 196 wrist and 16 spec rows. Each pair first mixes times at the same keypoint (temporal attention), then keypoints at the same time (spatial attention). Six pairs give 120 blocks per prediction. Upstream rebuilds both logical masks at each of the ten steps. Width is 384 with twelve 32-channel heads. Each block uses affine LayerNorm, biased Q/K/V and output projections, masked AdaLN and gated residuals around attention and the GELU MLP.
- For either axis a key is legal when it is valid and its axis ID matches the query or is the wildcard (-1000), subject to the isolation rule. Every query also admits its own key regardless of validity. CLS and action keys have the wildcard keypoint ID, so they participate across keypoints. Scene, wrist and specification keys carry the wildcard time ID, so live queries can read them at every time. A pure axis reshape or a decode-attention prefix length loses edges.
- Context prediction bits are false. With isolation enabled, context queries read only context. Inductively, their input, learned modulation, projections, attention and residuals at each layer are independent of the flow step. Cache that layer's context K/V for this observation. With isolation disabled, later context states depend on live keys. Validity, IDs, self edges, topology, anchors, and both timestep-conditioning tables can be prepared ahead of the recurrence. A fixed raw history or CLS row can acquire changing features after attention.
- VDCores' existing decode attention supports grouped BF16 64/128-channel heads and a final prefix mask. The released UMA model needs 32-channel, arbitrary per-query legal keys. Its FP32 biased projections, centered LayerNorm and GELU also differ from Llama's BF16 GEMV/RMSNorm/SwiGLU. A reusable row projection, query-masked attention, row normalization/modulation and masked row arithmetic are sufficient. Loop-carried state is only the updated action and flow. No intermediate result requires CPU inspection.

## Resident execution

The UMA policy is called an actor in the upstream API. The inference process owns that policy and calls its public predictor. A separate owner prepares the static instruction image on startup, launches one cooperative grid, and waits for every CTA to park before accepting a client. The six-pair image contains a reusable context prefix and a counted flow body. The memory VM streams 160-byte operand descriptors. One terminal `BarrierThenJumpTo` drains outstanding operations, publishes the completed generation and waits for the next signal. Shutdown releases the parked grid. [Owner and client](../../../python/dae/resident.py) · [Static image](../../../app/python/uma/worker.py)

A client binds the decoder, shapes and step configuration once and refreshes observation-dependent tensors on every call. A lease protects the CUDA IPC workspace through result retrieval. A new batch, cache mode, shape or model can bind to the same owner. The client stages tensor-map addresses in the owner's address space. Device-scope counted dependencies enforce read-after-write, write-after-read and write-after-write ordering between row tasks. [Solve binding](../../../app/python/uma/execution.py) · [Schedule](../../../app/python/uma/flow.py) · [Row operators](../../../include/task/row_tasks.cuh)

The same program serves the actor's `get_output_and_task_latent` entry point. This path supplies all-valid learned or caller-provided specification tokens and clamps the flow and action velocities to ±2 before scaling by dt. The generic masked AXPY descriptor accepts optional bounds on its value operand. The recorded sample passed for both the learned non-EMA latent and a supplied motion latent with EMA, with identical returned latents and at most 0.37 mm component error across the full action and flow tensors.

### Frontend and resident handoff

Image conversion replays in the inference process. The caller stream normalizes action and flow tokens and draws their initial noise. The encoder stream waits for conversion and reads the converted observation from the same GPU buffers. The caller stream waits for the encoder before preparing solve operands from the encoded features, token IDs, masks and noisy state. Within the client these dependencies use CUDA stream ordering. [Frontend scheduling](../../../app/python/uma/backend.py#L75)

The producer reserves the shared workspace using an atomic counter, writes the frame operand packet, and publishes an epoch directly to the resident gate on its CUDA stream. At the terminal gate, the last CTA publishes one completion epoch. A declared consumer stream waits on that word and reads the output in the frame. The independent owner supervises mapping and kernel lifetime. The consumer releases its data slot after its last read. [Host ring](../../../python/dae/host_ring.py) · [Client protocol](../../../python/dae/resident.py) · [Restart gate](../../../include/dae/dae2.cuh)


For the released motion sample, image conversion runs SigLIP2 on the camera images and samples the depth-derived point cloud. `UMAContextEncoder.forward` then fuses scene geometry and patch features through PointNet++, projects wrist patches, and encodes the task specification. Its 128 scene, 196 wrist and 16 specification tokens condition all ten decoder steps. [Image conversion](https://github.com/realquantumcookie/UMA/blob/b847c1887226cdc4232eb831cb26db83d6895a8d/uma/policy/input_output.py#L1685) · [Context encoder](https://github.com/realquantumcookie/UMA/blob/b847c1887226cdc4232eb831cb26db83d6895a8d/uma/policy/masked_policy.py#L377)

A batch-one H100 control used one warmed matched-graph client and measured it before, during and after a second process parked the resident grid. Median frontend wall times over 21 calls were 9.20 / 19.83 / 9.19 ms. In separate 21-call CUDA-event measurements, conversion with its input copies took 4.50 / 9.11 / 4.50 ms and the context encoder replay took 3.55 / 5.84 / 3.54 ms. The owner served zero executions. The stream intervals can overlap and include GPU scheduling delays.

The integrated public benchmark covers these encoder and output stages inside the resident kernel and compares both camera-view graph configurations. [Measurements](full-gpu-port.md)

## Optimized resident comparison on H100

Resident VDCores reduced the prepared ten-step device solve by **21.0% at batch one** and **26.1% at batch two** against the fastest accuracy-checked CUDA Graph. The matched graph completed the full public prediction sooner in both cases. Its encoder and host-observed solve boundary account for most of that difference.

The primary measurements ran sequentially in fresh processes on one NVIDIA H100 80 GB HBM3 with 132 SMs, PyTorch 2.14.1+cu130, four OpenMP/MKL/OpenBLAS threads and warm on-disk caches. Both cases used the recorded insertion observation, released EMA checkpoint `9cc9b51d`, SigLIP2 revision `75de2d55` and ten Euler steps. B=1 used the motion prompt and seed 0. B=2 repeated the observation with the language prompt “insert the key” and seed 7. The owner stopped before the graph and eager controls ran. [Public predictor benchmark](../../../app/python/uma/bench_prediction.py) · [Prepared-solve benchmark](../../../app/python/uma/bench_flow.py)

| Prepared solve, ms | B=1 device median (p10–p90) | B=2 device median (p10–p90) | Host wall time, B=1 / B=2 |
| --- | ---: | ---: | ---: |
| VDCores, TF32 | 12.394 (12.38–12.40) | 14.447 (14.44–14.46) | 20.94 / 23.04 |
| VDCores, scaled FP16 | 7.315 (7.31–7.32) | 9.171 (9.17–9.18) | 15.73 / 17.64 |
| CUDA Graph, TF32 | 11.296 (11.28–11.31) | 17.260 (17.25–17.27) | 13.20 / 19.33 |
| CUDA Graph, scaled FP16 | 9.263 (9.26–9.28) | 12.412 (12.40–12.43) | 11.13 / 14.48 |

Each prepared run took four warmups, 31 synchronized host measurements and 31 device measurements. Each invocation restores the same encoded observation and initial noise. The GPU interval covers the context prefix and all ten steps. VDCores uses the first CTA’s restart timestamp through the last compute completion. Graph replay uses CUDA events. Host timing includes refreshing inputs, preparing operands and returning results. The matched graph uses the same mask topology, context reuse and conditioning, with query rows grouped by axis, 64-row FlexAttention blocks, cuBLAS and compiled row operations.

| Public predictor, ms (B=1 / B=2) | Warm wall | Warm p10–p90 | Inputs and EMA | Images, noise and encoder | Host solve boundary | Device solve | Output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Released upstream | 331.65 / 338.43 | 318.99–344.20 / 314.63–364.22 | 1.72 / 1.81 | 31.81 / 32.44 | 294.83 / 296.86 | — | 2.07 / 2.15 |
| Released decoder graph | 44.23 / 58.71 | 43.74–50.63 / 57.80–68.94 | 1.71 / 1.80 | 9.30 / 11.10 | 30.95 / 43.87 | 30.78 / 43.68 | 2.09 / 2.13 |
| Matched graph, TF32 | 26.64 / 35.56 | 26.42–34.34 / 35.12–36.67 | 1.63 / 1.79 | 9.36 / 11.13 | 14.02 / 20.36 | 12.03 / 18.02 | 1.92 / 2.28 |
| Matched graph, scaled FP16 | 25.05 / 30.93 | 24.75–32.69 / 30.15–38.89 | 1.57 / 1.53 | 9.37 / 10.74 | 12.05 / 15.36 | 10.03 / 13.19 | 1.82 / 1.94 |
| Resident VDCores, scaled FP16 | 36.13 / 42.06 | 35.95–49.18 / 39.52–45.83 | 2.50 / 2.51 | 19.83 / 21.52 | 15.96 / 17.83 | 7.35 / 9.24 | 4.99 / 5.00 |

Warm wall times use eleven calls after the first prediction. The synchronized phases use eleven additional calls and have different overlap. Public and prepared benchmarks generate their seeded inputs through separate entry points. The released-decoder graph replays the original ten upstream forwards and Euler updates. Its public outputs matched upstream exactly in both cases. Upstream eager’s host solve boundary includes Python submissions and GPU scheduling gaps. Its separate CUPTI activity sum appears below.

On the resident public path, operand refresh measured **1.94 / 1.93 ms**, staging into the shared workspace **0.033 / 0.042 ms**, signal through acknowledgment **7.66 / 9.52 ms** and result retrieval **0.008 / 0.008 ms**. The signal interval includes the device solve. The matched graph’s input refresh measured 0.98 / 1.06 ms. The resident frontend and output also run in the inference process while a separate CUDA context owns the grid. The parked-owner control in the historical comparison below measured the cost of that arrangement on this host.

| First use, seconds (B=1 / B=2) | Model and sample load | First prediction after load | Solve binding inside first prediction |
| --- | ---: | ---: | ---: |
| Released upstream | 2.25 / 2.16 | 5.15 / 4.98 | — |
| Released decoder graph | 2.13 / 2.25 | 5.57 / 5.72 | 1.95 / 2.00 |
| Matched graph, TF32 | 2.21 / 2.41 | 7.74 / 8.10 | 3.74 / 4.41 |
| Matched graph, scaled FP16 | 2.82 / 2.40 | 8.23 / 9.85 | 4.62 / 6.00 |
| Resident VDCores, scaled FP16 | 5.96 / 5.82 | 4.57 / 4.27 | 0.12 / 0.15 |

Owner initialization from listener creation to a parked cooperative grid took 948 ms. One owner launch served 318 restarts across both batch sizes, both precisions and the profiling clients. A separate public TF32 validation on a second H100 measured 41.54 / 47.40 ms wall time and 12.33 / 14.39 ms device time. All TF32 and scaled public controls passed the upstream output checks.

### Operator profile and optimization

| Attribution, ms (B=1 / B=2) | Released CUDA activities | Resident critical time | Matched graph CUDA activities |
| --- | ---: | ---: | ---: |
| Attention | 7.10 / 12.60 | 1.58 / 2.22 | 4.39 / 5.78 |
| Projections and GEMV | 9.34 / 10.22 | 4.86 / 5.84 | 2.84 / 3.52 |
| LayerNorm and fused row work | 1.00 / 1.56 | 0.87 / 1.15 | 0.80 / 0.95 |
| Other | 12.52 / 18.04 | 0.09 / 0.10 | 1.53 / 2.73 |
| Total attributed | 29.98 / 42.43 | 7.40 / 9.30 | 9.56 / 12.97 |
| Device activities or resident row tasks | 6280 / 6420 | 1039 / 1039 | 1755 / 1825 |

CUPTI sums the durations of named CUDA activities. Resident attribution assigns the increase in the latest CTA completion timestamp to each row task and includes dependency waits. VDCores fuses GELU and gated residuals with projections. The batch-one profiles used the primary H100. The batch-two eager and matched-graph profiles used a separate allocated H100 of the same model. Profiles run separately from latency sampling. [Operator profiler](../../../app/python/uma/profile_solve.py)

The previous resident image took 19.24 / 30.19 ms. Profiling led to grouped tensor-map loads, packed activation and weight panels, register-source attention, and fused projection stores. The row image used for these decoder measurements ran two CTAs per SM, loaded 24 descriptors per transfer, and spread completion counts over 16 shards. When the required CTAs fit concurrently, two CTAs divide a head’s key panels and combine FP32 online-softmax partials. Scaled FP16 panels retain FP32 accumulation, normalization, residuals and Euler state. The binding checks the decoder’s range before selecting scaled operands. Both backends expose the TF32 control for comparison at FP32 operand storage.

During tuning, sorting rows and changing FlexAttention’s block size reduced the batch-one TF32 graph from 14.08 to 11.30 ms. For the resident kernel, a per-CTA trace of the original scaled MLP expansion attributed 7.39 µs to its output epilogue, 1.95 µs to acquiring operands and 1.79 µs to the remaining matrix work. The optimized one-partition implementation measured 7.67 / 9.45 ms. Splitting eligible attention heads, increasing descriptor packing and reducing the grouped projection code size produced the final timings above. These tuning runs used separate H100 allocations. The primary table compares the final configurations on the same board.

### Accuracy and restart verification

Against the released predictor, maximum future-point component errors were 0.729 mm for motion and 0.150 mm for batch-two language. With the wrist omitted, the maximum was 0.729 mm. Action position and future points were checked to 1 mm per component, and rotation-6D and gripper channels to 0.01. Cached and uncached context, refreshed inputs on one binding, learned and supplied latents, and weight changes passed. CUPTI recorded zero client DAE2 launches and one owner generation advance for one solve. Compute Sanitizer memcheck reported zero errors for 17 restarts, including alternating bindings and packed-projection bounds. A second memcheck run exercised both halves of attention with empty, one-panel, dense and partial masks across five consecutive restarts. [Model validation](../../../app/python/uma/verify.py) · [Resident regression](../../../tests/script/check_resident.py)

## Historical resident comparison at `79f57a39`

The released checkpoint was EMA revision `9cc9b51d` and SigLIP2 was revision `75de2d55`. [UMA checkpoint](https://huggingface.co/quantumcookie/UMA/tree/9cc9b51d03228d27ed3af9e1cfac45461e2c1881)

The primary experiment used one H100 80 GB HBM3 with 132 SMs, CUDA 13.0 and PyTorch 2.14.1+cu130. Four fresh clients ran sequentially on the same GPU allocation. Each called the public predictor on the recorded insertion motion prompt, batch 1, seed 0, with the released EMA weights. All clients used four OpenMP, MKL and OpenBLAS threads. Weights and compiler caches were already on disk. The VDCores run had its own owner process. The other three ran on an idle GPU. [Benchmark](../../../app/python/uma/bench_prediction.py) · [Reproduction commands](../../../app/python/uma/README.md)

| Median latency in ms | Released upstream | Resident VDCores | Released decoder in CUDA Graph | Matched CUDA Graph |
| --- | ---: | ---: | ---: | ---: |
| Full warm prediction, 21 calls | 315.83 | 49.28 | 44.12 | 30.58 |
| Warm p10–p90, 21 calls | 306.65–332.85 | 49.11–49.40 | 43.66–54.71 | 28.61–75.26 |
| Public inputs and EMA selection | 1.74 | 2.52 | 1.54 | 1.52 |
| Image conversion, noise and context encoding | 30.97 | 19.79 | 9.21 | 9.18 |
| Normalized solve, host-observed boundary | 283.01 | 29.28 | 30.95 | 16.04 |
| Output conversion | 2.09 | 5.00 | 1.85 | 1.87 |
| Device interval for the solve | — | 19.24 | 30.78 | 14.69 |
| Model and sample load | 2,173 | 5,800 | 2,668 | 2,367 |
| First prediction after load | 4,886 | 4,352 | 5,310 | 7,261 |
| First solve binding, included in first prediction | — | 106 | 1,702 | 3,395 |

The released-graph control replays the original decoder forwards and ten masked Euler updates. Its outputs matched upstream exactly on this sample. The matched graph uses the same logical row pruning, per-observation context cache and precomputed modulation as VDCores, with cuBLAS projections and FlexAttention. All three optimized clients replay the upstream image conversion and context encoder with fresh inputs. The uninstrumented warm times and the synchronized phase medians come from separate passes. Synchronizing at the phase boundaries adds work and changes overlap, so the rows do not sum to the warm wall time.

The VDCores owner took 316 ms from listener creation to a parked grid after building the opcode sequence. One cooperative launch served 43 predictions, including first call, 21 warm calls and 21 phase-timing calls. The owner loaded a 79-task prefix and a 96-task body whose descriptors change by flow step. The resident device interval starts when the first CTA resumes and ends when the last compute group finishes. Median host signal through all acknowledgments was 19.93 ms. Client CUDA events measured 3.14 ms refreshing operands, 0.65 ms staging the IPC workspace and 0.009 ms retrieving outputs. The host solve boundary also includes the shape check, stream synchronization, socket handoff and result handling.

VDCores was 6.41× faster than released upstream end to end. It took 5.17 ms longer than the released-graph control end to end, while completing the device solve 11.54 ms sooner. The matched graph led VDCores by 18.70 ms end to end and by 4.55 ms on the device solve. A separate control ran the matched graph while an unused VDCores owner stayed parked on the GPU. Warm wall time rose from 30.58 to 57.85 ms, the full image conversion, noise and context encoding phase from 9.18 to 19.82 ms and graph solve time from 14.69 to 31.94 ms. The VDCores client measured 19.79 ms for that same phase. This isolates the cost of keeping a second GPU context active on this host. NVIDIA documents time-slicing across CUDA contexts without MPS. [NVIDIA MPS architecture](https://docs.nvidia.com/deploy/mps/latest/architecture.html)

### Operator attribution and optimization trials

| Operator family | Released upstream device activities, ms | Resident critical time, ms | Matched graph device activities, ms |
| --- | ---: | ---: | ---: |
| Attention | 7.11 | 5.50 | 7.60 |
| Dense projections and GEMV | 9.41 | 12.85 | 4.78 |
| LayerNorm and associated row work | 1.01 | 1.01 | 0.77 |
| Other work | 12.52 | 0.08 | 1.29 |
| Total attributed | 30.05 | 19.45 | 14.43 |

CUPTI counted 6,280 device activities for the released solve and 1,623 for the matched graph. Accumulated activity omits time between submissions. The VM executed 1,039 row tasks inside its existing grid. Its row trace assigns elapsed time to the increase in the latest CTA finish time, including dependency stalls. A fused residual or GELU contributes to the projection row on VDCores. These accounting methods support locating bottlenecks and do not measure identical isolated operations. The largest resident projection groups were QKV at 4.01 ms, MLP expansion at 3.10 ms, MLP contraction at 3.05 ms and attention output projection at 1.45 ms. [Profiling entry point](../../../app/python/uma/profile_solve.py)

| Resident milestone | B=1 device solve, ms |
| --- | ---: |
| First correct external restart, uninstrumented | 74.18 |
| Warpgroup QK and PV with FP32 online softmax, traced | 31.83 |
| Head-major packed QKV and double-buffered attention loads, traced | 30.39 |
| Fused gated projections and small-output heads, uninstrumented | 25.17 |
| Narrow projection tiles and vectorized 384-channel LayerNorm, traced | 21.48 |
| Active-CTA completion and vectorized projection outputs, traced | 19.91 |
| Bulk QKV stores, zero-padded aligned token projection and paired TMA stages, uninstrumented median | 19.24 |

The original 74.18 ms device solve improved by 3.86×. A wider 128-column tile raised the traced solve to 27.25 ms from 24.48 ms at that point. A dedicated load warp changed 19.28 ms to 19.20 ms in a single trace. Reordering dense weights into contiguous panels raised the traced solve to 20.07 ms. The shipped image keeps the simpler paired-stage path. A private MPS trial with 112 resident CTAs failed to complete repeated public predictions, including after preparing the binding before launch. All primary measurements use ordinary CUDA contexts. Before capturing the shared image frontend, warm predictions measured 58.07 ms for the matched graph and 71–95 ms across resident runs. Capturing upstream conversion and encoding removed much of that variability while preserving point sampling and fresh camera inputs.

### Additional public inputs

Warm wall-clock medians from seven calls per backend, measured sequentially on one H100 with the same thread settings and a fresh process for each path. The language instruction was “insert the key.” Each graph and resident result was compared with the corresponding upstream output.

| Public prediction, ms | Released upstream | Resident VDCores | Released decoder in CUDA Graph | Matched CUDA Graph |
| --- | ---: | ---: | ---: | ---: |
| B=1 motion, wrist omitted, seed 11 | 331.25 | 51.60 | 45.10 | 30.81 |
| B=2 language, seed 7 | 352.32 | 61.90 | 58.09 | 38.35 |

The corresponding resident device solves took 19.24 ms and 30.19 ms. Released-decoder graph replay took 30.80 ms and 43.74 ms. Matched graph replay took 15.11 ms and 21.97 ms.

### Correctness and lifetime checks

CUPTI found zero DAE2 launches in the inference process and the owner advanced one generation for the measured solve. The real-model verification shared one owner across the motion prompt, missing wrist, B=2 language and launch-count clients. Cached and recomputed context, learned and supplied task latents, and updated images, masks and noise on the same binding passed against upstream. Maximum future-point component errors were 0.729 mm for motion, 0.797 mm with the wrist omitted and 0.137 mm for the language batch. Position comparisons use 1 mm per component, and rotation-6D and gripper comparisons use 0.01 absolute. The two-pair synthetic test checks changing operands under both isolation modes. Compute Sanitizer memcheck reported zero errors in the row operators and across both processes in the eleven-restart test. [Verification](../../../app/python/uma/verify.py) · [Restart regression](../../../tests/script/check_resident.py)

## Historical per-call-launch measurements at `210b138d`

The following tables describe the earlier implementation that allocated instructions and launched the VM inside each prediction. The current resident comparison is documented above.

One NVIDIA H100 80 GB HBM3 (132 SMs), CUDA Toolkit 13.0, PyTorch 2.14.1+cu130. Tests used [UMA's recorded insertion episode](https://github.com/realquantumcookie/UMA/blob/b847c1887226cdc4232eb831cb26db83d6895a8d/examples/forward_pass.py), the [released EMA checkpoint](https://huggingface.co/quantumcookie/UMA/tree/9cc9b51d03228d27ed3af9e1cfac45461e2c1881), and SigLIP2 revision `75de2d55`. Timings were collected sequentially on one allocated GPU.

| Public prediction, warm wall-clock median | Upstream | VDCores | VDCores recomputing context |
| --- | ---: | ---: | ---: |
| Motion prompt, B=1, seed 0, seven repeats | 330.94 ms | 148.39 ms | 170.33 ms |
| Language, B=2, seed 7, five repeats | 360.53 ms | 217.88 ms | — |
| Motion prompt, missing wrist, B=1, seed 11, three repeats | 371.04 ms | 172.49 ms | — |

These timings include original preprocessing, plan creation and coordinate conversion. All action positions and future-point coordinates passed 1 mm absolute component error. The maximum future-point component error was 0.729 mm for motion, 0.275 mm for language and 0.797 mm with the wrist image omitted. All rotation-6D and gripper channels passed 0.01 absolute error. Recomputing isolated context can change floating-point rounding because the attention tiles contain different rows.

Measured separately from already encoded and normalized B=1 inputs, preparing masks, conditioning, workspace and the task list in `lower_flow` took 14.10 ms. Dependency analysis, descriptor and instruction construction, and upload in `RowProgram` took 15.87 ms. Each figure is a seven-repeat warm wall-clock median with CUDA synchronized at its boundaries. These are per-observation costs. The operator extension was already compiled.

| Normalized solve on one prepared observation, B=1 | Median GPU stream time, seven repeats |
| --- | ---: |
| Released PyTorch decoder and Euler loop | 286.20 ms |
| VDCores, one launch for the prefix and ten steps | 80.56 ms |
| VDCores, one launch per step (prefix in first launch) | 85.92 ms |
| VDCores, one launch recomputing context each step | 82.76 ms |
| PyTorch, same row pruning, masks, context cache and precomputed modulation | 76.17 ms |
| Same PyTorch solve, CUDA graph replay | 14.54 ms |

`bench_flow` restores identical initial action and flow tensors before each timing. The whole-loop and stepwise VM schedules produced identical normalized outputs. CUPTI counted one DAE2 kernel and one counter initialization for the whole solve, and ten of each for the split solve. The cached PyTorch control uses cuBLAS projections, FlexAttention and compiled row operations. The table excludes graph capture, preparation and input restoration. CUDA event intervals include any GPU idle time while waiting for host submission.

The released loop is a substantial part of inference. Its 340 isolated context rows can be evaluated once per layer. In the recorded motion sample, dropping seven history steps for 24 invalid, unpredicted flow points leaves 534 decoder rows per step. The VDCores program runs a 101-task context prefix followed by a 120-task body ten times. Holding the work fixed, keeping the recurrence resident saved 5.36 ms over ten launches. Hoisting context saved 2.20 ms in the prepared solve. Most of the difference from upstream is shared with the PyTorch control that also hoists masks and timestep work and prunes unused rows. In an earlier seven-repeat run the whole-loop VM took 80.65 ms, the matched eager PyTorch control took 83.33 ms and its graph took 14.55 ms. The small ordering difference between eager PyTorch and the VM varies by run. The prepared, fixed-input-address CUDA graph is the fastest measured solve. The end-to-end speedup over the release includes work that PyTorch can also eliminate. A new observation rebuilds the masks and context prefix. Mask construction temporarily materializes a dense boolean matrix for each axis before packing bits.
