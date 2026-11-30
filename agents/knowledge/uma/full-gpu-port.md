# UMA prediction in one resident VDCores grid

The released SigLIP2 policy uses one externally launched, persistent VDCores grid from raw camera observations to robot-base actions and future points. The direct prepared-frame path restarts one static GPU compute program per frame. It includes RNG preparation, Gaussian and depth sampling, RGB-D processing, both encoders, ten Euler steps and output conversion. Each consumer acquires its producers' device counters. An application can choose the threaded callback adapter from commit `4650f4d7` for external I/O. The stream milestone is tagged `uma-resident-ring-v1` (`c42ab3a1`). [Public API](../../../app/python/uma/prepared.py) · [GPU instruction image](../../../app/python/uma/worker.py)

## Direct GPU instruction program on H100

After preparation, `with program.frame() as frame` leases raw input and output storage. One `frame.submit(seed=...)` issues one GPU generation. The new `OP_PREPARE_PHILOX` prepares the depth, action and flow RNG states from 32 bytes of frame input and bound draw layouts. The two `OP_FLOW_NOISE` instructions draw and apply Gaussian noise. Depth sampling, vision and geometry, prompt encoding, masks, all Euler steps and both robot-frame output conversions follow their dependencies inside the image. Physical capture and actuation are external. New language text is tokenized at bind time. Unseeded calls reserve ranges in the two process-owned PyTorch generators before restart. [Direct loop](../../../app/python/uma/README.md) · [GPU state and noise](../../../include/task/flow_prepare.cuh)

| Warm wall time, ms | B1 motion | B2 language |
| --- | ---: | ---: |
| Released upstream | 314.24 | 329.14 |
| Camera-batched CUDA Graph | 21.88 | 26.44 |
| Direct VDCores GPU program | **13.15** | **14.39** |
| Same image with the optional CPU callback dispatcher | 13.45 | 14.48 |
| Same image with explicit producer and consumer streams | 13.10 | 14.28 |

The direct path reduced latency by 39.9% / 45.6% versus the graph. Its p10–p90 interval was 13.03–13.36 / 14.29–14.49 ms. Upstream used 21 warm samples, the graph and each VDCores path used 51 on the same H100 allocation. The controls ran with the owner stopped. The three VDCores timings interleaved on identical prefilled slots, from admission through release, with physical capture and control excluded. Preparing the bound model and slots took 2.70 / 2.65 s after loading. The resident device interval measured separately was 12.81 / 14.06 ms. [Timing code](../../../app/python/uma/bench_prediction.py)

A separate instrumented run measured the advance of the latest GPU completion timestamp through the bound instruction sequence. Parallel work counts once. The text prefix includes traversal of cached or inactive instructions.

| Resident program interval, ms | B1 motion | B2 language |
| --- | ---: | ---: |
| Text prefix | 0.22 | 0.18 |
| Observation and RNG setup, Gaussian noise | 0.17 | 0.25 |
| Vision completion | 2.34 | 3.75 |
| Remaining geometry and prompt | 2.52 | 0.47 |
| Decoder masks | 0.07 | 0.09 |
| Context and ten-step Euler solve | 7.71 | 9.59 |
| Output conversion | 0.03 | 0.03 |

For the controls, separately timed input/EMA, preprocessing/encoding, solve and output took 1.73, 31.84, 283.53 and 2.09 ms for upstream B1 and 1.83, 33.29, 299.01 and 2.25 ms for B2. The same graph phases took 1.61, 7.00, 11.35 and 1.97 ms for B1 and 1.59, 8.53, 14.58 and 1.96 ms for B2. Independent phase medians can differ from the uninterrupted wall time.

In the direct client, a warm prediction at seed 2⁶⁴ − 1 matched staged output bit for bit while the owner CPU was stopped and host dispatcher creation was disabled. The GPU completion counter advanced once. CUPTI recorded zero client kernels and zero memory copies. Its positive control recorded one kernel and one copy. The same owner launch served 695 predictions across the probe, correctness and benchmark runs. Both workloads passed changed-frame, cropped-frame and missing-sensor checks. Thirty-two independent RNG cases matched upstream generator progression with a worst future-point error of 0.913 mm. [Verification](../../../app/python/uma/verify.py) · [Offset-wrap regression](../../../tests/script/check_row_tasks.py)

## Host virtual-core loop on H100

Warm median wall times on one allocation, in milliseconds. The upstream and camera-batched graph ran first with the owner stopped. The two VDCores loops then alternated in each pair of samples on the same populated slots, model and external grid. Their timer includes admission through final controller retirement. The graph and upstream timers include prediction through output completion on the calling stream. Physical sensor acquisition and robot actuation are outside these measurements. [Benchmark](../../../app/python/uma/bench_prediction.py)

| Path | Warm samples per workload | B=1 motion | B=2 language |
| --- | ---: | ---: | ---: |
| Released upstream | 21 | 319.80 | 405.07 |
| Matched camera-batched CUDA Graph | 51 | 21.51 | 26.27 |
| Stream milestone, measured alongside host cores | 51 | 13.11 | 14.28 |
| Host virtual cores and resident GPU | 51 | **13.49** | **14.56** |

The host instruction loop reduced latency by 37.3% / 44.6% versus CUDA Graph. Its median was 0.38 / 0.28 ms above the stream milestone in this run. The p10–p90 interval was 13.33–13.74 / 14.44–14.70 ms. One GPU launch served 428 generations across timing, warmup and profiling. Preparing the model and eight slot layouts took 2.96 / 2.82 s after loading. Installing the three host cores took another 1.55 / 1.41 ms.

| Separately timed phase in ms | Upstream B1 / B2 | CUDA Graph B1 / B2 | VDCores B1 / B2 |
| --- | ---: | ---: | ---: |
| Input and EMA | 1.85 / 2.06 | 1.60 / 1.57 | Bound at preparation |
| Preprocessing and encoder | 32.58 / 39.11 | 6.98 / 8.55 | In resident program |
| Solve call | 285.46 / 355.91 | 11.36 / 14.60 | In resident program |
| Public output conversion | 2.19 / 2.53 | 1.95 / 1.99 | In resident program |
| Complete resident GPU interval | — | — | 12.88 / 14.08 |

Each phase was instrumented separately. The public loop additionally covers host work and handoffs. The per-operator GPU timings below were measured on the stream milestone's identical GPU instruction image.

The host loop matched staged outputs bit for bit across full-size and cropped inputs, changed images and seeds, and slot reuse on both workloads. A delayed sensor transfer prevented the first restart. A delayed controller transfer held all eight slots while the GPU completed every generation. The ninth submission resumed after release. Capture, restart and controller failures reached their individual futures, and subsequent frames succeeded. Three queued unseeded predictions also matched the staged results and the final states of both random generators. A warm client CUPTI trace with prefilled inputs and an empty controller recorded zero CUDA kernels and zero memory copies. Injecting an addition and a copy into the controller registered one of each. [Frame checks](../../../app/python/uma/verify.py) · [Counter and instruction semantics](../runtime/vdcores-operator-semantics.md#resident-row-tasks-on-hopper)

## Where the work runs

UMA calls the robot policy an *actor*. The encoder conditions that policy on the scene and the requested task. It produces 128 scene tokens, 196 wrist-camera tokens and 16 task tokens. The decoder consumes these 340 tokens while refining the noisy actions and tracked-point trajectories.

| Stage | GPU work in the owner | Data supplied to the next stage |
| --- | --- | --- |
| Input and noise | Clean and resize RGB-D, adjust intrinsics, transform pose and tracks, build validity and time features, sample depth and Gaussian noise with Philox | Patches, camera points, masks, noisy action and flow rows |
| Vision and geometry | Run 12 SigLIP layers on the required camera views. Select points by farthest-point sampling, then run three PointNet++ set-abstraction stages and bilinear patch lookup | Scene and wrist tokens, reference-image features for motion prompts |
| Task | Encode reference geometry and motion with temporal, spatial and cross-attention, or run the text transformer and language aggregator | 16 specification tokens, decoder masks and attention topology |
| Flow and outputs | Compute each layer's isolated context K/V, perform ten Euler steps, unnormalize and transform coordinates | Independent action and future-point tensors in the robot base frame |

All phases can use the same 264 CTAs on the H100's 132 SMs. Data-dependent work sizes determine how many CTAs have useful tiles. A producer writes into the owner's GPU arena and publishes to sharded counters. Consumer CTAs acquire those counters before reading. The frame API reads observations and writes results in a leased GPU slot. The ordinary-tensor adapter stages inputs and takes independent output snapshots. Both use the shared control ring. One terminal `BarrierThenJumpTo` reports completion and parks the grid. The host validates shapes, tokenizes new text, reserves RNG offsets and selects weights. A newly acquired language binding computes its text features once and reuses them until another binding overwrites the arena. [Static image](../../../app/python/uma/worker.py) · [Scheduling and IPC](../../../python/dae/resident.py) · [Raw observation and noise](../../../app/python/uma/observation.py) · [Text](../../../app/python/uma/text.py)

The direct entry point is `VDCoresActor.predict(observation, ...)`. The released input format uses CUDA uint8 RGB and FP32 depth, camera, pose and point tensors. Scene and prompt depth normally share the camera resolution. An already-224-pixel scene paired with unresized, differently sized prompt depth uses the compatibility path. Calling the upstream free function on the wrapper also uses upstream public input assembly and its final point transform. Binding new shapes, prompts or weights can run client-side CUDA setup. On repeated direct calls, CUPTI found only input/output or workspace memory transfers in the client. [Public adapter](../../../app/python/uma/backend.py) · [Operand staging](../../../src/torch_runtime.cu)

## Earlier H100 measurements

Each column uses 21 warm wall-clock samples after one first prediction. B=1 used the recorded insertion motion prompt and seed 0. B=2 repeated the observation with “insert the key” and seed 7. The controls ran with the owner stopped. Each process loaded the released EMA checkpoint and SigLIP weights from a warm disk cache and used four OpenMP, MKL and OpenBLAS threads. The H100 80 GB HBM3 has 132 SMs. First-prediction timing starts after client model and observation loading. The owner's separate startup is excluded. B=1 / B=2 pairs below are in that order.

| Implementation | B=1 median, ms | B=2 median, ms | First call, s | Warm p10, ms | Warm p90, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released upstream | 334.05 | 362.56 | 5.12 / 5.26 | 328.61 / 353.94 | 343.67 / 372.83 |
| Matched CUDA Graph | 25.68 | 29.84 | 8.78 / 10.12 | 24.31 / 29.30 | 33.39 / 33.72 |
| Matched graph, camera views batched | 22.27 | 27.00 | 8.85 / 9.51 | 21.77 / 26.46 | 35.24 / 34.70 |
| Resident VDCores | 17.67 | 19.65 | 2.97 / 2.93 | 17.49 / 19.53 | 17.88 / 19.81 |

| Phase | Upstream, ms | Batched CUDA Graph, ms | VDCores, ms |
| --- | ---: | ---: | ---: |
| Host-observed input and EMA | 1.83 / 1.93 | 1.70 / 2.08 | 0.09 / 0.09 |
| Before the solve or resident call | 33.87 / 35.44 | 7.09 / 9.25 | 0.08 / 0.08 |
| Host-observed solve or resident call | 298.28 / 320.55 | 11.52 / 15.04 | 17.29 / 19.26 |
| Output outside that call | 2.23 / 2.38 | 2.04 / 2.61 | 0.06 / 0.06 |

The resident call covers both the encoder and the solve. Independently synchronized phase medians can sum to a different total than the uninterrupted wall measurements. The graph's decoder-only device time was 10.00 / 13.19 ms. The entire resident generation took 14.45 / 16.43 ms on the device. Input staging took 0.04 / 0.07 ms and result copies 0.01 / 0.01 ms on the CUDA stream. Subtracting resident device time from public wall time also includes CPU dispatch, synchronization and the owner round trip.

| Resident device stage, separate instrumented observations | B=1, ms | B=2, ms |
| --- | ---: | ---: |
| Cached text or inactive text slots | 0.14 | 0.17 |
| Observation and noise | 0.09 | 0.11 |
| SigLIP vision | 3.51 | 4.41 |
| Geometry, fusion and task encoders | 3.48 | 2.41 |
| Decoder masks | 0.07 | 0.10 |
| Context cache and Euler solve | 7.46 | 9.51 |
| Output conversion | 0.01 | 0.01 |

The public comparison checks each XYZ component to 1 mm and each rotation-6D or gripper component to 0.01. Maximum future-point errors in the benchmark were 0.478 / 0.237 mm. Independent tests covered empty scene depth with all tracked points invalid and the wrist absent, cropped strided inputs, changed images and seeds, repeated text, interleaved client bindings and both cached and recomputed context. The depth sampler matched the sampled points and generator offsets exactly on ten sparse, dense, empty and odd-sized cases. On one motion observation, 32 independent pairs of geometry and noise generator states matched upstream's RNG progression and stayed within the public tolerances. The worst future-point component error in that sweep was 0.851 mm. With empty scene depth, invalid tracks and no wrist camera, the worst future-point errors were 0.699 / 0.535 mm. The runtime regression ran 29 generations with one launch. The two 21-sample timing cases, including their separately instrumented calls, shared one external launch across 86 generations. [Prediction checks](../../../app/python/uma/verify.py) · [Restart checks](../../../tests/script/check_resident.py)

The vision frontend evaluates the original patch convolution in FP32 and uses a vectorized Welford LayerNorm. Its attention uses FP16 tensor-core products with first-order residuals and FP32 softmax. For the final batch-one point transform under high matmul precision, the camera coefficients follow upstream TF32 rounding while the predicted point stays in FP32. This preserves submillimetre changes in the trajectory. [Vision lowering](../../../app/python/uma/vision.py) · [Normalization and projection kernels](../../../include/task/row_tasks.cuh) · [Public coordinate transform](../../../include/task/uma_rows.cuh)

## In-place GPU frame handoff

The owner allocates the model workspace and eight GPU data slots at startup. Clients map the allocation once. A producer writes into a slot and publishes a stream-ordered counter. The producer converts each tensor’s slot offset to its GPU address in the owner. Its command carries those addresses, shapes and strides, including pitched and broadcast views. The small Philox state travels inline. The producer writes the restart epoch directly to the mapped gate after its input writes. The last arriving CTA writes the completed epoch into the frame's mapped instruction packet. It also releases the workspace, so the next publisher can run while this consumer still holds its output. A downstream CUDA stream can acquire its frame counter directly. The owner CPU participates only in startup, supervision and shutdown. The user may hold the data slot while later commands execute. Its consumer releases it after its last GPU read. Per-task dependency counters accumulate across generations. The direct raw frontend rewrites the data-dependent rows in place and has zero warm workspace-reset bytes. [Host ring](../../../python/dae/host_ring.py) · [Client and data slot](../../../python/dae/resident.py) · [Operand layout](../../../src/resident_operands.cuh)

On an H100, the public `--resident-frame` benchmark measured 16.13 ms for one motion observation and 17.98 ms for two language observations, as medians of 21 warm calls. The GPU medians in the separate instrumented pass were 15.07 / 16.97 ms. Loading the recorded sample into a slot before starting the prediction timer took 0.29 / 0.28 ms in this run. A camera writing directly into a slot supplies the data during capture. Physical capture and controller execution were outside the measurement. The matched batched CUDA Graph baseline above was 22.27 / 27.00 ms. [Benchmark](../../../app/python/uma/bench_prediction.py) · [Frame checks](../../../app/python/uma/verify.py)

Before direct gate publication, a separate 51-call probe measured a 1.12 ms median wall-minus-GPU interval for each workload. Before entering the resident executor, the client spent 0.60 / 0.65 ms in public preparation, including 0.39 / 0.41 ms in model revision checks. Constructing and submitting the command up to the readiness store took 0.054 / 0.070 ms. From that store through observing completion, the elapsed time in excess of the GPU interval was 0.33 / 0.26 ms. The client then released the command slot, wrapped the two output views and returned. CUPTI recorded zero client CUDA transfers or kernels during a warm prediction. The data slot stays leased through the final consumer read. The phase medians are independent.

The initial frame handoff matched staged VDCores output exactly in 20 cases spanning ten seeds per workload, changed colors, strided crops and ring wrap. At that revision one cropped batch-one motion case at seed 6 exceeded the upstream tolerance by producing a 2.288 mm error. The prepared-loop revision below corrects the projection arithmetic and covers this crop in `verify --check-frame-upstream`. [Regression](../../../app/python/uma/verify.py)

## Direct gate publication

With a declared downstream CUDA stream, the producer publishes one restart epoch and returns. At the terminal gate the final CTA release-stores the completed epoch to the frame packet, then releases the shared scratch workspace. The consumer stream acquires the frame epoch before accessing the output. Its backlog can delay reuse of that frame. A different frame can already execute. The 67-generation regression exercises a suspended owner CPU, a deliberately delayed camera, and a second prediction that finishes while the preceding consumer is stalled. [Restart instruction](../../../include/dae/dae2.cuh) · [Regression](../../../tests/script/check_resident.py)

On H100 the 21-call public medians were 15.577 ms for batch-one motion and 17.419 ms for batch-two language, including the final synchronization. Against the earlier matched batched graph this reduces latency by 30.0% and 35.5%. The median CPU time through submission was 0.732 / 0.716 ms. Separate instrumented GPU intervals were 14.747 / 16.620 ms. These runs also tiled SigLIP projections across contiguous tokens from different views. An interleaved base/changed/changed/base comparison isolated savings of about 0.25 / 0.45 ms from the tiling change. Both benchmark outputs were bit-identical across the two tilings. Attention continues to respect the boundaries between camera views. [Benchmark](../../../app/python/uma/bench_prediction.py) · [Vision lowering](../../../app/python/uma/vision.py)

## Perception placement

On the 264-CTA H100 owner, the batch-one motion binding reserves four CTAs for depth sampling through farthest-point selection while the remaining CTAs run SigLIP. The entire grid is eligible for the subsequent motion PointNet. The batch-two language binding assigns 48 CTAs to depth and PointNet through the final center projection. Patch sampling joins the geometry and visual outputs using their descriptor dependencies. Each supported PointNet neighborhood fits in one 64-row matrix tile, so its final projection can apply the validity mask and max reduction before writing the per-center feature. The two-query-tile SigLIP attention shares key and value loads across 32 query rows. [Placement](../../../app/python/uma/vision.py) · [PointNet lowering](../../../app/python/uma/pointnet.py)

The 21-call H100 medians for this configuration were 14.341 ms for batch-one motion and 15.596 ms for batch-two language, with 0.526 / 0.582 ms through host submission. Separately instrumented device intervals were 13.667 / 14.950 ms. The recorded fixture took 0.301 / 0.294 ms to populate the slots before the timed call. Against the camera-batched graph at 22.266 / 26.995 ms, these measurements reduce warm public latency by 35.6% / 42.2%. The placement sweep and fused reduction matched the unplaced, unfused output bit for bit on both recordings. [Benchmark](../../../app/python/uma/bench_prediction.py)

## Prepared streaming loop

Call `VDCoresActor.prepare(example, **prompt)` while configuring a fixed policy. The handle prepares sensor, prompt and result views in all eight slots. It reserves no slot, consumes no RNG state and issues no restart. The first submission installs its binding in the shared workspace. Switching to a different binding also reloads its static operands. On a warm submission the host reserves the requested RNG offsets, publishes the slot operands and advances the restart counter. The owner CPU can stay suspended. The terminal instruction publishes the corresponding output epoch. A consumer stream releases the slot after its own reads. Ordinary `predict` retains its dynamic model checks and independently owned outputs. [Prepared session](../../../app/python/uma/prepared.py) · [Resident protocol](../../../python/dae/resident.py)

The camera projections use scaled FP16 operands with FP32 accumulation when the weights and activation bounds permit them. Up to three camera views use head-major Q/K/V panels, with high and residual components for the attention products. The patch projection and axial motion attention keep their FP32 arithmetic. The released batch-one flow tokenizer evaluates its 135-column first projection in FP32. Only the four state channels change during the solve, so the binding precomputes the clock and position contributions and each step adds the changing terms. The released batch-two shape follows upstream's TF32 path. [Camera lowering](../../../app/python/uma/vision.py) · [Flow binding](../../../app/python/uma/flow.py)

### Same-allocation H100 comparison

The final 51-sample `--stream-completion` comparison ran each graph case in a fresh process on the same H100 allocation before starting the VDCores owner. The graph measured 22.341 / 26.786 ms and the complete ring measured 13.111 / 14.238 ms. This corresponds to 1.70× / 1.88× as many sequential predictions per second. From a newly refilled slot to completed output the prepared API took 13.342 / 14.407 ms. Warm submission took 0.066 / 0.063 ms, and separately instrumented GPU execution took 12.907 / 14.126 ms. A consumer stream acquires a frame's completion once, and a different final reader can acquire it on its own stream before release.

In an independent 51-sample comparison on another H100 allocation, downstream-stream completion measured 21.213 / 26.229 ms for the graph and 13.108 / 14.172 ms for the ring. The corresponding 38.2% / 46.0% reductions show the run-to-run sensitivity of the batch-one target. [Benchmark](../../../app/python/uma/bench_prediction.py)

The following three-way table uses 21 samples per warm median and the default client-device synchronization for the populated-input measurements. The upstream and camera-batched CUDA Graph clients ran with the owner stopped. Then the two prepared workloads shared one external launch across 130 generations, including profiling. The recorded input, seeds, model and four-thread configuration match the earlier measurements.

| Warm wall interval | B=1 motion, ms | B=2 language, ms |
| --- | ---: | ---: |
| Released upstream | 328.755 | 347.051 |
| Matched camera-batched CUDA Graph | 22.140 | 27.335 |
| Dynamic VDCores frame, populated input to completed output | 13.817 | 15.054 |
| Prepared VDCores frame, populated input to completed output | 13.364 | 14.534 |
| Prepared VDCores ring, slot acquisition through downstream release | 13.107 | 14.285 |

The prepared ring uses separate producer and consumer streams. The recorded inputs were installed in every slot before the timer. Each timed iteration acquires a slot, publishes input readiness, signals one generation, waits for output on the consumer stream and releases the slot. An independent 51-iteration run measured 13.108 / 14.216 ms, with p10–p90 intervals of 13.102–13.368 / 14.157–14.560 ms. Physical sensor capture and controller computation were outside these intervals. The populated-input test refills a slot before every call and synchronizes the client device after submission. Its latency reductions were 39.6% / 46.8%. The fixture and acquisition in that test took 0.262 / 0.274 ms before its prediction timer. [Benchmark](../../../app/python/uma/bench_prediction.py)

A second paired benchmark used 51 warm samples on one H100 allocation. The camera-batched graph took 21.69 / 26.73 ms and the full prepared ring took 12.85 / 14.15 ms, reducing latency by 40.7% / 47.1%. The populated-input, device-synchronized variant took 13.09 / 14.31 ms, or 39.7% / 46.5% lower latency. These workloads shared one owner launch across 310 generations.

Preparing all eight slot layouts and the model took 2.82 / 2.85 s after model loading. The first submission took 18.18 / 23.92 ms. Warm host submission took 0.062 / 0.069 ms. A separate instrumented pass measured 12.896 / 14.125 ms inside the grid. A client CUDA activity trace during warm submission through completion recorded zero memory transfers and zero model-kernel launches. The independent restart regression completed 67 generations on one launch, including delayed producers and consumers with the owner CPU suspended. [Producer interface](../../../app/python/uma/prepared.py) · [Runtime regression](../../../tests/script/check_resident.py)

| Independently instrumented phase | Upstream B1 / B2, ms | Camera-batched CUDA Graph B1 / B2, ms |
| --- | ---: | ---: |
| Input and EMA | 1.80 / 1.87 | 1.69 / 1.79 |
| Preprocessing and encoder | 32.81 / 33.01 | 7.07 / 8.71 |
| Solve call | 289.33 / 306.03 | 11.40 / 14.71 |
| Public output conversion | 2.19 / 2.28 | 2.02 / 2.17 |

For the resident grid, a separate traced run attributed 0.18 / 0.24 ms to the text prefix, 0.17 / 0.33 ms to observation and noise, 2.38 / 3.71 ms through vision completion, 2.53 / 0.50 ms to the remaining geometry and prompt path, 0.07 / 0.09 ms to masks, 7.64 / 9.54 ms to the solve and 0.03 / 0.03 ms to output conversion. These are increments in the latest completion timestamp of the ordered tasks. Overlapping camera and geometry execution counts once. Separate instrumentation changes timings.

Both workloads passed the changed-input, missing-sensor and cropped-frame upstream checks. The staged and both ring paths matched bit for bit in ten cases per workload covering shape changes and ring wrap. On batch-one motion, 32 independent RNG states advanced both generators identically to upstream. The worst future-point error was 0.913 mm under the original 1 mm limit. [Checks](../../../app/python/uma/verify.py)

## Earlier socket protocol

In the socket-based measurement, with one client reusing the same binding, the client stream waits on the previous plan event. The client opens a Unix socket and acquires the owner's exclusive arena lease. It copies raw device tensors into the mapped arena, uploads 96 bytes of Philox state from pinned host memory and replays a graph of workspace initialization copies. The client synchronizes its stream before sending the restart. The owner signals the mapped generation mailbox and polls until all CTAs park at the terminal barrier. The client then clones the two result banks into its own GPU memory, synchronizes the stream and waits for a release acknowledgement before returning horizon views. The ten Euler steps share that one restart. A binding switch additionally reloads static operands.

A separate H100 run measured 51 warm calls per workload with host timestamps at these boundaries. The benchmark includes a client device synchronization after the public return. CUDA events for the staging and output intervals used 21 additional calls. Values are medians in milliseconds. The no-probe control used 31 warm calls and measured 17.54 / 19.41 ms.

| Interval | B=1 motion | B=2 language |
| --- | ---: | ---: |
| Client preparation up to the lease request, including model revision checks | 0.58 | 0.60 |
| Open socket and acquire lease | 0.11 | 0.12 |
| Submit input and workspace transfers | 0.11 | 0.15 |
| Client stream wait before restart | 1.47 | 1.43 |
| Resident GPU execution | 14.36 | 16.37 |
| Restart request through completion reply, excess over resident GPU execution | 0.50 | 0.37 |
| Submit output copies | 0.05 | 0.06 |
| Client stream wait before release | 0.18 | 0.18 |
| Release exchange and socket close | 0.05 | 0.06 |
| Return output views | 0.08 | 0.08 |
| Benchmark synchronization after return | 0.02 | 0.02 |
| **Full wall time** | **17.56** | **19.45** |
| **Per-call wall time minus resident GPU time** | **3.19** | **3.06** |

The GPU-stream staging intervals were 0.042 / 0.061 ms, and output copies took 0.008 / 0.008 ms. These intervals overlap the client submission and wait intervals in the table. The pre-restart wait measures time blocked in the client. This measurement does not isolate the scheduler or driver contribution inside that wait. Of the restart-to-reply excess, 0.39 / 0.25 ms lay inside the owner's signal-to-park interval. The remaining time includes socket transport and host dispatch. Phase medians are computed independently.

Logical staged device data per prediction comprised 863,380 / 1,714,536 bytes of raw inputs and camera data, plus 1,433,968 / 2,776,000 bytes of workspace copies including dependency counters. The fresh action and flow result banks were 11,448 / 22,896 bytes. Input observations and returned tensors were already on the GPU.

## Source map

The upstream implementation is pinned at `b847c1887226cdc4232eb831cb26db83d6895a8d`. Its model code is available in the UMA checkout. [Public prediction](https://github.com/realquantumcookie/UMA/blob/b847c1887226cdc4232eb831cb26db83d6895a8d/uma/inference.py) · [Context encoder and decoder](https://github.com/realquantumcookie/UMA/blob/b847c1887226cdc4232eb831cb26db83d6895a8d/uma/policy/masked_policy.py) · [PointNet++](https://github.com/realquantumcookie/UMA/blob/b847c1887226cdc4232eb831cb26db83d6895a8d/uma/network/pointnet.py) · [Specification encoder](https://github.com/realquantumcookie/UMA/blob/b847c1887226cdc4232eb831cb26db83d6895a8d/uma/policy/specification_encoder.py)

The resident image is assembled from the vision, depth, geometry, prompt and flow lowerings. Their output pointers and dependency counts determine how the phases communicate. [Vision](../../../app/python/uma/vision.py) · [Depth](../../../app/python/uma/depth.py) · [PointNet++](../../../app/python/uma/pointnet.py) · [Prompt](../../../app/python/uma/prompt.py) · [Flow solve](../../../app/python/uma/flow.py) · [Output conversion](../../../app/python/uma/output.py)
