# UMA inference on VDCores

Source revision [b847c188](https://github.com/realquantumcookie/UMA/tree/b847c1887226cdc4232eb831cb26db83d6895a8d). The target is the public `uma.inference.predict` path with the released configuration.

- `predict → predict_executable_action → get_output_with_nets` selects the requested weights, converts images, normalizes, samples initial noise, and runs the scene/wrist/specification encoder once. SigLIP2 patch features feed PointNet++ fusion. The original camera transforms, RNG, sampling order and postprocessing belong at the boundary. The separate task-latent API clamps velocity to ±2. The public predictor uses the raw velocity.
- Ten steps start at 0.001 with dt = 0.1. Only prediction-mask positions take an Euler update, including predicted positions whose validity is false. The decoder clamps its timestep embedding input. The actor advances the scalar stopping condition in Python precision and the embedding clock in FP32.
- Each step re-encodes action and flow using the evolving data, fixed anchor and absolute-time embedding, and the predicted or learned known-time embedding. Decoder rows are CLS, time-major flows, action, then context. At 24 tracked points there are 27 × (1 + 24 + 1) = 702 decoder rows before pruning, plus 128 scene, 196 wrist and 16 spec rows. Each pair first mixes times at the same keypoint (temporal attention), then keypoints at the same time (spatial attention). Six pairs give 120 blocks per prediction. Upstream rebuilds both logical masks at each of the ten steps. Width is 384 with twelve 32-channel heads. Each block uses affine LayerNorm, biased Q/K/V and output projections, masked AdaLN and gated residuals around attention and the GELU MLP.
- For either axis a key is legal when it is valid and its axis ID matches the query or is the wildcard (-1000), subject to the isolation rule. Every query also admits its own key regardless of validity. CLS and action keys have the wildcard keypoint ID, so they participate across keypoints. Scene, wrist and specification keys carry the wildcard time ID, so live queries can read them at every time. A pure axis reshape or a decode-attention prefix length loses edges.
- Context prediction bits are false. With isolation enabled, context queries read only context. Inductively, their input, learned modulation, projections, attention and residuals at each layer are independent of the flow step. Cache that layer's context K/V for this observation. With isolation disabled, later context states depend on live keys. Validity, IDs, self edges, topology, anchors, and both timestep-conditioning tables can be prepared ahead of the recurrence. A fixed raw history or CLS row can acquire changing features after attention.
- VDCores' existing decode attention supports grouped BF16 64/128-channel heads and a final prefix mask. The released UMA model needs 32-channel, arbitrary per-query legal keys. Its FP32 biased projections, centered LayerNorm and GELU also differ from Llama's BF16 GEMV/RMSNorm/SwiGLU. A reusable row projection, query-masked attention, row normalization/modulation and masked row arithmetic are sufficient. Loop-carried state is only the updated action and flow. No intermediate result requires CPU inspection.

## VM execution

`python/dae/row_tasks.py` builds a prefix plus a compute-loop body. The memory VM streams 160-byte task descriptors with a single repeated TMA load. Each CTA owns grid-strided work. It reserves five shared slots when using double-buffered projections and two for a program of smaller operations. Each task publishes its global writes through a device-scope counted release. Consumers acquire producer counts. The scheduler derives read-after-write, write-after-read and write-after-write dependencies from backing storage and removes transitive waits. The cooperative launch provides simultaneous grid residency and orders with producer kernels on the calling stream. `include/task/row_tasks.cuh` contains the four general operators. Aligned projections overlap the next pair of TMA input/weight loads with TF32 WGMMA on the current tile. Narrow or unaligned dimensions use predicated WMMA. Both accumulate in FP32. The FP32 attention operator packs 16-query by 64-key tiles. The fast path uses TF32 tensor cores for QK and PV and FP32 softmax, matching the released FlexAttention precision mode. The SIMT path visits set key bits for full FP32 dot products.


## H100 measurements

One NVIDIA H100 80 GB HBM3 (132 SMs), CUDA Toolkit 13.0, PyTorch 2.14.1+cu130. Tests used [UMA's recorded insertion episode](https://github.com/realquantumcookie/UMA/blob/b847c1887226cdc4232eb831cb26db83d6895a8d/examples/forward_pass.py), the [released EMA checkpoint](https://huggingface.co/quantumcookie/UMA/tree/9cc9b51d03228d27ed3af9e1cfac45461e2c1881), and SigLIP2 revision `75de2d55`. Timings were collected sequentially on one allocated GPU.

| Public prediction, warm wall-clock median | Upstream | VDCores | VDCores recomputing context |
| --- | ---: | ---: | ---: |
| Motion prompt, B=1, seed 0, seven repeats | 354.85 ms | 163.62 ms | 175.77 ms |
| Language, B=2, seed 7, five repeats | 360.53 ms | 217.88 ms | — |
| Motion prompt, missing wrist, B=1, seed 11, three repeats | 371.04 ms | 172.49 ms | — |

These timings include original preprocessing, plan creation and coordinate conversion. All action positions and future-point coordinates passed 1 mm absolute component error. The maximum future-point component error was 0.729 mm for motion, 0.275 mm for language and 0.797 mm with the wrist image omitted. All rotation-6D and gripper channels passed 0.01 absolute error. Recomputing isolated context can change floating-point rounding because the attention tiles contain different rows.

| Normalized solve on one prepared observation, B=1 | Median GPU stream time, seven repeats |
| --- | ---: |
| Released PyTorch decoder and Euler loop | 282.99 ms |
| VDCores, one launch for the prefix and ten steps | 80.65 ms |
| VDCores, one launch per step (prefix in first launch) | 85.89 ms |
| VDCores, one launch recomputing context each step | 82.72 ms |
| PyTorch, same row pruning, masks, context cache and precomputed modulation | 83.33 ms |
| Same PyTorch solve, CUDA graph replay | 14.55 ms |

`bench_flow` restores identical initial action and flow tensors before each timing. The whole-loop and stepwise VM schedules produced identical normalized outputs. CUPTI counted one DAE2 kernel and one counter initialization for the whole solve, and ten of each for the split solve. The cached PyTorch control uses cuBLAS projections, FlexAttention and compiled row operations. The table excludes graph capture, preparation and input restoration. CUDA event intervals include any GPU idle time while waiting for host submission.

The released loop is a substantial part of inference. Its 340 isolated context rows can be evaluated once per layer. In the recorded motion sample, dropping seven history steps for 24 invalid, unpredicted flow points leaves 534 decoder rows per step. The VDCores program runs a 101-task context prefix followed by a 120-task body ten times. Holding the work fixed, keeping the recurrence resident saved 5.24 ms over ten launches. Hoisting context saved 2.07 ms in the prepared solve. Most of the difference from upstream is shared with the PyTorch control that also hoists masks and timestep work and prunes unused rows. A prepared, fixed-input-address CUDA graph is the fastest measured solve. The end-to-end speedup over the release includes work that PyTorch can also eliminate. A new observation rebuilds the masks and context prefix. Mask construction temporarily materializes a dense boolean matrix for each axis before packing bits.
