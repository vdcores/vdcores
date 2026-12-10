# CUDA instruction donors

`lower.compile_many(macros, model, batch, context)` builds an SM90a shared library from the ordered SSA instructions and their physical tile attributes. Identical emitted CUDA across layers shares one entry point. The generated CUDA translation units and binaries live in `build/warp_factory/inst-donors/`. Each launch binds the macro's named input and output tensors on the caller's stream. The executor owns physical buffers and records the CUDA graph.

### Numerical bodies and provenance

- The norm instructions load a vector of eight BF16 channels, retain it in registers, accumulate FP32 squares, reduce by XOR within a warp, exchange warp sums through CTA shared memory, and scale by reciprocal RMS and gamma. The default CTA has `hidden/8` threads. Fixed shape and register reuse remove the second input load from the source algorithm. The optional `stage_norm=True` instruction attribute rounds the normalized activation to BF16 before multiplying gamma, matching the Hugging Face Llama module. An embedding gather can bind the input row and publish the unnormalized residual as a second output. The comparator in `original.py` obtains the exact published kernel and its original host dispatcher from a checksum-verified header. The build supplies their original namespace and dependencies. [FlashInfer norm and dispatch](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/norm.cuh#L64-L180)
- Attention's QK dot product, subgroup shuffle, maximum and online exponentiation specialize `compute_qk` for BF16 one-query GQA with pre-rotated keys and an explicit tail mask. WarpFactory separates the QK and online loops. It calls the original PV update, Z-slice collective, state merge and normalization functions from the pinned FlashInfer headers. Grouped CTAs share staged keys and values. A single CTA owns each final cache slot even when multiple query CTAs consume it. The RoPE body generalizes the project's BF16 half-split rotation to both head dimensions. [QK, online, PV and CTA exchange](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/attention/decode.cuh#L62-L194) · [State merge and normalization](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/attention/state.cuh#L54-L92) · [BF16 rotation](../llama/rotary.cuh)
- The elementwise emitter assigns a BF16 lane vector to each SSA value. Each SiLU computes the production scalar sigmoid expression in FP32 and rounds the result to BF16 at the instruction boundary. Addition and multiplication use BF16 operands and BF16 outputs. Arbitrary pointwise instruction DAGs may expose multiple live outputs. The measured original SiLU and multiply kernels are ATen's installed CUDA implementation. [vLLM scalar SiLU](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/csrc/activation_kernels.cu#L160-L170) · [ATen SiLU](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cuda/ActivationSiluKernel.cu#L21-L37) · [ATen gather](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cuda/Indexing.cu)

### Values crossing kernel boundaries

`B,Q,K,S,D` denote batch, query heads, KV heads, sequence length including the current token, and head dimension. `X,Y,Z,T` denote lanes per head, heads per CTA group, cooperators over KV, and positions per cooperator. `C=ceil(S/(Z*T))`. QKV uses contiguous `[B,Q+2*K,D]`, while persistent BF16 cache uses `[B,K,S,D]`. Updated cache SSA values alias the preceding versions.

| Last instruction before the cut | Values and storage |
| --- | --- |
| `norm_reduce` | `inv[B]` in FP32. A separate apply reloads the original BF16 row. |
| `rope_q, rope_kv` | `q[B,Q,D]` and both cache aliases. Fused attention reads the current token locally while publishing its cache slot. |
| `attn_online` | FP32 unnormalized exponentials `[B,Q,C,Z,T]` and maximum/denominator `[B,Q,C,Z,2]`. Standalone PV exports FP32 numerators `[B,Q,C,Z,D]`. Set `state_slices=True` for merge. |
| `attn_pv` | A CTA merges its Z states in shared memory. FP32 numerators `[B,Q,C,D]` and maximum/denominator `[B,Q,C,2]` cross to the merge. |
| `attn_normalize`, `norm_apply` | Contiguous BF16 output or physical MMA-B operand words as selected by `out_layout`. Batches 2–7 allocate eight physical rows and pad them with zeros. |

### Reproduce the production comparison

```bash
python experiments/warp_factory/inst_donors/check.py --compile
na run python experiments/warp_factory/inst_donors/check.py --output experiments/warp_factory/results/inst-donors-h100.json
```

Graphs repeat a single operation or an entire sequence 32 times per capture. Each randomized ordering of candidates uses the same seeded tensors, warmed data, one CUDA stream and four graph replays per event interval. Eleven randomized rounds retain their raw samples. `cuobjdump --dump-resource-usage` records each specialized kernel's register count and static shared, stack and local bytes. The primitive result measures warm, isolated device execution. The full decode benchmark measures model-level latency with weight streaming. The embedding table has the full vocabulary extent with distinct row IDs per request. Embedding and its normalized output are both consumed by validation. Attention checks each output against FP64 and compares word-for-word between equivalent kernel cuts, complete caches and direct MMA-B output. Timing of production attention includes its internal kernels. PyTorch's backend selection is forced to either native Flash or cuDNN for each comparison.

The build downloads the pinned FlashInfer and CCCL source into the gitignored build cache. The checked header digest for the FlashInfer RMSNorm source is `23937a80630acf2b4f66999dd90685e250c45583023f7539be017cfcc9d4949b`. The FlashInfer and CCCL source tree pins are in [the donor fetcher](../donors/flashinfer_decode.py). The adapted FlashInfer source is copyright 2023 by the FlashInfer team, licensed under Apache 2.0. [License](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/LICENSE)
