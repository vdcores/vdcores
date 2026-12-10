# Reproduce WarpFactory experiments

Use one SM90a H100 with 132 SMs for the original VDCores schedule. Use the same BF16 Llama 3.1 8B Instruct snapshot and CUDA/PyTorch environment for both sides. Run GPU timings sequentially under `na run`. The recorded checkpoint is the unquantized Unsloth mirror at `a2856192dd7c25b842431f39c179a6c2c2f627d1`. Set `MODEL` to the local snapshot directory.

## Build

```sh
export CUDA_HOME="$CONDA_PREFIX"
export DAE_COMPUTE_OPS=OP_GEMV_WGMMA__M_64__N_8__K_256__BLOAD_4__RESIDUAL_0,OP_COPY,OP_RMS_NORM_F16_K_4096_SMEM,OP_ROPE_INTERLEAVE_512,OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim,OP_SILU_MUL_SHARED_BF16_K_4096_INTER,OP_SILU_MUL_SHARED_BF16_K_64_SW128,OP_LOOPC,OP_ARGMAX_PARTIAL_bf16_1024_65536_128,OP_ARGMAX_REDUCE_bf16_1024_128,OP_TERMINATEC
make pyext
mkdir -p build/warp_factory
```

## Production bodies and controlled compositions

```sh
W=experiments/warp_factory
na run python "$W/donors/check_decode.py" --rounds 25
na run python "$W/donors/check_argmax.py"
nvcc -O3 -std=c++17 -arch=sm_90 "$W/composition.cu" -o build/warp_factory/composition
na run build/warp_factory/composition 4099 7 30
```

The FlashInfer build fetches pinned upstream headers on its first use. The first script checks separate QK/weights/PV intermediates and composed outputs. The argmax test includes a deliberately skewed scratch-reuse control. The composition binary checks ten transports and assignments against CPU references before timing.

## Full decode

```sh
W=experiments/warp_factory
D=build/warp_factory
na run python "$W/vdcores_baseline.py" --model "$MODEL" --batch 8 --output "$D/vdcores-8.json"
na run python "$W/vdcores_baseline.py" --model "$MODEL" --batch 8 --backend static-compute --output "$D/static-8.json"
na run python "$W/vdcores_baseline.py" --model "$MODEL" --batch 8 --backend static-merged --output "$D/merged-8.json"
na run python "$W/llama/bench.py" --model "$MODEL" --backend packed --attention chunk --output "$D/model.json"
```

Use batches one through eight for a target claim. The default fixture has different token IDs per request; context 256 includes the current token. Each full-model timing includes embedding, all layers, cache writes, valid-vocabulary logits and greedy selection. KV prefill, weight preparation and graph capture precede measurement. Check the exact token and per-row logit error for every replay, including warmups. A baseline can disagree with HF near a BF16 tie. The JSON preserves those outcomes and the baseline's agreement with its own logits. Consult the [research record](../knowledge/warp-factory.md) for the measured configurations and source pins.
