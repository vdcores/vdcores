# Reproduce WarpFactory experiments

For the warp-instruction compiler, both Llama checkpoints, and frozen 20% comparisons, use the [warp-instruction workflow](warp-inst-validation.md). The commands below reproduce the earlier kernel-centric experiment.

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

## Matched inputs and policy selection

BF16 prefills with identical token IDs can occasionally differ by a rounding bit. Pass the same prefix directory to both executors. The first writer saves the canonical HF key/value tensors. VDCores repacks those keys for its native RoPE layout and hashes the resulting device tensors after undoing that permutation. The comparison checks the prefix hashes, request IDs, checkpoint, GPU UUID and reference tokens, and recomputes median latency from the individual timed samples. The final comparison uses three warmups and 21 timed samples on both sides.

```sh
W=experiments/warp_factory
D=build/warp_factory
P="$D/physical-prefix"
for b in 1 2 3 4 5 6 7 8; do
    na run python "$W/vdcores_baseline.py" --batch "$b" --model "$MODEL" --prefix-cache-dir "$P" --warmup 3 --repeats 21 --output "$D/native-$b.json"
done
na run python "$W/llama/bench.py" --model "$MODEL" --prefix-cache-dir "$P" --tuning "$W/results/selected-policy-h100.json" --from-plan --warmup 3 --repeats 21 --check-replays --output "$D/audit.json"
na run python "$W/llama/bench.py" --model "$MODEL" --prefix-cache-dir "$P" --tuning "$W/results/selected-policy-h100.json" --from-plan --batches 8 7 6 5 4 3 2 1 --warmup 3 --repeats 21 --output "$D/holdout.json"
python "$W/compare.py" --baseline "$D"/native-[1-8].json --candidate "$D/holdout.json" --output "$D/comparison.json"
```

Append `--fixture-seed 1699` to the audit command and give it a distinct output filename to repeat the second prompt set. The prefix cache keys include a digest of the request IDs. Read `replay_witness` for the per-step logits, normalized state and per-layer KV digests. The native runner writes every sample and exits with status one when it disagrees with the independent HF reference. The comparison exits with status one if any batch misses its quality or latency target. Use the individual samples to distinguish a near-tied token from an incorrect local argmax.

To recompute the archived comparison on a CPU, run the following command.

```sh
python "$W/compare.py" --baseline "$W/results/native-holdout-h100.json.gz" --candidate "$W/results/selected-holdout-h100.json.gz" --output "$D/comparison.json"
```

The independent CUDA checks re-decode the original checkpoint’s weight bits and compare both normalization output layouts against numerical and packing references.

```sh
na run python "$W/llama/verify_packet.py" --model "$MODEL" --output "$D/weights.json"
na run python "$W/llama/norm_witness.py" --fp32-only --output "$D/norm.json"
```

The `llama/tournament.py` entry point selects a measured plan per batch from a recipe registry and takes fresh samples. New devices and prefills require matching baseline and candidate receipts. The published timing above uses the frozen per-batch plans in `selected-policy-h100.json`.
