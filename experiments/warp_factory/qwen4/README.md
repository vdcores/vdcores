# Qwen4 FP8 text decode on Hopper

This is a batch-one WarpFactory backend for [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e). It runs the text decoder, including the learned n-gram table, on a single H100. Vision and the separate multi-token prediction head are outside this graph. The checkpoint uses E4M3 routed experts, an E4M3 n-gram table, BF16 dense projections and FP32 recurrent state.

## Reproduce

From the repository root, use the CUDA 13 environment with PyTorch, safetensors, tokenizers and the WarpFactory dependencies. Put the full checkpoint including `tokenizer-compat/tokenizer.json` in `$model`. On the shared host the verified copy is `$HOME/.cache/huggingface/Qwen4-FP8-ms`.

```bash
model="$HOME/.cache/huggingface/Qwen4-FP8-ms"
export CUDA_HOME="$CONDA_PREFIX"
export PYTHONPATH="$PWD/experiments/warp_factory${PYTHONPATH:+:$PYTHONPATH}"
make pyext DAE_COMPUTE_OPS_FILE=experiments/warp_factory/inst-native.ops
python -m qwen4.donors
python tests/script/warp_qwen4_check.py
na run python tests/script/warp_qwen4_check.py --gpu
na run python app/python/warp_factory/generate_qwen4.py --model "$model" \
    --prompt "The capital of France is" --max-new-tokens 33 --ignore-eos
```

The demo takes raw text. It preallocates enough positions for this request or accepts `--capacity` through 131072. It prefills sequentially with the same graph. The timer starts after the prompt produces the first output. The fixed-count path has no host token reads inside the timed loop. Omit `--ignore-eos` to check the end-of-turn and end-of-text IDs on the host each step. Pass `--split` to use the control. A larger cache than 2051 positions includes index maintenance from the first token.

## Continue the search

```bash
out="$PWD/.agentlog/qwen4"
mkdir -p "$out"
cp experiments/warp_factory/results/inst-qwen4-fp8-h100.json.gz "$out/search.json.gz"
na run python -m qwen4.tune --model "$model" --output "$out/search.json.gz" \
    --resume --reprofile --epochs 4 --width 6
na run python -m qwen4.validate --model "$model" --search "$out/search.json.gz" \
    --output "$out/qualified.json.gz" --steps 16 --repeats 9 --seed 81967
na run python app/python/warp_factory/generate_qwen4.py --model "$model" \
    --policy "$out/qualified.json.gz" --prompt "The capital of France is"
```

Omit the copy, `--resume` and `--reprofile` to start from an instrumented split graph. To tune indexed contexts directly use a separate file and e.g. `--capacity 8230 --lengths 2048 4096 8192`. A resume requires the same checkpoint index, GPU, graph, seed and context lengths. Each epoch atomically saves raw CUDA-event samples, rejected launches, decisions and concurrent controls. A new validation file holds the deployment policy. The history contains trials from successive compiler revisions. Only compare finalists in a common validation run.

`--change-arithmetic` adds alternate attention reductions. Validation reports the leading one separately and deploys only ordered policies. The control and candidate decode from copies of the same causal state with the first generated token already present. The untimed correctness pass compares every step's logits. Timed trials check repeatability. These comparisons measure the compiler's effect within this implementation. The independent PyTorch equations in `reference.py` use the same loaded tensors and separate arithmetic, including explicit dequantized block dots. They are a short numerical check, with no serving-engine or language-quality claims.

## From source to placement

`donors.py` maps each action family to source revisions, symbols and tile shapes. These are manual decompositions and Hopper implementations. Each full step has 30 recurrent layers and ten sparse-attention layers. The graph has 3394 actions at small capacities and 3504 with indexing. `program.tile_dataflow` separates weight, recurrent-state, activation and scale readiness. `runtime.schedule_edges` checks producer order, instruction coverage and PDL triggers. The backend supports explicit lowering templates. Arbitrary new instructions need a movement or compute implementation and a legal placement in the lowering.

| Observation | Placement the compiler can try | Cost to check |
|---|---|---|
| Long 8192-element reductions leave SMs idle | Assign 1, 4 or 8 warps per row. Join stripes in shared memory and optionally apply SiLU or injection locally | CTA occupancy and reduction barriers |
| Projection stalls before activation readiness | Stage immutable rows in registers or issue L2 hints across a PDL edge | Register pressure, cache contention and realized overlap |
| Independent BF16 and FP8 projections are ready | Interleave CTA tiles on one grid and combine routing with dynamic quantization | The grids must share a block size and register allocation |
| Attention time rises with context | Cut between QK, normalization and PV. Pack eight selected values per load alongside QK | Scratch traffic versus short-context overhead |
| A late launch has spare bandwidth | Issue first-layer weight hints from the preceding vocabulary projection by CTA or sampled SM | Duplicate or missing hints and contention with logits. CUDA retains physical SM ownership |

Each routed dot uses four E4M3 m16n8k32 instructions per 128-wide block. The token column is replicated to fit the MMA operand. One activation scale per 128 columns and one weight scale per 128 by 128 tile are applied before the ordered FP32 reduction. The recurrent path uses the FlashInfer value-major state layout. The indexed path pools complete groups of four, scores normalized rotated keys, selects 512 groups, and appends up to three tail tokens. PyTorch supplies the graph-captured group top-k and final argmax.

`observe.py` uses WarpFactory's CUPTI timeline. Individual durations can overlap. `placement.py` uses measured register counts, shared memory and device limits to propose widths by matrix dimensions. The compiler checks actual CUDA occupancy before graph capture. `tune.py` combines cost-weighted mutation with crossover between context leaders and larger mutations after plateaus. `validate.py` fits context intervals with a switch penalty, compares matched prefetch and width controls, then retimes on independent prefixes.
