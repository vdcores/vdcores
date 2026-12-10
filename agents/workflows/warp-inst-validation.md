# Replaying compiled warp instructions

Use the same local Hugging Face snapshot, prefix-cache directory, token seed, active batch, context and physical GPU for both measurements. The 1B adapter uses the original head-64 VM schedule in `app/python/llama32_1b/sched.py`. The 8B adapter uses `app/python/llama3/sched.py`. Both run the native physical eight-row tile for each active batch size.

Build the identical native dispatch used for the paired fixtures. The file includes both head dimensions and BLOAD variants.

```sh
make pyext DAE_COMPUTE_OPS_FILE=experiments/warp_factory/inst-native.ops
```

Inside one approved `na run` allocation, set `SNAPSHOT` to a local model snapshot and `RUN_DIR` to a directory for receipts. The first process to materialize each input saves the shared 255-token BF16 K/V prefix. Both backends compare against one HF decode step using those exact bytes. Kernel compilation, checkpoint packing, prefill and graph capture occur outside the decode timer.

```sh
mkdir -p "$RUN_DIR"
python experiments/warp_factory/inst_bench.py \
    --model "$SNAPSHOT" --prefix-cache-dir "$RUN_DIR/prefix" \
    --plans "$RUN_DIR/plans" --output "$RUN_DIR/generated.json"
for b in 1 2 3 4 5 6 7 8; do
    python experiments/warp_factory/vdcores_baseline.py \
        --model "$SNAPSHOT" --batch "$b" --paired-reference \
        --prefix-cache-dir "$RUN_DIR/prefix" --output "$RUN_DIR/native-$b.json"
done
python experiments/warp_factory/inst_compare.py \
    --candidate "$RUN_DIR/generated.json" --native "$RUN_DIR"/native-?.json \
    --output "$RUN_DIR/comparison.json"
```

Use `--load-plans "$RUN_DIR/plans"` in a second run to replay the frozen compiler output. `--trace-dir` enables CUPTI attribution of a separate whole-graph replay after the ordinary measurements. Every generated timing receipt includes the plan and binary hashes, planned versus captured PDL count, direct greedy IDs, per-request logits and RMS error, and a digest covering all appended K/V values on every replay. Benchmark exit status reflects every active HF greedy ID. Individual native atomic-reduction replays can exchange close top logits. Inspect the raw numerical and greedy checks alongside the timing comparison.

For a non-model program, construct `CompiledProgram(plan, bindings)` from `experiments/warp_factory/inst_runtime.py` with contiguous CUDA tensors keyed by SSA name or external binding name. The runner allocates intermediate values and enforces declared cache aliases. `execute()` launches into the current stream or an enclosing capture. `capture()` creates a graph, and `run()` replays it. The model adapter supplies checkpoint weights, rotary tables, token IDs and per-layer cache bindings to the same runner.

`compile_llama(config, active_batch, tile_batches=[active_batch, 8])` compares the complete estimated device costs of the physical placements. For a measured choice, run `inst_bench.py --tile-batch 8` and an exact-batch run on one physical GPU. Use `inst_select_batch.py --trial RECEIPTS PLAN_DIR` for each alternative and replay its selected directory with `--load-plans`. Extra physical rows have zero initial IDs and prefix caches, execute all decoder instructions, and are excluded from the logical outputs. For exact-width fragment buffers, the compiled plan can initialize padding once outside capture. The optional `--full-reference` adds a second HF comparison across the entire prompt, independent of the one-token paired reference.

The archived H100 policy is directly executable. Extract `experiments/warp_factory/results/inst-plans-h100.tar.gz` into a fresh directory and pass it to `--load-plans` with the matching checkpoint. To regenerate the timing table offline, pass `inst-native-h100.json.gz` and `inst-generated-h100.json.gz` to `inst_compare.py`. It also recomputes the native median using timed samples with matching greedy IDs, self-consistent argmax, and passing logits, normalized-state and worst-layer K/V errors.
