# Replaying compiled warp instructions

Use the same local Hugging Face snapshot, prefix-cache directory, token seed, active batch, context and physical GPU for both measurements. The 1B adapter uses the original head-64 VM schedule in `app/python/llama32_1b/sched.py`. The 8B adapter uses `app/python/llama3/sched.py`. Both run the native physical eight-row tile for each active batch size.

Build the identical native dispatch used for the paired fixtures. The file includes both head dimensions and BLOAD variants.

```sh
make pyext DAE_COMPUTE_OPS_FILE=experiments/warp_factory/inst-native-ops.txt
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
