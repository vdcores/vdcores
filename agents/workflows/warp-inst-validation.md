# Replaying compiled warp instructions

## Validate continuous generation and decode-only latency

Use an SM90 GPU and a local BF16 Llama 3.2 1B or 3.1 8B checkpoint. Run the text app with `--timings` to print setup, prefill through the first output, and the actual subsequent decode count. EOS can shorten that count. For exactly 32 decode steps, request 33 output tokens and add `--ignore-eos`.

```sh
na run python app/python/warp_factory/generate.py --model "$SNAPSHOT" \
    --chat --timings "Explain why the sky is blue."
na run python tests/script/warp_generation_check.py --model "$SNAPSHOT" \
    --extended --rounds 81 --output .agentlog/generation/check.json
na run python tests/script/warp_generation_lengths.py --model "$SNAPSHOT" \
    --rounds 5 --output .agentlog/generation/lengths.json
na run python tests/script/warp_generation_links.py --model "$SNAPSHOT" \
    --rounds 31 --trace --output .agentlog/generation/links.json
```

The checker compares logits and updated KV against Transformers, exercises session reuse and stopping, and interleaves three timing arms. The fixed control replays the original context-256 graph. Exact-length and EOS-aware generation feed real outputs back as inputs. One step uses context 256, and a 32-step continuation spans contexts 225 through 256. Prefill completes before the start event. The end event precedes the final host read. The extended cases also check the last logits against an independent full-context forward and compare split and uninterrupted decoding.

The length sweep runs on one session per model. It holds the prompt at 32 tokens while changing output limits, then measures 32 decode steps at several prompt lengths through the final cache position. It checks graph identity, token prefixes and a split continuation after cache reuse. A reserved EOS ID keeps the conditional loop running to the requested length. Pass `--max-context 16384` to the sweep or the app for a smaller cache.

The connection benchmark interleaves sessions with a shared BF16 prefix and checks every output token and the final logits bit for bit. `--trace` measures the sampler-to-gather overlap on separate instrumented replays after timing. In the app or the length sweep, pass `--token-link cuda`, `pdl`, `pdl_prefetch` or `atomic` to override the measured policy. The atomic schedule needs a standalone embedding gather. The 8B schedule fuses that gather with normalization.

To reuse the text app, import `TextGenerator` from `app.python.warp_factory.generate` and keep it alive across requests. For raw token IDs, construct `GenerationSession(model, eos_token_ids=...)` once. By default it reserves the model's context window. For a prompt of length P and N positive outputs, the session needs P + N − 1 KV positions. `first = session.prefill(prompt_ids)` yields one GPU token. Call `session.decode_until_eos()` for the rest, optionally passing a count to cap subsequent steps. Call `session.decode(N - 1)` for exact length. Token views share the session's GPU history until the next prompt. Clone them or pass `copy=True` to exact decoding when retaining tokens across prompts. [Generation interface](../../experiments/warp_factory/inst_generation.py)

### Comparing batch-one decode with vLLM and testing mixed connections

Use the same local BF16 checkpoint in both processes. Set `SNAPSHOT` to its directory and `VLLM_PYTHON` to a separate interpreter with vLLM 0.35.0. Keep the WarpFactory interpreter in the project environment. Run both processes sequentially in a single allocation. The example assumes the CUDA runtime library is under `$CONDA_PREFIX/lib` and system Python uses the system C compiler.

```sh
export SNAPSHOT VLLM_PYTHON
na run bash -ec '
  d=.agentlog/decode-comparison
  CC=/usr/bin/gcc CXX=/usr/bin/g++ LIBRARY_PATH="$CONDA_PREFIX/lib" \
    "$VLLM_PYTHON" tests/script/warp_generation_vllm.py --engine vllm \
      --model "$SNAPSHOT" --output "$d/vllm.json"
  python tests/script/warp_generation_vllm.py --engine warp \
      --model "$SNAPSHOT" --output "$d/warp.json"
'
na run python tests/script/warp_generation_attention.py --model "$SNAPSHOT" \
    --output .agentlog/decode-comparison/attention.json
```

Check the reported GPU UUID, checkpoint, token counts and prompt digests before comparing medians. The first output finishes prefill. vLLM reports the elapsed engine-core time between the first and last output. WarpFactory synchronizes after prefill and measures host time through retrieval of the remaining IDs. The separate WarpFactory CUDA-event field excludes host retrieval. Each engine uses its own cache and greedy outputs. Keep output token lists to identify diverging continuations.

The attention test interleaves the requested plans with the same dense schedule and sampler connection. It copies the control prefix, reseeds every replay, compares IDs, final logits and appended KV bit for bit, and measures CUDA events over subsequent decode. The 2,032-token case crosses the 1B switch within the request. Use `--attention-link` on the demo independently of `--token-link`. The test accepts `--links cuda pdl_kv pdl_out pdl pdl_merge queue`. These choose ordinary CUDA around attention, PDL only before the scan, PDL only after merge, PDL on both outer edges, PDL on all three edges, or a sharded queue for scan and merge. Other dense connections remain independent. The queue uses one layout per graph body. Use graph dispatch when combining it with multiple KV layouts. Run `na run python experiments/warp_factory/inst_ready_check.py --output .agentlog/ready.json` for the fixed-extent queue regressions.

### Tuning attention across live KV lengths

Use the same H100 and BF16 checkpoint throughout each study. The following commands reproduce the 1B and 8B searches respectively. Set `W=experiments/warp_factory` and use local checkpoint paths for `LLAMA1B` and `LLAMA8B`.

```sh
python tests/script/warp_length_check.py
na run python "$W/inst_length_tune.py" --model "$LLAMA1B" --rounds 5 --steps 16 \
    --max-regions 3 --confirm 11 --output .agentlog/kv/1b.json.gz
na run python "$W/inst_length_tune.py" --model "$LLAMA8B" --rounds 4 --steps 8 \
    --max-regions 2 --confirm 9 --output .agentlog/kv/8b.json.gz
na run python tests/script/warp_length_check.py --model "$LLAMA1B"
na run python app/python/warp_factory/generate.py --model "$LLAMA1B" \
    --kv-policy .agentlog/kv/1b.json.gz --chat --timings "Explain the tides."
```

The [layout catalog](../../experiments/warp_factory/inst-length-approaches.json) sets heads per CTA (`y`), position groups per head (`z`), positions per group (`t`), split count and merge warp count. Each group uses `x` lanes, defaulting to 16. D64 can also use eight lanes per head. The stage count selects synchronous loads or a ring of two to four shared tiles. Each CTA consumes tiles of `z*t` positions at a stride of `splits*z*t`. The tuner skips layouts that exceed the head dimension's shared memory budget. Use `--layouts` to restrict the search. The `uniform` control always runs.

For a workload-specific policy, pass e.g. `--lengths 224 1024 4096 8192 --weights 7 2 1 1`. Weights specify relative importance of each length's latency ratio to the control. The default gives equal importance to all sampled lengths. The tuner precomputes a shared causal prefix, restores the first sampled token and interleaves layouts. Events cover only subsequent EOS-aware decode. Each repetition must reproduce its own continuation. The first decode step also checks first-layer attention and final logits against the control on identical KV. Relative mean absolute error must stay below 0.001 and 0.025 respectively.

The [optimizer](../../experiments/warp_factory/inst_length_tune.py) uses dynamic programming to propose a flexible layout, same-thread-count kernel regions and independently shaped graph regions. It retimes the compiled schedules on a second seed with extra boundary-crossing requests. Extra probes participate in correctness checks and carry no timing weight. In order of increasing deployment complexity, a candidate needs at least a 0.2% improvement over the incumbent. The saved report includes raw samples, the catalog, policy, weights and numerical checks. Pass it directly to the app with `--kv-policy`, use a single layout name, or let `auto` load the matching H100 result. In Python, `GenerationSession(..., kv_policy=[[1, "parallel"], [2049, "long64"]])` requests graph regions. For in-kernel selection pass `kv_policy={"dispatch": "kernel", "regions": [[1, "slim16"], [513, "slim32"]]}`. The start is the one-based length including the new KV row, independent of the requested output count.

### Derive warp placement from a trace

Use a split graph with one live layout per body. With `LLAMA1B` set to the checkpoint, replay the cooperative control and search the middle region as follows.

```sh
W=experiments/warp_factory
D=.agentlog/composition
mkdir -p "$D"
OLD=$W/results/inst-long-1b-h100.json.gz
python "$W/inst_composition_check.py"
na run python "$W/inst_composition_check.py" --gpu "$D/pointwise.json"
na run python "$W/inst_length_profile.py" --model "$LLAMA1B" --kv-policy "$OLD" \
    --tile-waits --lengths 224 4096 8192 32768 65536 130944 --output "$D/fused-profile.json"
na run python "$W/inst_length_tune.py" --model "$LLAMA1B" --compose-profile "$D/fused-profile.json" \
    --lengths 4096 8192 --rounds 9 --confirm 17 --steps 32 --output "$D/middle.json"
na run python tests/script/warp_length_check.py --model "$LLAMA1B" --check-staging
```

Add `--unstaged` to the profiler to discard placement hints and begin with synchronous reads at identical geometry. Use a separate output path. Tune either trace with `--lengths 32768 65536 130944 --rounds 5 --confirm 11 --steps 16` for the longest body. Without `--lengths` the tuner uses every profiled prompt and retests a joint policy when multiple sites win. The archived joint run used `--rounds 3 --confirm 9 --steps 8`. Unmeasured sites retain the input policy. Pass a completed tuning report to `--kv-policy` for replay.

Read `evidence` for the loop graph and consumer cycles, `trials` for the signal and placement patch, and `holdout` for shuffled decode medians on another prompt. The probe times the consumer region through readiness with `clock64` in a separate capture. It includes local work and its boundaries vary with placement. Compare final latency using uninstrumented graphs. A candidate must match token IDs, first-step attention and logits, and final logits exactly. A promotion needs at least 0.2% lower weighted relative latency. Queue workers own their warp assignments. Connection tests including the queue use the compatible cooperative control when the policy is automatic.

[Study archive](../../experiments/warp_factory/results/inst-composition-h100.json.gz) contains the synchronous (`direct`) and cooperative (`fused`) starts, both joint runs, the selected trace, queue comparison, pointwise validation and decoder wall times before and after promotion. The [middle-region tuning report](../../experiments/warp_factory/results/inst-composition-1b-h100.json.gz) provides the control for the later joint search.

### Full decode and cross-token placement

Set `SNAPSHOT` to the local BF16 checkpoint and `tag` to `1b` or `8b` on an H100. Use the native build above. The joint profiles remain the fixed control. Capture CUPTI separately from timed runs.

```sh
W=experiments/warp_factory
D=.agentlog/cycle-$tag
mkdir -p "$D"
python tests/script/warp_cycle_check.py
CUDA_HOME="$CONDA_PREFIX" na run python "$W/inst_length_profile.py" --model "$SNAPSHOT" \
  --kv-policy "$W/results/inst-joint-$tag-h100.json.gz" --capacity 131072 \
  --lengths 128 4096 16384 --replays 5 --output "$D/trace.json"
na run python "$W/inst_cycle_tune.py" --model "$SNAPSHOT" --trace "$D/trace.json" \
  --output "$D/run.json.gz" --width 6 --rounds 11 --steps 8 --confirm 7
na run python "$W/inst_cycle_tune.py" --model "$SNAPSHOT" --output "$D/run.json.gz" \
  --resume --extend 1 --steps 12 --confirm 9
na run python tests/script/warp_cycle_check.py --model "$SNAPSHOT" --output "$D/replay.json.gz"
```

To continue a published population, copy `$W/results/inst-cycle-$tag-h100.json.gz` to a scratch output and use the resume command. Each epoch checkpoints its measured arms and uses a fixed causal prefix outside timing. `--search-only` postpones confirmation. Use `--resume --extend 0` to validate without another screen. Success requires exact state, a mean latency reduction over 0.2%, a majority of improved lengths and no regression over 1%. Check `selection`, `past`, `holdout` and `effects`. The final command tests the deployed auto policy against the joint profile, including all graph transitions, and writes the separate 64-step evidence stored under `replay` in the published archives.

For SM diagnostics inspect `history[].profiles` for occupancy bounds, physical ID snapshots, stripe permutations and the three untimed locality pairs. Always compare ranked to resident and claim to claim_id before attributing a regression to SM ordering. The epoch claims require a private workspace per serial replay stream. The CUDA grid and SM-directed hints retain ordinary dispatch. The cooperative variants check capacity before graph capture.

### Joint placement search

Use an H100 with the existing native build. Set `SNAPSHOT` and `tag` to the matching BF16 checkpoint and `1b` or `8b`. A fresh search uses `--rounds 5` and a new output file. To replay the recorded proposals with new timings use `--reprofile "$W/results/inst-joint-$tag-h100.json.gz"` instead of resuming. The allocator has evolved since the first rounds. Keep the original `inst-range` reports as controls.

```sh
W=experiments/warp_factory
D=$(mktemp -d .agentlog/joint.XXXXXX)
python "$W/inst_joint_check.py"
na run python "$W/inst_joint_check.py" --gpu "$D/edges.json"
cp "$W/results/inst-joint-$tag-h100.json.gz" "$D/search.json.gz"
na run python "$W/inst_range_tune.py" --model "$SNAPSHOT" --joint --width 6 \
    --jobs 6 --repeats 3 --confirm 9 --output "$D/search.json.gz" --resume --extend 1
na run python "$W/inst_range_check.py" --report "$D/search.json.gz" \
    --model "$SNAPSHOT" --output "$D/replay.json"
python "$W/inst_range_check.py" --report "$D/search.json.gz" \
    --include-replay "$D/replay.json" --output "$D/checked.json.gz"
python "$W/inst_range_check.py" --report "$D/checked.json.gz"
```

`inst_joint.proposals` samples at most `max(16, 12 * count)` orders per call. The tuner pools full lane placements, vectorized mappings and local mutations before spending at most `--width` new hardware trials per geometry per round. Parent replays, specialist confirmation and two fresh validation prompts are separate. The allocator prices exchange, unit contention and residency. A plateau or every third round increases the novelty budget. Compiled stack size and repeated timing losses screen expensive placements. A failed validation feeds regressions back to nearby training points on the next extension. Review `previous`, `selection` and `long_replay` before adopting a new profile. Inspect `schedule.ctas`, `fabrics`, `groups` and `links` to reconstruct placement. Use `compile_program(ir, strategy="joint")` for automatic BF16 vector placement or pass an explicit `mapping` to test a particular layout.

### Rewrite reductions and profile their placements

Use the full 131,072-position cache on an H100. Set `SNAPSHOT` to the local BF16 checkpoint and `tag` to `1b` or `8b`. Keep the original `inst-range` archives in place as the controls. The following resumes the transformed population, adds two epochs, and validates the new winner. For a cold start omit the copy, use a new output path and replace `--resume --extend 2` with `--rounds 7`.

```bash
W=experiments/warp_factory
D=.agentlog/transform
mkdir -p "$D"
report=$D/$tag.json.gz
if [ ! -e "$report" ]; then cp "$W/results/inst-reduction-$tag-h100.json.gz" "$report"; fi
python "$W/inst_reduction_check.py"
tune=(python "$W/inst_range_tune.py" --model "$SNAPSHOT" --transform --width 8
      --jobs 6 --repeats 3 --confirm 9 --output "$report")
na run "${tune[@]}" --resume --extend 2 --validate-every 2
python "$W/inst_range_check.py" --report "$report"
```

When a changed order misses the accuracy gate, rerun `na run "${tune[@]}" --resume --validate-only` to profile alternative reductions on failed prompts. To restrict the transformation to later layers, append `--scope-layers` to that command. After that sweep, repeat with `--scope-regions` in its place to choose the layer cut by context length. Each pass validates the assembled decoder on fresh prompts. For a compiler change, use `--reprofile "$report"` and a separate output file without `--resume` to keep the graphs and discard timings.

```sh
na run python "$W/inst_reduction_check.py" --report "$report" --output "$D/$tag-fp64.json"
na run python "$W/inst_range_check.py" --report "$report" --model "$SNAPSHOT" \
    --candidate -1 --output "$D/$tag-long.json"
```

Repeat `--scope-regions` after a failed four-step validation to shrink the transformation near a numerical miss or delay an expensive new switch. Feed the saved long replay back with `--scope-regions --replay-feedback "$D/$tag-long.json"` alongside `--transform --resume --validate-only`. The next search backs off failed depths or bisects between measured passing and failing depths. For a final check without another search, run `python "$W/inst_range_check.py" --report "$report" --include-replay "$D/$tag-long.json" --output "$D/$tag-checked.json.gz"`. A failed long check vetoes a short-trial win in that output.

The replay command times 32 decode steps and checks common-token logits, appended state and free-running IDs. Omit `--candidate` to replay the selection, including fallback. Use `--candidate 0` for the first proposal. Adding `--export "$D/experimental.json.gz"` to a candidate check writes a profile for `generate.py --kv-policy` that bypasses the selection gate and can change output. Keep experimental exports separate from deployed profiles.

In the checked-in 1B archive, candidate 6 passes the accuracy screens and falls short of the promotion margin. To try that six-layer experiment explicitly, choose a new export path and run the following commands.

```sh
python "$W/inst_range_check.py" --report "$W/results/inst-reduction-1b-h100.json.gz" \
    --candidate 6 --export "$D/six.json.gz"
na run python app/python/warp_factory/generate.py --model "$LLAMA1B" \
    --kv-policy "$D/six.json.gz" --timings --ignore-eos -N 33 - < prompt.txt
```

### Continue the search over the full KV window

Use a separate file for each model. The H100 archives include all measured placements, compiled footprints, timing samples and the selected policy. Set `LLAMA1B` and `LLAMA8B` to the matching local BF16 snapshot directories. This example continues each search for four epochs, with a validation every two epochs.

```sh
W=experiments/warp_factory
D=.agentlog/full-window
mkdir -p "$D"
for tag in 1b 8b; do
    snapshot=$LLAMA1B
    if [ "$tag" = 8b ]; then snapshot=$LLAMA8B; fi
    report=$D/$tag.json.gz
    if [ ! -e "$report" ]; then cp "$W/results/inst-range-$tag-h100.json.gz" "$report"; fi
    python "$W/inst_range_check.py" --report "$report"
    na run python "$W/inst_range_tune.py" --model "$snapshot" --output "$report" \
        --resume --extend 4 --validate-every 2
    na run python "$W/inst_range_check.py" --model "$snapshot" --report "$report" \
        --output "$D/$tag-long.json"
done
```

For a fresh search use a new output and `--rounds 8`. After changing lowering or the runtime, use a new output and `--reprofile old.json.gz` to measure the saved schedules again. Set a larger total round budget to add new proposals. For an interrupted run use `--resume` with the same settings and omit `--extend` to finish its outstanding budget. Separate measurement and validation with `--search-only` then `--resume --validate-only`. Use a completed report with `--kv-policy` to test it in the demo.

Each epoch profiles a batch of new schedules and retests up to two previous winners. Inspect `sites[].history` for the seed, restart flag, origins of new candidates via their IDs, latency samples and aggregate score. The search retains per-length winners. For new rounds, it ranks proposal families by the fraction of lengths improved in earlier trials plus an upper confidence bonus for less-tested approaches. The original archived campaigns used a fixed priority for this portion of the budget. A gain below 0.05 percentage points or every third epoch opens the entire proposal pool to novelty selection. Fresh validation compares the joint dispatch against the historical control and, when different, the last validated policy. Promotion requires over 0.2% average relative improvement on the target grid and at most 1% regression at any checked multi-step length. The final one-step check is recorded separately. Previous validations stay in `previous`. A losing sweep keeps the previous winner and the measured population for the next epoch.

### Schedule by hardware resources and retest decode

Use an H100 and the same local Llama 3.2 1B Instruct BF16 checkpoint for all arms. Set `LLAMA1B` to its path. The standalone compiler search tests 36 instructions across all 16 layers. It compares with the pinned historical policy even if the app default changes.

```sh
W=experiments/warp_factory
D=.agentlog/resources
mkdir -p "$D"
python "$W/inst_resource_check.py"
na run python "$W/inst_resource_check.py" --model "$LLAMA1B" --output "$D/probes.json"
na run python "$W/inst_resource_tune.py" --model "$LLAMA1B" --output "$D/result.json.gz"
na run python "$W/inst_resource_check.py" --model "$LLAMA1B" \
    --verify "$D/result.json.gz" --output "$D/verify.json"
na run python app/python/warp_factory/generate.py --model "$LLAMA1B" --kv-policy "$D/result.json.gz" \
    --max-context 8448 --timings --ignore-eos -N 33 - < prompt.txt
```

Inspect `history` for raw shuffled samples, `candidates` for instruction timelines, resource estimates and compiled footprints, `dispatch` for the winners by partial pass, and `projection` for numerical exclusions. The clock probes run in a separate capture. Probe intervals include contention and instrumentation overhead. Only uninstrumented end-to-end timings determine selection.

Keep `--lengths` within one input geometry. The other lengths in `--checks` guard against regression. The tuner compares median ratios across fresh seeds, requiring an average saving over 0.2%, a win at each target and no loss over 0.2% anywhere checked. The report replays the selected policy. Use `--candidate-output` for a separate experimental policy even if the control wins. Verification exercises that experimental policy at every internal boundary and records the dense kernel resource queries.

### Search directly over instruction placements

Use a local BF16 Llama 3.2 1B snapshot. The search starts from the earlier frontier policy and varies the region containing both prompts. It times 16 decode steps after prefill with five shuffled trials per round, eleven for each final connection comparison and eleven for independent confirmation. The connection comparison fixes the best placement and flips one link at a time.

```sh
W=experiments/warp_factory
D=.agentlog/mapping
mkdir -p "$D"
python "$W/inst_mapping_check.py"
na run python "$W/inst_mapping_check.py" --gpu "$D/pointwise.json" --model "$LLAMA1B"
na run python "$W/inst_mapping_tune.py" --model "$LLAMA1B" \
    --lengths 6144 8192 --capacity 8448 --rounds 3 --width 12 \
    --output "$D/search.json.gz" --candidate-output "$D/experimental.json"
```

Pass the search report to the text app's `--kv-policy` to replay the selected policy. The separate experimental export forces the best challenger even when the control wins. Use `--max-context 8448` with a prompt in the measured length range. Reports include every schedule, derived handoff, timing sample and the independent confirmation. The exact checks compare IDs, first attention output, initial and final logits. The GPU check also poisons KV rows at six cursor positions and compares the updated cache.

For pointwise SSA, call `vector_program(ir)`, pass only its `graph` field to `inst_mapping.explore`, and pass each result to `compile_program(ir, mapping=...)`. Each group lists pairs of instruction index and first warp in issue order. Each link chooses CUDA ordering or PDL between successive groups. Use `inst_mapping_check.py` for examples with a mixed warp, reordered reads and different launch widths.

### Compare cuts and prefetch timing

Use the previous deployed schedule as the control to reproduce the H100 study. The newer `auto` policy includes the bulk-copy winner. `LLAMA1B` points to the local snapshot.

```sh
W=experiments/warp_factory
D=.agentlog/frontiers
mkdir -p "$D"
OLD=$W/results/inst-composition-1b-h100.json.gz
na run python "$W/inst_length_profile.py" --model "$LLAMA1B" --kv-policy "$OLD" --tile-waits \
    --lengths 224 8192 130944 --output "$D/probe.json"
na run python "$W/inst_length_tune.py" --model "$LLAMA1B" --compose-profile "$D/probe.json" \
    --width 5 --confirm-all --rounds 7 --confirm 13 --steps 32 --output "$D/timing.json"
na run python "$W/inst_length_profile.py" --model "$LLAMA1B" --kv-policy "$OLD" --tile-waits \
    --lengths 4096 6144 8192 10240 12224 --seed 6731 --output "$D/range-profile.json"
na run python "$W/inst_length_tune.py" --model "$LLAMA1B" --compose-profile "$D/range-profile.json" \
    --width 7 --pair-cuts --confirm-all --rounds 9 --confirm 17 --steps 32 --seed 6731 --output "$D/range.json"
```

The initial five proposals compare three issue points and two cuts including the incumbent. `--pair-cuts` holds issue timing fixed and measures the same warp assignments on both cuts. Otherwise a wider budget samples resource extremes and joint alternatives. Use `--placement-seed` to vary the sample independently of the prompt. `--explore` probes low-wait sites. `--width` bounds compilations per observation. `--confirm-all` also times all controls on the independent prompt. The placer ranks peers first and applies the promotion margin against the incumbent once. Check `physical` for captured PDL edges, macro counts, threads, shared bytes and warp owners. Region changes that alter the number of launches require graph dispatch.

[Study archive](../../experiments/warp_factory/results/inst-frontiers-h100.json.gz) includes the initial two-issue trace (`observe`) and 18-probe screens (`mid`, `long`), the three-issue trace (`probe`), matched timings (`frontiers`), the 8,192 cut comparison (`paired`), and the first range test (`range`) before correcting candidate ordering. The independent [deployment run](../../experiments/warp_factory/results/inst-frontiers-1b-h100.json.gz) uses `fresh-profile`. The wall runs compare the prior and current policies on the same prompts. All decode times exclude prefill.

### Refine a long-context policy

Profile a live decoder separately from latency measurements. `inst_length_profile.py` labels actual graph launches with CUPTI. Interpret overlapping intervals using the total span and per-edge overlap. The kernel durations include time waiting for PDL. Set `LLAMA1B` to the local snapshot. The following reproduces the earlier 1B geometry and connection search. The catalog also contains variants from the earlier sweeps.

```sh
W=experiments/warp_factory
D=.agentlog/kv
mkdir -p "$D"
OLD=$W/results/inst-length-1b-h100.json.gz
na run python "$W/inst_length_profile.py" --model "$LLAMA1B" --kv-policy "$OLD" \
    --output "$D/before.json"
na run python "$W/inst_length_tune.py" --model "$LLAMA1B" --refine-from "$OLD" \
    --lengths 2048 4096 8192 12288 16384 24576 32768 49152 65536 98304 130944 \
    --layouts vecDeep96 vecPipe160 ring64 ring128 parallel long64 long128 vecPipe64 \
        vecPipe128 vecDeep128 pipe128 vecPipe144 vecPipe176 vecPipe192 vecPipe224 \
        vecWide160 vecWide192 ring112 ring144 ring160 \
    --rounds 5 --confirm 11 --steps 16 --max-regions 3 --output "$D/layouts.json"
na run python tests/script/warp_generation_attention.py --model "$LLAMA1B" \
    --kv-policy "$D/layouts.json" --capacity 131072 --links pdl pdl_merge cuda \
    --lengths 224 2040 4096 8192 12280 16384 32768 65536 130944 \
    --output "$D/links.json" --policy-output "$D/selected.json.gz"
na run python tests/script/warp_generation_attention.py --model "$LLAMA1B" \
    --kv-policy "$D/layouts.json" --capacity 131072 --links pdl pdl_kv pdl_out queue \
    --lengths 2040 4080 8192 12280 32768 65536 130944 --output "$D/outer.json"
na run python "$W/inst_length_profile.py" --model "$LLAMA1B" \
    --kv-policy "$D/selected.json.gz" --output "$D/after.json"
na run python tests/script/warp_length_check.py --model "$LLAMA1B" --check-staging
na run python tests/script/warp_generation_check.py --model "$LLAMA1B" --extended \
    --rounds 3 --verify-lengths 24576 32768 65536 131069 --output "$D/hf.json"
```

`--refine-from` retains the old graph layout through the shortest measured prompt. The region limit applies to the suffix. A second seed checks individual arms against the deployed decoder. The third verifies and times the combined candidates against the incumbent. The connection test takes the first link as incumbent and applies the 0.2% margin to mean latency ratios across measured lengths. `--policy-output` records that selection with the measured layouts. Pass the file back to `--refine-from` for another iteration or to `--kv-policy` for the app and the WarpFactory side of the vLLM benchmark. Explicit `--attention-link` overrides the measured connection.

The [study archive](../../experiments/warp_factory/results/inst-long-study-h100.json.gz) includes the synchronous baseline, first screen, failed holdout (`refine`), supplementary connection runs, traces, HF checks and engine comparison. The [deployed profile](../../experiments/warp_factory/results/inst-long-1b-h100.json.gz) holds the final search and connection samples. To isolate the 8B effect, use the attention benchmark with capacity 16384, lengths 224 4096 8192 16352 and `--links cuda pdl_kv pdl_out`. Trace each setting with the same capacity and `--attention-link`.

## Paired decoder benchmarks

Use the same local Hugging Face snapshot, prefix-cache directory, token seed, active batch, context and physical GPU for both measurements. The 1B adapter uses the original head-64 VM schedule in `app/python/llama32_1b/sched.py`. The 8B adapter uses `app/python/llama3/sched.py`. Both run the native physical eight-row tile for each active batch size.

## Searching warp placement and preload timing

For the Hopper warpgroup and bulk-copy options, set `CUTLASS_PATH` to a CUTLASS v4.8.0 checkout, or install the matching headers under the Python environment's `include/`. The JIT checks the CuTe atom and copy-header digests. The existing donor fetcher supplies pinned FlashInfer headers. Set `SNAPSHOT` to the local BF16 Llama checkpoint.

```sh
W=experiments/warp_factory
na run python "$W/llama/check_warpgroup.py"
na run python "$W/inst_evolve.py" --base-catalog "$W/inst-warpgroup-approaches.json" \
  --model "$SNAPSHOT" --prefix-cache-dir .agentlog/warp-factory-inst/prefix \
  --run-dir .agentlog/warp-placement --iterations 2 --width 5 --screen 17 \
  --confirm 31 --holdout 41 --warmup 6 --seed 5241 --order-seed 5251
```

The same run directory resumes a matching compiler and fixture. To search the ordinary connection and partition catalog together with these families, pass `--catalog "$W/inst-warpgroup-approaches.json"` with the default base catalog. Each round records the CUPTI intervals, PDL overlap, instruction ownership, compiled register and shared-memory usage, and per-replay numerical checks. The two held-out comparisons determine acceptance. To replay a measured screen directly, pass `--proposals "$W/results/inst-warpgroup-h100.json.gz" --study prefill` to `inst_tune.py` with the checkpoint, prefix cache, output, fixture seed, and timing parameters from that study.

### Comparing the same preload across a partition

The matched RMS→Gate/Up studies use a fixed checkpoint, packing, compute atom and CTA geometry within each early/late pair. They disable upstream successor hints. Use either 2003203 or 2003204 for `SEED`. The three studies time a consumer L2 hint, a bounded shared-memory copy, and a WGMMA shared-memory ring.

```sh
W=experiments/warp_factory
SEED=2003204
for family in hint bounded ring; do
    case "$family" in
        hint) offset=563 ;;
        bounded) offset=331 ;;
        ring) offset=157 ;;
    esac
    na run python "$W/inst_tune.py" --model "$SNAPSHOT" \
        --prefix-cache-dir .agentlog/warp-factory-inst/prefix \
        --proposals "$W/results/inst-preload-cut-h100.json.gz" --study "$family-$SEED" \
        --fixture-seed "$SEED" --order-seed "$((SEED+offset))" --warmup 8 --rounds 81 \
        --output "build/warp_factory/$family-$SEED.json.gz"
done
```

Compare `entry` and `input_ready` within a cut to measure the end-to-end effect of advancing the preload. In the fused macro, `after_acquire` issues after Out publishes its result and before the CTA normalizes the row. Comparing it with `input_ready` isolates that local interval. In the split schedule, Gate/Up performs its own transfer on either side of the wait for the RMS grid. The bounded copy keeps barrier initialization and byte expectation at entry in all arms. The ring moves its initialization with its prologue. Check the archive's emitted instructions, graph edges, binary disassembly markers and CUPTI intervals alongside the replay times.

## Native comparison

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

`compile_llama(config, active_batch, tile_batches=[active_batch, 8])` compares the complete estimated device costs of the physical placements. The normal H100 model entry point matches the archived physical-tile measurements by model geometry, context and active batch. It recompiles the chosen tile from the instruction graph. Workloads without matching measurements use their active width. To collect a new placement comparison, run `inst_bench.py --tile-batch 8` and `inst_bench.py --batches "$b" --tile-batch "$b"` for each active batch on one physical GPU. Use `inst_select_batch.py --trial RECEIPTS PLAN_DIR` for each alternative and replay its selected directory with `--load-plans`. To compile again using those measurements, pass its `selection.json` to `--placement-profile`. Explicit `--tile-batch` and `--search-tile-batch` override the default placement. Extra physical rows have zero initial IDs and prefix caches, execute all decoder instructions, and are excluded from the logical outputs. For exact-width fragment buffers, the compiled plan can initialize padding once outside capture. The optional `--full-reference` adds a second HF comparison across the entire prompt, independent of the one-token paired reference.

The archived H100 policy is directly executable. Extract `experiments/warp_factory/results/inst-plans-h100.tar.gz` into a fresh directory and pass it to `--load-plans` with the matching checkpoint. To regenerate the timing table offline, pass `inst-native-h100.json.gz` and `inst-generated-h100.json.gz` to `inst_compare.py`. It also recomputes the native median using timed samples with matching greedy IDs, self-consistent argmax, and passing logits, normalized-state and worst-layer K/V errors.

## Compile and inspect a partition on CPU

Set `SNAPSHOT` to either local Hugging Face checkpoint and `RUN_DIR` to a writable directory. The first command serializes the logical warp instructions and compiles them. The second compiles the saved IR independently of the model frontend. The two plans are byte-identical with the same compiler and calibration files.

```sh
mkdir -p "$RUN_DIR"
python experiments/warp_factory/inst_compiler.py --config "$SNAPSHOT/config.json" \
    --batch 4 --emit-ir "$RUN_DIR/ir.json" --explain --output "$RUN_DIR/plan.json"
python experiments/warp_factory/inst_compiler.py --program "$RUN_DIR/ir.json" \
    --explain --output "$RUN_DIR/rebuilt.json"
cmp "$RUN_DIR/plan.json" "$RUN_DIR/rebuilt.json"
```

`decisions[].instructions` gives membership in original SSA instruction indices. Each macro names its operand bindings and incoming connections. `transfers` records the producer, consumer, tile mapping, storage and physical handoff for each dependency. `search.candidates` is the set examined, including rejected implementations. Dense calibration files are autodiscovered in `experiments/warp_factory/results`. Pass `--profiles` with no paths to inspect the uncalibrated cost model, or supply specific measurement files.

The standalone example keeps an ordering requirement between instructions with independent numerical outputs. Its producer publishes the named completion `activation_ready`. Changing `same_tile` to `whole_grid` requires a grid boundary. The same instruction file works without a checkpoint.

```sh
python experiments/warp_factory/inst_compiler.py \
    --program experiments/warp_factory/examples/order-token.json \
    --profiles --explain --output "$RUN_DIR/order-plan.json"
python experiments/warp_factory/inst_partition_check.py --cpu --output "$RUN_DIR/partitions.json"
```

To reproduce the isolated production comparisons and captured synchronization checks on H100, use the following commands. The recomposition run compiles the input graphs and binds both gathered and normalized outputs through the same runtime used for Llama.

```sh
na run python experiments/warp_factory/inst_recompose_check.py --output "$RUN_DIR/recompose.json"
na run python experiments/warp_factory/inst_aten_check.py --output "$RUN_DIR/aten.json"
na run python experiments/warp_factory/inst_partition_check.py --output "$RUN_DIR/partition-h100.json.gz"
```

## Search 1B macro composition, placement and connections

Use a local Llama 3.2 1B BF16 snapshot. Run the optimizer on one allocated H100. It compiles every proposal from the instruction DAG, captures complete decode graphs, shuffles candidate order on every round and checks the token, all logits, normalized hidden state and appended KV. The incumbent from one axis becomes an input to the next. The checked-in profile applies to the matching model geometry, opcode histogram, batch, context and SM architecture. Measure other shapes separately.

```sh
wf=experiments/warp_factory
mkdir -p "$RUN_DIR"
na run python "$wf/inst_tune.py" --model "$SNAPSHOT" \
    --space "$wf/results/inst-search-1b.json" --prefix-cache-dir "$RUN_DIR/prefix" \
    --warmup 5 --rounds 13 --output "$RUN_DIR/search.json.gz" --emit-profile "$RUN_DIR/profile.json"
na run python "$wf/inst_bench.py" --model "$SNAPSHOT" --batches 1 \
    --schedule-profile "$RUN_DIR/profile.json" --fixture-seed 1699 --full-reference \
    --warmup 8 --repeats 41 --prefix-cache-dir "$RUN_DIR/prefix" --output "$RUN_DIR/holdout.json"
```

For a matched replay of any archived tuning round, supply its name to `--study`. Available names include `grid`, `mapping`, `queue`, `sm`, `slots`, `combine`, `stripes` and `ablate`. Add `--baseline-plan "$FROZEN_PLAN"` to interleave a previously serialized physical plan. Use `--no-schedule-profile` on the compiler or benchmark to disable the workload scheduling profile while retaining dense calibration. The tuner also accepts a JSON object mapping case names to complete schedules.

```sh
na run python "$wf/inst_tune.py" --model "$SNAPSHOT" \
    --proposals "$wf/results/inst-single-h100.json.gz" --study queue \
    --prefix-cache-dir "$RUN_DIR/prefix" --output "$RUN_DIR/queue.json.gz"
na run python "$wf/inst_ready_check.py" --output "$RUN_DIR/device-queue.json"
```

For attribution, run `inst_bench.py` again with `--trace-dir "$RUN_DIR/traces"`. The receipt reports per-role kernel time, wall span, idle time, kernel concurrency and the measured overlap on each captured programmatic edge. Use a separate uninstrumented run for latency. The tile audit records the actual SM and start/end time for each queue job, checks producer completion before consumer start, and reports simultaneous execution on different SMs. Within a queue rule, `home_bank: "sm"` chooses the local FIFO using the SM ID modulo the bank count. Worker CTAs whose SM remainder is less than `producer_sm_residues` prefer producer work and can drain successors. Replays exercise single-worker progress, sharded work stealing, partial tiles, multiple roots, fan-in and same-tile execute-after ordering.

## Evolving a single-token schedule

Run the observer, compiler and randomized replay comparison in one GPU allocation. The selected schedule is a set of choices matched against the workload signature. Each trial runs the compiler on warp SSA again. The initial profile supplies the timing control.

```sh
wf=experiments/warp_factory
na run python "$wf/inst_evolve.py" --model "$SNAPSHOT" \
    --prefix-cache-dir "$RUN_DIR/prefix" --run-dir "$RUN_DIR/evolve" \
    --catalog "$wf/inst-register-approaches.json" \
    --iterations 6 --width 6 --screen 21 --confirm 41 --holdout 81 --warmup 7
```

Each round records a CUPTI replay of the incumbent, including kernel intervals and overlap by PDL source and consumer. Concurrent kernels divide each busy interval equally for attribution. The proposer prioritizes families using their attributed busy time and prior trial counts. The catalog gives each family a profile signal, an approach, a tradeoff and concrete patches. For example, the same normalized SSA row may be materialized globally, recomputed in each projection CTA, or produced by one CTA for its cluster. The solver checks live outputs, external users and tile dependencies for each possible fusion.

Screening uses uninstrumented CUDA graph events, shuffled candidate order per round and HF numerical checks on every replay. Promotion requires at least 1 µs of median paired gain by default and a positive one-sided 95% bootstrap lower bound, then another pass on a different prompt and replay order. Two further prompts qualify the published profile. Gates compare logits, final normalized hidden state, every layer's appended K/V, greedy selection and replay stability. The observer also runs a full-prompt HF comparison. Decode latency excludes prefill, JIT, checkpoint packing and graph capture.

Each run writes `report.md`, `history.json`, a loadable `profile.json` and compressed `evidence.json.gz` with the raw timing samples, correctness checks and CUPTI intervals. The round directories retain the emitted plans. Reuse the run directory and increase `--iterations` to continue within the same compiler and timing configuration. After changing the compiler, start a new directory with `--start-profile PREVIOUS_RUN/profile.json`.

Supply a data-only family list via another `--catalog`. Geometry keys such as `$qkv` resolve from the observed physical projection dimensions. An external optimizer, including a local Codex wrapper, can participate through `--proposer EXECUTABLE`. The executable receives one JSON request-file path as its argument and writes a JSON array in the catalog format to stdout. Its input includes the incumbent, history, profile, trace, SSA and plan paths. The run saves its returned suggestions before compiling them, so a resumed round reuses the original proposals.

The cluster regression captures ordinary pointwise → clustered normalization → ordinary pointwise at batches 1 and 3 under both CUDA and programmatic dependencies. Each replay changes inputs and poisons outputs. Kernel-specific occupancy checks report the requested size, device maximum and active cluster count. Sixteen-CTA launches use Hopper's nonportable opt-in. CUDA assigns CTAs to physical SMs. [NVIDIA Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#thread-block-clusters)

```sh
python tests/script/warp_evolution_check.py
na run python "$wf/inst_cluster_check.py" --output "$RUN_DIR/cluster-check.json"
```

The included executable `examples/observed_rows.py` illustrates the proposer protocol. It follows SSA uses of private normalized rows into tiled MMA regions, inspects the observed warp geometry and PDL overlaps, and proposes a shared-row or register-preload placement. To rerun the archived H100 comparison from its original 131-launch control, recover the starting profile and run the search with the recorded budgets.

```sh
mkdir -p "$RUN_DIR"
python - "$wf/results/inst-evolution-h100.json.gz" "$RUN_DIR/initial.json" <<'PY'
import gzip, json, sys
with gzip.open(sys.argv[1], "rt") as stream:
    run = json.load(stream)
profile = run["profile"]
profile["workloads"][0]["schedule"] = run["history"]["initial"]
with open(sys.argv[2], "w") as stream:
    json.dump(profile, stream)
PY
na run python "$wf/inst_evolve.py" --model "$SNAPSHOT" \
    --prefix-cache-dir "$RUN_DIR/prefix" --run-dir "$RUN_DIR/replay" \
    --start-profile "$RUN_DIR/initial.json" --catalog "$wf/inst-register-approaches.json" \
    --proposer "$wf/examples/observed_rows.py" --iterations 4 --width 7 \
    --seed 3203 --order-seed 1253 --screen 21 --confirm 41 --holdout 81 --warmup 7
```

## Profile progress-aware warp admission

The approach catalog covers fixed warp cohorts, bounded leads, and PAWS-style ready-role selection. Build the matched schedules from the existing 1B checkpoint with batch 1 and context 256. The checker uses nvcc and cuobjdump on the host. It compares each arm's instructions, operands, placements and connections after removing the newly introduced order metadata. It also checks the enclosed SASS opcodes. For a historical replay, supply the archived control with `--base-profile`. The results bundle contains this profile under `base_profile`. [Catalog](../../experiments/warp_factory/inst-warp-order-approaches.json) · [H100 evidence](../../experiments/warp_factory/results/inst-warp-order-h100.json.gz)

```sh
wf=experiments/warp_factory
out=.agentlog/warp-order-replay
python "$wf/inst_order_check.py" --config "$SNAPSHOT/config.json" --output-dir "$out"
python tests/script/warp_order_check.py
na run python "$wf/llama/check_order_handoff.py"
na run python "$wf/inst_tune.py" --model "$SNAPSHOT" --prefix-cache-dir "$out/prefix" \
    --proposals "$out/packet-probe.json" --observe-packet-order --fixture-seed 2003203 \
    --rounds 9 --warmup 3 --output "$out/readiness.json.gz"
python "$wf/inst_order_check.py" --config "$SNAPSHOT/config.json" --output-dir "$out" \
    --probe "$out/readiness.json.gz"
for seed in 2003203 2003204; do
    na run python "$wf/inst_tune.py" --model "$SNAPSHOT" --prefix-cache-dir "$out/prefix" \
        --proposals "$out/next-round.json" --fixture-seed "$seed" --order-seed "$((seed+501))" \
        --rounds 61 --warmup 8 --output "$out/next-$seed.json.gz"
done
```

The trace records whether every consumer warp has reached admission and whether its bulk transfer is complete. The elected loader accumulates four counts locally and writes once per CTA. The host checks that the counts cover every contested packet. Use the separate, uninstrumented randomized timing runs for selection. `next-round-decision.json` records the observations and why the compiler proposed those arms. `incumbent` in the packet sweep is the free-running two-slot ring with the same four compute warps and one loader. `selected` is the existing full-decoder profile. `progress-profile.json` can be passed directly to `inst_bench.py --schedule-profile`. To expose all four families to the general optimizer, add `--catalog experiments/warp_factory/inst-warp-order-approaches.json` to `inst_evolve.py`.

## Profile and resume Qwen4 FP8

Use the [Qwen4 procedure](../../experiments/warp_factory/qwen4/README.md) from the repository root. The demo uses a local checkpoint directory containing all 33 safetensors shards and the compatible tokenizer. The in-tree report contains no model tensors.

1. Run `python tests/script/warp_qwen4_check.py` to resolve archived layouts against the current SSA and verify that the next epoch can propose novel candidates. Add `--gpu` under `na run` for FP8, grouped key selection and ordered PV checks.
2. Copy the validated report into `.agentlog/` before using `python -m qwen4.tune --resume --reprofile` with the same model, GPU, lengths and capacity. New launches are checked against actual register and shared memory residency. The search file is resumable after each epoch. Continuing invalidates its deployment selection.
3. Run `python -m qwen4.validate` under `na run` with a fresh seed and separate output. Inspect `validation.measurements`, `validation.reference` and any experimental reduction separately. Use only the new validated file with the demo's `--policy`. Keep prefilling, snapshot restore and the first output outside decode timings.

### Run Qwen4 to a plateau

Use `qwen4.converge` for repeated CUPTI feedback and paired confirmation against the current winner. Use `--resume` after interruptions and `--resume --extend` to test untried neighbors after a stop. Keep the original parent file intact. Check both `cases.*.stop` fields, then run `qwen4.qualify` with another seed to produce a deployable policy. Check `validation.indexed_short` as well as `validation.measurements` because large allocations maintain index state even before sparse selection.

Run the three `tests/script/warp_qwen4_compare.py` invocations from the [benchmark procedure](../../experiments/warp_factory/qwen4/README.md#matched-vllm-run) sequentially in one allocation. Use `qwen4.compare` to validate UUID, checkpoint and prompt hashes and summarize median latencies and common token prefixes. The engine comparison uses wall time. Keep it separate from the same-runtime CUDA-event comparison. Test GPU kernels, policy history and the benchmark archive together with `na run python tests/script/warp_qwen4_check.py --gpu`.

### Recheck full-window Qwen4 placements

Follow the [full-window procedure](../../experiments/warp_factory/qwen4/README.md#full-window-scheduling). Keep the same ordered prefix list. Adding an intermediate length changes later prompt hashes. The bank stores appended KV and index rows plus private recurrent state. The next text ID comes from the prompt during prefill and from the model at the measured prefix.

* Run both `warp_qwen4_check.py --gpu` and `warp_qwen4_flow_check.py --gpu` under `na run`. Use `warp_qwen4_window_check.py` to force early and late rejections and check the state after recovery.
* `warp_qwen4_flow.py` supports `--through`, `--resume`, `--resume --extend` and `--warm`. Transfer only schedules when the CUDA emitter changes. A checkpoint with pending groups has no deployable validation. Inspect `qwen4.flow_report` for signed trial costs.
* Use `--exchange --warm` with the same length groups to test common cuts, borrowed schedules and independent widths at ready sets. Extend after a plateau to isolate differences between global placement options. In `flow_report --timeline`, idle is the time outside all kernels. Concurrent intervals count more than once in summed duration.
* For Qwen4, start the `--replicas` controls and `--probe ranks` search from the same indexed parent. Save the first plateau before `--resume --extend` and use that snapshot for `--interactions`. Pass both control files to the next search with repeated `--trials` flags. Resume checks their digests. Use `--warm` to move schedules across emitters, then rerun the controls. Test scratch poisoning, tied routing scores, all four history positions, queue drain and exact logits before accepting a change.
* Run `warp_qwen4_connections.py --stripes` or `--masks` against `inst-qwen4-ownership-h100.json.gz`. The earlier `--spans` controls use `inst-qwen4-exchange-h100.json.gz`. Check exact logits and counter reset. Read the named controls first, then run `python -m qwen4.flow_report --incumbent` on the paired file to separate changes in worker count from dynamic scheduling. Adding paired medians can give the wrong result.
* To search a new family without excluding competitors, set `--probe` to the proposal kind and size the first screen for twice the desired number of variants. The mask run starts from `inst-qwen4-stripes-h100.json.gz` with `--probe mask --width 12`. Use `flow_report --placements` for the configuration counts after crossover. Run the scan and sparse-index tests across 2051/2052 tokens, 8192/8193 groups and the largest partial tile.
* On a plateau, `--resume --extend` freezes the accepted peer schedules and revisits small field edits around promising measured schedules. Confirm the saved peer policies against the recorded promotions at `isolate_from`. The search version covers the CUDA emitter. Record the optimizer revision and seed separately when comparing search algorithms.
* Use `warp_qwen4_connections.py` with the previous policy and inspect `flow_report` on its output. Match worker count and CTA width for queues, and match term count and conversion order for handoffs. Keep test-only snapshots outside GPU memory when measuring a full cache with multiple exact packet layouts. Rewind before recording the start event.
* Compare direct and verified decode separately. Use identical GPU UUIDs, prompts, output counts and maximum draft sizes for the verified pair. Preserve both raw per-round samples and generated IDs. Decode starts after the first token. Check ordinary text alongside repeated templates because suffix matching changes the number of model evaluations.
* For an overlap hypothesis, use `warp_qwen4_signals.py --trials <paired report> --arms <names>`. It includes the immediate controls and checks the prior logit qualification. Timing comes from the uninstrumented pairs. Compare the signs before treating increased CUPTI overlap as useful work.
* Use `warp_qwen4_layout.py --tile-widths` to compare cross-position layouts by replay width. Check `resized` in the benchmark for widths changed after compilation. The layout benchmark releases single-position graphs and their packet allocations after saving references to leave space for private state. Check private history rows and test the winning layout as an isolated build. The measured unit here is a graph replay. Only the engine comparison divides by the number of emitted tokens.
* Run `python tests/script/warp_qwen4_flow_check.py --archive` to recompute the archived comparisons, promotion tests, backend hash and accepted counts. Use `qwen4.flow_report --queues` to separate one and several striped queues.
* For the reduction search use `--axes` on the previous indexed parent and pass that report to `warp_qwen4_flow.py --trials ... --probe axes`. Save a copy before the restart. Use `--coupled` on that copy to check if the ownership and queue costs persist. Retain the paired controls, the device UUID and the digest of the input schedules. Trace the same arms and controls on the same GPU as the corresponding timed experiment.
* After changing an index representation, run `warp_qwen4_columns.py` with the previous policy and a canonical causal prefix bank. It measures both graphs with one physical cache, converts the live prefix outside each event pair and checks every decode logit. Test the pool and score stages individually and repeat `warp_qwen4_window_check.py` across the dense-to-sparse transition and maximum position.
* For a last-region crossover between schedules with the same assignments, `warp_qwen4_connections.py --isolate` uses the saved pre-restart peer to time individual and combined field changes. `warp_qwen4_exposure.py` saves compact CUPTI intervals for both policies. The archive check recomputes the union and the per-group totals.

### Repricing a Qwen4 partition

* Use the [two-search recipe](../../experiments/warp_factory/qwen4/README.md#reproduce-warp-placement-and-cross-cut-prefetch). Save the first plateau before `--resume --extend`. `--tiles` uses the preceding indexed policy. `--issuers` measures the indexed policy at the first plateau. The second search starts with the post-restart schedules. Regenerate trials whenever the emitter hash changes.
* Hold packet count, warp assignment and worker cap fixed when measuring the incremental cost of ticket acquisition. Compare the capped cyclic grid to full dispatch separately. For hints, hold the issuer set fixed and vary the physical representation before changing stripe order or SM coverage.
* Use `warp_qwen4_flow_check.py --gpu` for rank ties, poison/replay, subgroup and mask crossover tests. The archive check regenerates control assignments from the matching parents. Check `options_for_window` against the saved verifier layout after any change to global options, including the ballot layout.
* To separate a restart promotion with unchanged ownership, `--factor-restart REGION` times all subsets of changes to placement families, individual projection widths and the other launch options. Check the `dense` field. This mode drops inactive sparse selection only when the longest prefix plus all tested steps is at most 2051.

* Follow the [movement and register recipe](../../experiments/warp_factory/qwen4/README.md#reproduce-the-movement-and-register-searches) to reprice issue slots, compaction and worker allocation, then register budgets on the changed graph. Run `--registers` against the saved first plateau. Its digest should match the peers in the restarted movement search. Use the final movement winners to start the register search.
* Check `resources` for emitted register counts, local bytes and occupancy after each edit. Compare `signals` to the matching paired timing control, including the cyclic worker cap for queue arms. A longer overlap interval can include stalls. Promote only after whole-decode confirmation, then run the wall-time comparison and `warp_qwen4_flow_check.py --archive`.
* Save the first register plateau for `--queue-costs`. Keep the same cyclic worker count when varying the number of queues or static waves. With all jobs assigned offline the loop still pays for terminal claims. For a deployable result, pair the full candidate against uncapped dispatch directly.

### Recheck register and memory placement on Qwen4

* Follow the [grid](../../experiments/warp_factory/qwen4/README.md#reproduce-the-grid-and-register-search) and [read](../../experiments/warp_factory/qwen4/README.md#reproduce-the-read-policy-search) recipes, then run the [joint search](../../experiments/warp_factory/qwen4/README.md#reproduce-the-joint-search). `--waves` starts from the last deployed region of the register search. `--reads` uses the last pre-exchange peer of the grid search. For each next search use the final post-exchange policy for both `--parent` and `--warm`.
* Run `python -m qwen4.flow_report --resources` on the paired wave archive. Compare occupancy, grid wave count and latency for the same entry points. Use `--incumbent` to compare directly with full dispatch. Medians of nested differences need not add.
* Rebuild the verification layout after changing the emitter or the longest region's window options. Test the three load policies, ragged tiles, ties, and scratch drainage with `warp_qwen4_flow_check.py --gpu`. Run the archive check after the wall measurements, including exact continuation comparison with the preceding policy.
* `--factor-first REGION` prices the first promotion before exchange. Use `--factor-restart REGION` for the first one after exchange. Compare each subset against both the initial assignment and the full promotion on paired replays. Check that all groups together exactly reconstruct the promoted placement.

### Reprice a Qwen4 dependency

* Follow the [handoff recipe](../../experiments/warp_factory/qwen4/README.md#reproduce-the-handoff-search) for `--timing`, matched traces and `--probe announce`. Use the same parent, target device and emitter for the controls and interval traces. Compare each CTA, arrival or cluster edge with the split arm of the same width. Compare each queue with its cyclic cap and with uncapped dispatch.
* Run `warp_qwen4_flow_check.py --gpu` to check ragged key loads, round-trip counters, cluster storage lifetimes and logit equality. Check `--archive` after updating the engine comparison and verifier layouts. Use the digest of the final policy when publishing fresh exposure profiles.

* Use the [cutoff recipe](../../experiments/warp_factory/qwen4/README.md#reproduce-cutoff-refinement) to isolate CTA-local scans from publication by the last worker. Validate the crossover inside a replay. With `--marginals REGION`, check both the isolated edit and the full plan minus that edit. The latter measures removal, so reverse its sign for the cost of adding the edit last. Compare those paired costs to fresh wall measurements across the entire range.

### Qwen4 launch binding

* Use the [launch binding recipe](../../experiments/warp_factory/qwen4/README.md#reproduce-the-launch-binding-search) for `--bindings REGION` and `--bind-sites REGION`. The latter compares a generated dispatch to the incoming launch before changing its arguments. Run `qwen4.flow_report --relative-to ARM --resources` to compare two placements on the same samples. Use the matched uncapped grid as well as the capped cyclic grid when evaluating queue costs.
* Check `warp_qwen4_flow_check.py --gpu` for a fixed launch with variable positions, tied scores and counter drainage across both sides of a cutoff. Validate the selected schedule and its verifier layout with the same emitter. Preserve the previous binary's wall samples when comparing search generations.

### Reprice shared rank work on Qwen4

* Follow the [warp team search](../../experiments/warp_factory/qwen4/README.md#reproduce-the-warp-team-search). Use `--teams REGION` to test the same independent rows with private lookups, local publication and an atomic arrival upstream. Run the two trace collections on the matching timing devices.
* Check `--interaction overlap tail joint` on each trial file. Compare the same queue against both its worker cap and the original direct grid. Inspect the raw samples before treating a change as useful. Replay the combined candidate through the full optimizer and its restart.
* `warp_qwen4_flow_check.py --gpu` covers tied scores, slot reuse, different lookup widths and both barriers. After a new emitter, recheck ordinary and verified outputs and run `--archive` against the matched measurements.
* After a plateau, use `--resume --extend --reprobe FAMILY` to include new proposals in the first screen while preserving measurements. To check a winner against the pre-exchange policy, use `--isolate-region REGION` with the same prefix bank. For two changed fields compare both individual edits and their combination with `flow_report --interaction`.

### Check the Qwen4 greedy output contract

* Use the [greedy search procedure](../../experiments/warp_factory/qwen4/README.md#reproduce-the-greedy-output-search) and the original full-projection report as parent. After a restart, check that each region has enough new rounds to plateau. Run the matched controls in a separate output file.
* Run `python tests/script/warp_qwen4_greedy_check.py --archive` and, on Hopper, `na run python tests/script/warp_qwen4_greedy_check.py --gpu`. The archive check recomputes promotion decisions, checks queue counters against the static assignment and compares each complete continuation with the full-logit archive. The GPU check forces overflow of the offline wave, queue reuse, ties and nonfinite activations.
* Measure synchronized wall time with the selected `--policy` and the same prompt bank and GPU UUID as vLLM. Keep prefill and the first generated ID outside timing. Use the full-logit decoder to validate bounds and exact IDs outside timed replays.
* After [revisiting packet access](../../experiments/warp_factory/qwen4/README.md#reprice-packet-access-and-check-prompt-sensitivity), use `warp_qwen4_greedy_transfer.py` on the same device to test new endings on causal snapshots before publishing. Retain the unmodified search for restarts. Install the qualified report for both wall comparisons and check that `--full-logits` produces the same IDs across a region boundary.

### Recheck issue phases and input-dependent scheduling

* Follow the [Qwen4 pipeline procedure](../../experiments/warp_factory/qwen4/README.md#replay-the-pipeline-search). Keep the qualified packet policy intact. Search disjoint regions separately if useful and merge their checkpoints before refining the long region.
* Run `python tests/script/warp_qwen4_pipeline_check.py --archive --wall` and `na run python tests/script/warp_qwen4_pipeline_check.py --gpu`. The GPU check covers partial score groups, both register lifetimes, dispatch at both sides of the cutoff, ties and exhaustive fallback. Check every prompt ending before accepting the lower-width scan.
* Compare the published policy with the archived vLLM samples on the same UUID. A CUDA event win during search is insufficient for a wall-time latency target. Recheck all decoded IDs against the original full projection.
* Follow the [joint search procedure](../../experiments/warp_factory/qwen4/README.md#replay-the-joint-search) for the deployed Qwen4 policy. Run `python tests/script/warp_qwen4_joint_check.py --archive --wall` for the archived decisions and paired engine sweeps.
* Run `na run python tests/script/warp_qwen4_joint_replay.py --model "$model" --prefix-bank "$bank"` to check physical hint addresses and rewind a real prefix before each switch. Compare per-step IDs and bounds against full logits, then compare recurrent state and appended KV and index rows after both single-step and batched replay. Keep diagnostic logits on the host at full capacity.
* Check each final control with `qwen4.converge.confirmed(rows, key, gain)` before reporting convergence. Use the region's configured gain and repeat any qualifying change on the same input set, including extra endings where applicable. Resume incomplete searches on the same GPU per region. A budget stop has no deployment validation.

### Check the Qwen4 instruction scheduler

Follow the [instruction search procedure](../../experiments/warp_factory/qwen4/README.md#replay-the-instruction-search). Run the CPU checker and the H100 stream tests before a campaign. Verify cold-load latency after cache displacement. Keep a separate result per region, including exclusions for duplicate executable programs. Check the merged archive before using it in the demo. Run `warp_qwen4_joint_replay.py` on the deployment and separately with `--stress-links` to test grouped tails even if the winner uses one-step replay. Compare synchronized wall runs on one GPU and check full-projection IDs separately from vLLM agreement.

The checked Qwen4 instruction report is `experiments/warp_factory/results/inst-qwen4-schedule-h100.json.gz`. Use `--policy` for this report. The demo retains the joint default because the fresh full-window measurements were effectively tied.

### Check full-logit lane lowering

Run `python tests/script/warp_qwen4_network_check.py` for coverage and storage hazards. On Hopper, run it under `na run` with `--model "$P"` for intermediate tensors, tie cases, synthetic cache boundaries and teacher forcing. Repeat with `--prefix-bank "$X/bank"` for causal prefixes through 1,048,511 positions. Use `--output` for token and digest records. This is a numerical check. Use the separate benchmark to time a deployment. Include `warp_qwen4_stream_check.py` when changing staging, especially its overlapping 32-row and 64-row guards.

Use [the full-graph campaign procedure](../../experiments/warp_factory/qwen4/README.md#replay-the-full-graph-search) for `--network`. Keep the four regional outputs from the same backend digest. Validate the incoming search report before using a span map. The 4,096-position H100 check exercises the private histogram reset, and the CPU check covers the offending interfaces at 308, 654 and 3422. A correctness failure invalidates that candidate. After fixing its contract, rescreen the changed search space. Only the deployment comparison uses synchronized wall latency.
