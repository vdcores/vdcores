# Qwen4 FP8 text decode on Hopper

This is a batch-one WarpFactory backend for [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e). It runs the text decoder, including the learned n-gram table, on a single H100. Vision and the separate multi-token prediction head are outside this graph. The checkpoint uses E4M3 routed experts, an E4M3 n-gram table, BF16 dense projections and FP32 recurrent state.

See the [measured decode timings and connection costs](RESULTS.md) for the comparison with vLLM. To continue from the latest measurements, [replay the full-graph search](#replay-the-full-graph-search).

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

The demo takes raw text. It preallocates enough positions for this request or accepts `--capacity` through 1,048,576. It prefills sequentially by default. With `--verify-window 8` it evaluates eight known prompt positions together where possible and finishes the remainder sequentially. The timer starts after the prompt produces the first output. The ordinary fixed-count path has no host token reads inside the timed loop. Omit `--ignore-eos` to check the end-of-turn and end-of-text IDs on the host each step. Pass `--split` to use the control. A larger cache than 2051 positions includes index maintenance from the first token.

## Full-window scheduling

The underlying [full-window policy](../results/inst-qwen4-flow-h100.json.gz) runs one position at a time. A short request reserves at least 2052 physical rows for this policy so that its program counters refer to the same indexed SSA at every length. Application limits still apply. Cached positions below 2051 maintain the compressed keys needed after the transition. A graph whose entire interval is dense can omit selection.

`--verify-window 8` enables a separate greedy decoder. It proposes continuations of suffixes up to eight tokens long from the latest 4096 IDs. A single-token match needs two previous occurrences. At low confidence the decoder calls the ordinary graph. A wider run computes exact model outputs for the proposed positions, including the known first input. It accepts matching drafts and one model prediction, then commits the recurrent state at that position. The emitter shares immutable weight packets among positions, versions recurrent writes and redistributes independent tiles across CTAs. An independent position can read the most recent writer of each convolution slot directly. True recurrent updates stay in order. The protected cache prefix remains unchanged. Later appends replace rejected tail rows before any read. Host proposal, verification, rejection and commit are in the decode time. Report this as time per **emitted** token. It depends on the data and can exceed ordinary latency.

| Measured signal | Search action | Cost to check |
|---|---|---|
| A loop leaves memory latency exposed after independent compute has issued | Hold the next trip’s packed keys while working on the current FP32 fragments. Move expansion of the repeated query outside the loop independently. | A larger register footprint can cut residency. Test the same team with lookahead disabled. |
| A weight hint arrives too early to help the dependent grid | Move the issue across an existing instruction or to a later trip. Vary warp count, byte coverage and issuing SM parity separately from the PDL trigger. | The hint can displace current reads. It cannot satisfy a real dependency. |
| The exact queue grows on a new input | Test a different basis, precision and activation-dependent dispatch. Reprice static work before the first queue claim, queue striping and local compaction under the changed distribution. | The activation norm predicts cost imperfectly. Check the worst prompt regression and every logit bound. |
| Moving a shared-memory reader breaks a shorter schedule | Rotate all members of its named-barrier group and preserve the set of partial sums. | A placement with no intermediate shared array can hide a missing join. |
| An invariant setting leaves unused branches, shared arrays or registers in an emitted grid | Compile different subsets of the fixed arguments into that grid. Compare the same placement with runtime dispatch. | Launch replacement, code size, register allocation, residency and the full decode time |
| A large read has little reuse and competes with activation data | Vary L1 allocation and streaming eviction per read port. Try an earlier L2 hint for future iterations. | Additional memory traffic, live registers and cache pressure on other warps |
| A grid has fewer CTAs than can reside on the device | Budget registers for the number of resident CTAs needed to preserve its wave count. Test individual and combined changes. | Extra live values may delay a dependent launch even if the wave count stays fixed |
| Many lanes update the same output counts | Compare direct global updates, a separate reduction and CTA-private bins. Place prefix calculations across warp lanes independently. | Global contention versus CTA barriers, publication traffic and reduced residency |
| A shared reduction feeds several independent dot products | Replicate the producer with each row tile, keep the local edge in shared memory and vary which subgroups can proceed independently | Repeated arithmetic and live weight registers versus launch and synchronization time |
| Several tiles need the same rank key | Move key formation to the writer, distribute activation words across lanes and overlap them with rank selection | Local rank work versus global arrival cost, plus the tail from extra tiles |
| A sparse gather leaves most readers idle | Transpose ballots to use more threads and reduce prior warp totals with an integer warp reduction | A full cache requires all mask columns. Time short and long inputs separately |
| A later load can start during a neighboring fold | Vary placement around the acquire and shared-memory barrier, issuer lanes, target and byte budget | Earlier traffic can compete with demand loads |
| Register use limits independent loads or causes spilling | Recompile each emitted launch with ceilings near the measured allocation and CTA residency changes. Combine independent limits within a cut | Local traffic, fewer active CTAs and slower overlap with the following grid |
| Sparse candidates concentrate on a few workers | Compare ballot handoff with local compaction and parallel pair gather | Extra writes and scratch storage versus serial final gather |
| Prefetch traffic competes with demand reads | Change issuer warp, CTA order, request size, SM parity and encoded target | Cache pressure, missing stripes and redundant requests versus latency hidden |
| Computation in one lane serializes several independent terms | Split the terms between warps and reconstruct the ordered FP32 fold. Change the distribution of contiguous terms and which values stay in registers. | More shared traffic, register pressure and incomplete rows at the CTA boundary. |
| A pointwise consumer reads separated pairs of producer rows | Co-locate each pair and complete the gate in the producing CTA. Move the second branch ahead of the next dependency wait when it becomes independent. | Eliding a global output needs exclusive readers. Atomic arrivals and private rank calculations have different costs. |
| A coalesced vector load needs several shuffle reductions | Change the physical output columns of the earlier stores and reduce the high bits in registers. | All readers and restored prefixes must agree on the representation. |
| Two ordered folds have a private intermediate | Factor the first reduction into consecutive warp work and parallel K groups. Move all contributors to one CTA or publish partial tiles to a global consumer. | Lost parallelism, live registers, synchronization scope and intermediate traffic |
| A short branch has no data dependency on a longer one | Assign it independent CTAs, a subset of the same warps, or one to four disjoint warps per CTA. Vary publication scope and tile order separately. | Idle lanes, registers per block, barrier participants, load imbalance |
| Some operands already exist at a launch cut | Move loads, unpacking or a prefix of the arithmetic ahead of the PDL wait. Respect outstanding writers and postpone a forwarded trigger when needed. | Longer register lifetimes and delayed overlap with downstream readers |
| A successor consumes disjoint row intervals | Split the SSA ranges at reader endpoints. Move slack between earliest and latest legal issue. Place independent jobs on any warp of a common CTA. | Extra traffic, partial CTAs, pressure on the longest path |
| Separate loads feed an ordered scalar reduction | Assign contiguous terms to independent warp streams and pass only the FP32 accumulator. Vary group size, terms, conversion and broadcasts. | Registers, named barrier slots, unproductive lanes on short tails, atomic polling |
| A projection repeatedly streams immutable BF16 | Sample exponent bands over the entire shape group. Try exact packets, with register unpacking before or after dependency acquire. | Escape traffic, remaining HBM capacity, unpack instructions and residency |
| Context specialists reach different local optima | Exchange assignments over the union of their instruction footprints. Rebuild intervals from ready warp ranges with a distinct CTA width per level. | Incompatible ports, changed register use, missed interactions between ranges |
| A short projection leaves resident slots free | Try private loads, shared asynchronous loads with partial or disjoint warp teams, and double buffering. | Shared storage, named barriers, lost residency |
| A weight packet has no preceding dynamic writer | Advance a register load or issue a bounded L2 hint from earlier work, including the prior token. | Register lifetime, cache pollution, duplicate SM hints |
| An independent branch pushes the grid into another wave | Split its rows across the cut. Keep the late rows in the CTA completing the next fold. Issue them before packet loads, after the loads or after the PDL wait. | Compare measured residency, the cost of extending register lifetimes and the global stores avoided |
| Many heads share a key or a fold rereads temporary scores | Vary both register tile axes, the order of independent transpose jobs and the number of copies computing disjoint output ranges. | Key reads, exposed parallelism, repeated reductions, register pressure |
| A reduction ends with many CTA arrivals | Batch several masks per arrival. For small inputs, publish warp ballots once and scan their counts in a CTA. | Worker count versus counter contention and the register cost of retaining masks |
| A short pure expression ends in a global store and many readers | Move copies to individual consuming warps or CTAs. Retain one owner for each state mutation. | Repeated arithmetic and input reads versus arrivals and traffic for the intermediate |
| A reduction leaves lanes idle | Contract the bottom levels of the tree into each lane and assign independent rows to subgroups. | Arithmetic per lane and unchanged accumulation order versus fewer active warps |
| Several logical launches have disjoint writes | Rebuild ready sets from operand intervals. Interleave unrelated projections and cache updates on one grid. | Common block shape and synchronization may hurt one side |
| A successor is ready before a whole grid finishes | Publish per-tile arrivals and let the final producer run the consumer. Also test PDL and independent launches. | Fan-in, counter traffic and launch overlap |
| Successive phases have different job counts | Compare static assignment, cooperative barriers, atomic rendezvous, and one or several striped queues. Vary ticket size and the number of waves issued offline. | Cooperative grid limit, queue contention and drain time |
| Sparse selection scales with unused capacity | Score live keys. Search lane width, grid and histogram geometry. Refine the winning bin with two 9-bit passes where possible. | The overflow path preserves exact top-512 order and ties |
| Repeated suffixes are predictive | Verify several positions, vary packet sharing, and fall back to ordinary replay on weak evidence. | Wasted work on rejected suffixes and recurrent state storage |

The adapters in `stripe.py`, `span.py`, `tiles.py` and `ready.py` supply read footprints and legal collectives. The range scheduler uses intersecting storage intervals, including overwrite hazards. `flow.py` checks early read hazards over an entire PDL chain and lowers mixed placements. Only bounded cooperative grids use spinning rendezvous. Per-tile continuations never spin. Dynamic queues distribute independent jobs within a phase. SM IDs are advisory for prefetch. Device primitives, supported layouts and host calls still constrain the set of possible cuts.

### Reproduce the greedy output search

The demo defaults to the [qualified greedy schedule](../results/inst-qwen4-joint-h100.json.gz). It publishes the next ID and cursor without materializing every logit. Use `--full-logits` to retain the complete BF16 projection. `--verify-window` uses that full projection for its single-position fallback. Passing a previous `--policy` without a selector also keeps the full projection. The ordinary `Decoder.install` API is unchanged. A caller using `selection.install` with a greedy report must consume IDs only. Its internal logit buffer is scratch and has no defined output.

[greedy.py](greedy.py) recognizes a private 2048-wide BF16 projection feeding stable argmax and token publication. It replaces that subgraph after checking instruction ownership and the output contract. The scheduler reuses the prefix policy and can remove its final prefetch or redirect it to the new storage. [greedy.cuh](greedy.cuh) separates the following work.

1. Prepare one or two signed byte digits per activation. A successor can issue immutable row reads before waiting on the activation through PDL.
2. Score all rows with integer dot products. Vary the code width, memory access policy, rows per warp and warps per CTA. Each row also gets a conservative upper bound.
3. Elect one representative per strided subset. Compute each representative with the original FP32 dot and BF16 rounding. An atomic maximum gives an attainable threshold. The high 32 bits order the score, the low 32 bits favor the smaller ID. Signed zeros tie.
4. Recompute every row whose upper key can still win. Compare a static interval per warp, sharing masks in a CTA and global compaction into one to eight striped queues. The queues count every survivor via warp ballots and atomic reservations. A graph edge publishes the complete lists. Workers can process an initial number of entries by rank, then claim the remainder by atomic tickets. No capacity cutoff drops candidates.
5. Combine the exact result with the threshold. Publish the ID and optionally advance the history in the same launch.

#### Why the screen can skip a row

For the actual BF16 operands `x,w`, let `x′,w′` be the integer encodings multiplied by their stored FP32 scales, with `E = ‖w − w′‖₂` and `N = ‖w‖₂`. The triangle and Cauchy–Schwarz inequalities give

```text
|x·w − x′·w′| ≤ ‖x‖₂ E + ‖x − x′‖₂ (N + E).
```

The fit only changes the tightness. The encoder measures the actual residual in FP64. Signed byte pairs reconstruct integer activations up to 16,000 exactly. Even twice the uncentered product sum is at most `2 × 2048 × 15 × 16000`, within signed 32-bit range. The DP4A estimate converts the centered integer once and applies the scales.

For normal-range arithmetic the original dot has at most four FP32 fused multiply-adds, one pair sum, eight fragment adds and five shuffle adds along a path. Its absolute rounding error is bounded by `γ₁₈ ‖x‖₂ N`, with `γₖ = ku / (1 − ku)` and `u = 2⁻²⁴`. The device residual uses a fused subtraction with the same stored scale. Each nonnegative squared sum has at most eight local terms and two five-step trees. Including the square root, scale conversion, metadata cast, estimate and final additions, even a 128-rounding allowance is below `2⁻¹⁰`. The implementation adds `2⁻¹⁰ (‖x‖₂ + ‖x − x′‖₂) (N + E)` and an absolute `1e−10` for tiny terms before monotone BF16 rounding. The encoder rejects nonfinite weights and magnitudes above 1024. Nonfinite activations or magnitudes above 2³² force exhaustive refinement. These bounds apply to this reduction tree, storage and accumulator width. Recheck them when changing any of those.

#### Search and validate

Use the [causal prefix bank](#prefix-preparation-and-earlier-full-window-passes). The search replays 12 decoded steps three times per screen and 64 steps five times per confirmation. It checks activations and bounds against the full projection outside timing. Three rounds without a confirmed improvement stop a region. The explicit restart exchanges placements across regions and retains the measured history. To repeat just the matched controls, point `--controls` at the shipped greedy schedule.

```bash
export model
export bank="$PWD/.agentlog/qwen4-full/bank"
export out="$PWD/.agentlog/qwen4-greedy"
mkdir -p "$out"
python tests/script/warp_qwen4_greedy_check.py --archive
na run bash -eu <<'RUN'
python tests/script/warp_qwen4_greedy_check.py --gpu
tune=(python tests/script/warp_qwen4_greedy.py --model "$model" --prefix-bank "$bank")
"${tune[@]}" --output "$out/search.json.gz"
"${tune[@]}" --output "$out/search.json.gz" --resume --extend
"${tune[@]}" --controls "$out/search.json.gz" --output "$out/controls.json.gz"
bench=(python tests/script/warp_qwen4_compare.py --engine warp --model "$model"
    --capacity 1048576 --rounds 3 --steps 64 --policy "$out/search.json.gz")
"${bench[@]}" --prefix-bank "$bank" --output "$out/warp.json" \
    --lengths 16 256 1024 2048 4096 8192 16384 32768 65536 131072 262144 524288 786432 1048511
"${bench[@]}" --text-prompts experiments/warp_factory/qwen4/holdout.json --output "$out/text.json"
RUN
```

Compare these with the ordinary `--ngram 0` vLLM runs from the full-window comparison below. `python -m qwen4.compare` validates the device UUID, checkpoint, prompt hashes, interval and sampling mode. For the measured effect of each connection and the actual number of ticket claims, see [greedy queue controls](RESULTS.md#greedy-queue-controls).

### Reprice packet access and check prompt sensitivity

[repair.py](repair.py) revisits the access pattern of losslessly packed BF16 row reductions. Each packet contains four pieces in a 256-column tiling. Restoration normally alternates between two packets. A paired traversal restores indices 0, 2, 4, 6 then 1, 3, 5, 7. The sequential dot still consumes indices 0 through 7 in order. Exceptional records can use normal, global-only or streaming loads independently of the main weight stream. Each of the two reductions with one or two 2048-column pieces per row has its own register budget. The pass reuses the original trigger, wait, operands and output ownership.

The second search takes the first greedy report as its seed, includes both packet shapes and changes them alone and together with PDL, queue striping and screen width. It screens six proposals at a time in two shuffled blocks of 16 steps. A restart exchanges assignments across regions. The [transfer check](../../../tests/script/warp_qwen4_greedy_transfer.py) reuses the same compiler and confirmation rule. It appends each of five text endings to the 524,288 and 1,048,511 token causal prefixes and times 32 new decode steps, excluding the added prompt work. It also retests the three ordinary long cases with 64 steps. It compares competing layouts on all 13 cases and records both the initial search choice and the deployed choice. These text endings are qualification inputs.

Run these steps in the environment and on the device used for the first search. Set `seed` to the shipped greedy schedule or your own qualified search output. The second search, qualification and synchronized benchmark should share the same GPU UUID. Use `--resume --extend` with the saved search to continue, then run the transfer check again.

```bash
export seed="$PWD/experiments/warp_factory/results/inst-qwen4-greedy-h100.json.gz"
export model bank out
na run bash -eu <<'RUN'
tune=(python tests/script/warp_qwen4_greedy.py --model "$model" --prefix-bank "$bank"
    --refine "$seed" --width 6 --seed 73651 --steps 16 --repeats 2 --output "$out/packet.json.gz")
"${tune[@]}"
"${tune[@]}" --resume --extend
python tests/script/warp_qwen4_greedy_transfer.py --model "$model" --prefix-bank "$bank" \
    --search "$out/packet.json.gz" --output "$out/deploy.json.gz"
bench=(python tests/script/warp_qwen4_compare.py --engine warp --model "$model"
    --capacity 1048576 --rounds 3 --steps 64 --policy "$out/deploy.json.gz")
"${bench[@]}" --prefix-bank "$bank" --output "$out/packet-warp.json" \
    --lengths 16 256 1024 2048 4096 8192 16384 32768 65536 131072 262144 524288 786432 1048511
"${bench[@]}" --text-prompts experiments/warp_factory/qwen4/holdout.json --output "$out/packet-text.json"
RUN
```

### Check the complete instruction graph

[network.py](network.py) imports all 3,504 indexed actions. The numerical definitions are in [fragments.py](fragments.py) and [lane_ops.py](lane_ops.py). [The partitioner](../inst_network.py) sees lane values, storage hazards, tile extents and resource costs. It groups connected values to favor registers, packs independent ready work and permits cuts inside those groups. The two-step graph tracks conflicting reads and writes across iterations, including in-place recurrent state, the cursor, history and reused scratch. The compiler keeps a full-grid dependency when it cannot prove two views are identical.

Run the following from the repository root with the prepared model and prefix bank. The last command writes a report that can be checked against the [H100 results](../results/inst-qwen4-network-check-h100.json).

```bash
python tests/script/warp_qwen4_network_check.py
na run python tests/script/warp_qwen4_stream_check.py
na run python tests/script/warp_qwen4_network_check.py --model "$model"
na run python tests/script/warp_qwen4_network_check.py --model "$model" \
    --prefix-bank "$bank" --output .agentlog/network-check.json
cmp .agentlog/network-check.json experiments/warp_factory/results/inst-qwen4-network-check-h100.json
```

The H100 check used four decode steps per causal prefix. It compared all 248,320 BF16 logits after every single step and at each pair boundary for PDL. It compared history, cursor, final activation, recurrent state and appended cache rows after four steps. All 14 lengths passed. The small-cache test also compared 1,288 intermediate outputs for each of two warp layouts against the split decoder. This establishes numerical agreement on the tested inputs. The graph here is a full-logit control. Performance and agreement with vLLM require separate measurements.

### Replay the full-graph search

The search uses the full lane graph to generate local alternatives inside the optimized greedy decoder. [search_graph.py](search_graph.py) derives external interfaces from the operand graph, including lifetimes of private scratch in the split ABI. Replacing a histogram consumer alone would leave counters for the next layer. The producer and consumer can be replaced together, with any legal internal cuts. The greedy projection and its commit are a separate output contract. The existing movement, iteration and registered implementation proposals compete in the same loop.

[inst_demand.py](../inst_demand.py) estimates per-pipe demand, issue load by scheduler partition, traffic for CTA and cluster exchanges and shared landing space. These estimates use calibrated throughput and the proposed layout. They are distinct from hardware performance counters. CUPTI provides launch intervals and the CUDA runtime reports compiled resource usage. Screening rotates two lengths per region, retains alternatives from multiple families and revisits losing structures. Confirmation uses all lengths in the region. The longest region also tests extra prompt endings before a promotion.

Run from the repository root after preparing the same weights and prefix bank used in the numerical check. The following creates a separate child report. A run interrupted during a round can restart from the last completed round by passing `--resume` on the same GPU. If device memory is tight, the benchmark restores snapshots from the host before recording the start event.

```bash
export CUDA_HOME="$CONDA_PREFIX"
export PYTHONPATH="$PWD/experiments/warp_factory${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
parent=experiments/warp_factory/results/inst-qwen4-schedule-h100.json.gz
out=.agentlog/qwen4-network
mkdir -p "$out"
for region in 0 1 2 3
do
    na run python tests/script/warp_qwen4_schedule.py --network --seed 108933 \
        --model "$model" --prefix-bank "$bank" --parent "$parent" \
        --regions "$region" --output "$out/r$region.json.gz"
done
python tests/script/warp_qwen4_schedule.py --merge "$out"/r{0,1,2,3}.json.gz --output "$out/deploy.json.gz"
python tests/script/warp_qwen4_schedule_check.py --archive "$out/deploy.json.gz"
na run python tests/script/warp_qwen4_joint_replay.py --model "$model" --prefix-bank "$bank" \
    --policy "$out/deploy.json.gz" --parent "$parent"
na run python tests/script/warp_qwen4_joint_replay.py --model "$model" --prefix-bank "$bank" \
    --policy "$out/deploy.json.gz" --parent "$parent" --stress-links
```

For wall time, use the ordinary `--ngram 0` runs in the [matched comparison](#matched-full-window-and-ordinary-text-runs) with both policies and vLLM on one device. Combine each set using `python -m qwen4.compare --warp NEW.json --parent-warp PARENT.json --vllm VLLM.json --output REPORT.json.gz`. Verify the [archived search](../results/inst-qwen4-network-h100.json.gz) and matching comparisons with `python tests/script/warp_qwen4_schedule_check.py --archive experiments/warp_factory/results/inst-qwen4-network-h100.json.gz --wall`.

The [first-disagreement check](../../../tests/script/warp_qwen4_reference_check.py) uses the archived matched prompts. It rebuilds the five short texts and the first three sweep lengths from token zero. It feeds the common generated prefix to both the WarpFactory full projection and the unfused equations in [reference.py](reference.py). It checks that the full projection reproduces the recorded greedy ID. The PyTorch ID and both sets of logits are diagnostic measurements. For a completely matched sequence it inspects the last prediction.

```bash
na run python tests/script/warp_qwen4_reference_check.py --model "$model" --output .agentlog/network-reference.json
```

### Replay the instruction search

The [qualified policy](../results/inst-qwen4-schedule-h100.json.gz) is available through `--policy experiments/warp_factory/results/inst-qwen4-schedule-h100.json.gz` on the demo and comparison script. The default stays on the joint policy. Their measured wall times were effectively tied.

The [scheduler](../inst_schedule.py) consumes operand formats, dependencies and hardware costs. The [bindings](schedule.py) extract address and arithmetic expressions from the indexed SSA. [The emitter](streams.py) assigns each expression to a warp range and CTA, derives storage, and implements named barriers, cluster or grid communication, ordinary graph dependencies and PDL. It can keep an equal-view value in registers across a former boundary. A different consumer view needs a publication. Its independent loads can still issue early.

The indexed graph has 3,504 logical instructions. There are 795 overlapping bindings covering 2,657 distinct instructions. The remaining 847 use existing implementations, including normalization, indexing, attention and the output contract. The optimizer can change their launch placement, grouping and registered variants. Fine-grained internal movement depends on which expressions the importer exposes.

* [Calibration](../inst_telemetry.py) measures read bandwidth, cache and DRAM latency, clock and CTA exchange costs before model allocation. Displace cache lines before each cold pointer chase. CUPTI attributes the union of concurrent intervals once and records registers, local and shared storage, CTA dimensions and cluster size. Dependency stalls and functional unit demand are estimates.
* [Proposals](frontier.py) include direct and persistent workers, SM snapshot ranks, epoch claims, striped queues, shared landing slots for asynchronous loads, and distributed or global tile storage. CUDA chooses the physical SM. A worker may use its sampled ID to order work. An optional 120 KiB reservation limits co-residency. This costs shared memory and a cooperative launch.
* [Feedback](iteration.py) supports multi-step capture, PDL, and a fused prediction and next-embedding handoff. Replay divides requests at context cuts and executes the remainder with the one-step graph. The sampled ID and teacher-forced input can differ.
* [Qualification](../../../tests/script/warp_qwen4_schedule.py) filters duplicate emitted programs including their bound packets, rotates two screening lengths and keeps distinct families in confirmation. Every finalist faces all lengths in its region. A candidate must win both geometric and paired median ratios by at least 0.06%, win at least five of seven blocks, and avoid a median paired regression of 1% at any length. The longest region also checks ten appended endings. Three stale rounds trigger controls. A qualifying control restarts exploration. A budget stop leaves an unqualified checkpoint.

From the repository root with the [prefix bank](#prefix-preparation-and-earlier-full-window-passes) available, run the following. The four regional runs can use separate allocations. Resume a partial file with the same settings and GPU UUID using `--resume`. Raise `--rounds` for more search budget.

```bash
export CUDA_HOME="$CONDA_PREFIX"
export PYTHONPATH="$PWD/experiments/warp_factory${PYTHONPATH:+:$PYTHONPATH}"
model="$HOME/.cache/huggingface/Qwen4-FP8-ms"
bank="$PWD/.agentlog/qwen4-full/bank"
out="$PWD/.agentlog/qwen4-schedule"
mkdir -p "$out"
make pyext DAE_COMPUTE_OPS_FILE=experiments/warp_factory/inst-native.ops
python tests/script/warp_qwen4_schedule_check.py
na run python tests/script/warp_qwen4_stream_check.py
for region in 0 1 2 3
do
    na run python tests/script/warp_qwen4_schedule.py --model "$model" --prefix-bank "$bank" \
        --regions "$region" --output "$out/r$region.json.gz"
done
python tests/script/warp_qwen4_schedule.py --merge "$out"/r{0,1,2,3}.json.gz --output "$out/deploy.json.gz"
python tests/script/warp_qwen4_schedule_check.py --archive "$out/deploy.json.gz"
na run python tests/script/warp_qwen4_joint_replay.py --model "$model" --prefix-bank "$bank" \
    --policy "$out/deploy.json.gz" --parent experiments/warp_factory/results/inst-qwen4-joint-h100.json.gz
na run python tests/script/warp_qwen4_joint_replay.py --model "$model" --prefix-bank "$bank" --stress-links
```

For a new [matched comparison](#matched-full-window-and-ordinary-text-runs), run the parent and deployed policies with `--policy` on the same GPU as vLLM. Use `python -m qwen4.compare --warp NEW.json --parent-warp PARENT.json --vllm VLLM.json --output REPORT.json.gz` on each set of measurements. Check the archived results with `python tests/script/warp_qwen4_schedule_check.py --archive --wall`.

### Replay the joint search

[Joint search](../../../tests/script/warp_qwen4_joint.py) starts with the [qualified pipeline](../results/inst-qwen4-pipeline-h100.json.gz). It can change both the prefix and the greedy projection. [Repartitioning](repartition.py) starts from the split calls and their instruction dependencies. Replacing part of an owner dissolves the whole owner, including disjoint ranges it had claimed. Unclaimed work falls back to separate calls. Candidate order uses CTA width, expected waves and idle SMs. Each pass samples both repeated footprints and individual occurrences. The compiler still requires implemented operand adapters and bounds the cooperative interval to 16 phases.

| Observation | Candidates to compare | Main cost |
|---|---|---|
| Adjacent phases leave SMs idle | A common cooperative grid, atomic rendezvous, last CTA, queues, or separate launches | Residency, waiting for the slowest block and the work serialized onto the last CTA |
| A reader needs only part of a result | Split at dependency endpoints, assign independent warp ranges or publish tiles with tickets | Extra stores, barrier participants and uneven worker loads |
| A short continuation follows a reduction | One CTA, cluster, or independent arriving blocks | Replication, cluster occupancy and the cost of a global counter |
| Immutable data can move before the acquire | Keep register fragments, move the hint between warps, or postpone it until the address is known | Live registers, L2 eviction and duplicate reads |
| Few candidates survive the score bound | Local or warp work, striped global queues, separate publication or last-CTA publication | Ballot and ticket costs, load imbalance and release/acquire on a shared counter |

[The joint emitter](joint.py) binds fixed score reads to the chosen storage. For data-dependent dispatch it removes an early projection hint and can issue 1, 2 or 4 MiB after the block agrees on the buffer. The PDL wait still governs consumption of the activation. Final publication can run on the last arriving worker using a counter private to the captured stream. The earlier pipeline emitter remains available for replaying its own archive.

Each region begins with a control sweep. Search rounds rotate the screening length and test the two fastest candidates on all regional lengths. Every control goes straight to confirmation. Seven shuffled blocks of 64 decode steps must clear 0.06% on both the geometric ratio of medians and the median paired ratio. At least five blocks must win and every point's median paired regression must be below 1%. A candidate passing on the three longest prefixes must also pass on their union with ten appended-text cases timed for 32 steps each. These texts influence selection. Every qualifying control can restart the search. After three unsuccessful search rounds the optimizer repeats the controls and qualifies the policy only if none passes.

Use the [causal prefix bank](#prefix-preparation-and-earlier-full-window-passes) with the environment above. Set `out` to a scratch directory. To distribute the search, use disjoint `--regions` and separate outputs, then run `python tests/script/warp_qwen4_joint.py --merge FILES... --output "$out/joint.json.gz"`. An interrupted or budget-limited search can resume on the same GPU per region with `--resume --rounds 48`. A qualified report is validated and left intact. To start another search from it, give it as `--parent` with a separate output.

```bash
na run python tests/script/warp_qwen4_joint.py --model "$model" --prefix-bank "$bank" \
    --output "$out/joint.json.gz"
python tests/script/warp_qwen4_joint_check.py --archive "$out/joint.json.gz"
na run python tests/script/warp_qwen4_joint_check.py --model "$model"
na run python tests/script/warp_qwen4_joint_replay.py --model "$model" --prefix-bank "$bank" \
    --policy "$out/joint.json.gz"
python tests/script/warp_qwen4_joint_check.py --archive --wall
```

With `--model`, the checker exercises one placement from each of the twelve partition families and all three fused publication paths on H100. The replay compares 70 steps across each policy cut and near capacity against full logits. The last command checks the shipped [search](../results/inst-qwen4-joint-h100.json.gz), [length sweep](../results/inst-qwen4-joint-full-window-h100.json.gz) and [short texts](../results/inst-qwen4-joint-holdout-h100.json.gz). For a fresh comparison, run the [full-window benchmark](#matched-vllm-run) with both policies in the same allocation as vLLM. Use `python -m qwen4.compare --warp NEW.json --parent-warp PARENT.json --vllm VLLM.json --output REPORT.json.gz` separately for the length sweep and the text prompts.

### Replay the pipeline search

Start from the qualified packet policy. The first pass assigns independent reads to issue slots inside existing warp streams. For a repeated stream it can choose an iteration. Each movement chooses a future immutable buffer, bytes, warp range, order and optional SM parity. It can change the carrier team, switch between a named barrier and block-scoped atomics, place the final writer and its publication group together and retime PDL announcements. The placement keeps the real data dependency on the consumer. The adapters in [pipeline.py](pipeline.py) expose specific instruction bodies. They do not support arbitrary CUDA source.

The second pass revisits the long region. [rolling.cuh](rolling.cuh) can issue the next BF16 key reads into registers while working on the current FP32 keys. The compiler can keep the query packed, expand it once or remove lookahead. The device can also choose the cost of the final projection each step. The norm threshold changes the screening representation. Both paths perform exact work for any surviving row. All launches and scratch addresses are captured before decode.

Set `model`, `bank` and `out` as above. Use the same GPU UUID for the final engine comparison. To parallelize the first pass use disjoint `--regions` lists and distinct files. Join them with `python tests/script/warp_qwen4_pipeline.py --merge FILES... --output "$out/pipeline.json.gz"`. To resume an interrupted search, repeat the command with `--resume` and the same device. If the round budget was exhausted, also raise `--rounds`.

```bash
export model bank out
na run bash -eu <<'RUN'
common=(--model "$model" --prefix-bank "$bank")
python tests/script/warp_qwen4_pipeline.py "${common[@]}" --output "$out/pipeline.json.gz"
refine=(python tests/script/warp_qwen4_adaptive.py "${common[@]}" --parent "$out/pipeline.json.gz")
"${refine[@]}" --output "$out/search.json.gz"
"${refine[@]}" --qualify "$out/search.json.gz" --output "$out/qualified.json.gz"
python tests/script/warp_qwen4_pipeline_check.py --archive "$out/qualified.json.gz" --gpu
python tests/script/warp_qwen4_adaptive.py "${common[@]}" --parent "$out/qualified.json.gz" \
    --controls experiments/warp_factory/results/inst-qwen4-repair-h100.json.gz --output "$out/controls.json.gz"
RUN
```

For wall timing use the two `bench` commands above with the qualified policy and fresh output paths. Add `--plain-winner` to benchmark the long-prefix winner before the prompt-ending checks. Use `python tests/script/warp_qwen4_pipeline_check.py --archive --wall` to check the distributed archives on CPU.

The first pass uses 12-step screens on the longest point of each region. The second uses 64 steps to cover variable queue occupancy. Both confirm the two finalists over 64 steps in seven shuffled blocks at every point of the region. The paired promotion rule in [converge.py](converge.py) requires a win in at least two thirds of blocks, both median and aggregate gains, and less than 1% regression at each point. In the archived pipeline, three unsuccessful rounds ended the proposal pass. The current first pass tests its controls at that point and restarts on a qualifying gain. Qualification repeats that check on the three plain prefixes and on all 13 inputs including appended texts. It ranks eligible plans by the plain-prefix geometric ratio.

#### Why a transformed screen preserves the greedy decision

[adaptive.py](adaptive.py) derives a diagonal `D` of signed powers of two from row deviations in the last shared down projection and a fixed random seed. Its absolute entries lie between 1/4 and 4. For each 1,024-column half, `H` is an orthonormal Walsh–Hadamard transform. Store a three-bit interval representation of `H D w` and apply [the same butterfly](butterfly.cuh) to `D⁻¹ x` in one CTA. Their inner product equals the original real dot. The mapping is only used to eliminate impossible winners. The final score, BF16 rounding, tie order and state update use the original operands.

Each butterfly layer is a scaled orthogonal map followed by FP32 rounding. Normalizing by 32 is exact in the normal range. The relative norm error of either ten-layer transform is at most γ₁₀. The original FP32 dot incurs at most γ₁₈ times the original norm product, which is at most 16 times the transformed norm product before rounding. The combined additional allowance `(2γ₁₀ + γ₁₀² + 16γ₁₈) / (1 − γ₁₀)²` is below 0.00002. It fits inside the existing 2⁻¹⁰ inflation in the [greedy interval](#why-the-screen-can-skip-a-row). The input range checks, tiny absolute floor, FP64 residual calculation against the actual stored scale and exhaustive fallback remain in effect. Changing the integer activation precision changes the measured residual. Neither a predicted row count nor a norm threshold certifies a winner.

### Reproduce the warp team search

The search places a repeated lookup, independent BF16 rows and two ordered reductions on the same grid. [teams.py](teams.py) splits a repeated lookup among teams of its readers. Each team elects a warp to publish a disjoint set of results. A warp can read weights, compute its own dot product, or do both. The scheduler can place independent rows on the lookup warp too. That saves a dedicated worker but serializes the two actions there.

A placement can use a named barrier per team or wait for the whole CTA. Probability reads can start after the incoming acquire, while other warps rebuild the FP8 activation. After the tensor operations, a single warp can reduce the partials directly. Alternatively one, two or four warps write rounded partials to shared memory. Only the participating warps join the final barrier. The global worker count, ticket queues, atomic rank publication and PDL handoff are separate decisions. The paired controls switch off local rank reconstruction when the preceding grid publishes the rank.

Use the [prefix bank](#prefix-preparation-and-earlier-full-window-passes) with the environment above. Run each comparison and its interval trace on the same device. The archived runs used a separate H100 per region. The loop below also works sequentially on one H100.

```bash
export model
export out="$PWD/.agentlog/qwen4-teams"
export bank="$PWD/.agentlog/qwen4-full/bank"
export parent="$PWD/experiments/warp_factory/results/inst-qwen4-binding-h100.json.gz"
mkdir -p "$out"
na run bash -eu <<'RUN'
common=(--model "$model" --prefix-bank "$bank")
for i in 0 1 2 3; do
    case "$i" in
        0) points=(16 256 1024) ;;
        1) points=(2048 4096 8192 16384 32768) ;;
        2) points=(65536 131072 262144) ;;
        3) points=(524288 786432 1048511) ;;
    esac
    probe=(python tests/script/warp_qwen4_connections.py "${common[@]}" --parent "$parent"
        --points "${points[@]}" --seed 421954)
    "${probe[@]}" --teams "$i" --output "$out/teams-$i.json.gz"
    if (( i == 1 || i == 3 )); then
        python tests/script/warp_qwen4_signals.py "${common[@]}" --trials "$out/teams-$i.json.gz" \
            --output "$out/teams-$i-signals.json.gz" --arms lookup overlap read fold tail joint \
            late direct serial cta striped same teams-8 no-hint early link-stream link-published \
            link-static-264 link-w264-q8-p1 link-static-512 link-w512-q1-p1
    fi
done
RUN
common=(--model "$model" --prefix-bank "$bank")
trials=()
for name in teams-{0..3}; do trials+=(--trials "$out/$name.json.gz"); done
search=(python tests/script/warp_qwen4_flow.py "${common[@]}" --warm "$parent" --parent "$parent" \
    "${trials[@]}" --exchange --probe teams --width 10 --epochs 28 --seed 641263 --output "$out/flow.json.gz")
na run "${search[@]}"
na run "${search[@]}" --resume --extend
na run "${search[@]}" --resume --extend --reprobe trips
for i in 2 3; do
    if (( i == 2 )); then points=(65536 131072 262144); else points=(524288 786432 1048511); fi
    na run python tests/script/warp_qwen4_connections.py "${common[@]}" --parent "$out/flow.json.gz" \
        --isolate-region "$i" --points "${points[@]}" --seed 421951 --steps 12 --repeats 15 \
        --output "$out/trips-$i.json.gz"
done
python -m qwen4.flow_report --interaction index_read index_tiles index_read+index_tiles "$out"/trips-?.json.gz
na run python tests/script/warp_qwen4_layout.py "${common[@]}" --parent "$out/flow.json.gz" \
    --seed 52819 --tile-widths --rounds 10 --output "$out/layout.json.gz"
na run python tests/script/warp_qwen4_exposure.py "${common[@]}" --policy "$out/flow.json.gz" \
    --output "$out/exposure.json.gz"
python -m qwen4.flow_report --timeline --queues --resources "$out/flow.json.gz" "$out"/teams-?.json.gz
python -m qwen4.flow_report --relative-to joint "$out/teams-3.json.gz"
python -m qwen4.flow_report --interaction overlap tail joint "$out"/teams-?.json.gz
```

The first restart exchanges placements between regions. On the next restart, `--reprobe trips` reserves part of the initial screen for changes to query lifetime, worker count and block width together. The generator tries keeping a query in registers only if some workers can reuse it for another tile. The remaining slots can still test other families. Prior observations and rejections survive both restarts. The checkpoint records each requested family at its starting round. Resume an interrupted pass with `--resume` alone.

The archived restart changed `index_tiles` and `index_read` together in regions 2 and 3. To reproduce the four-way comparison independently of new search results, use the archived `experiments/warp_factory/results/inst-qwen4-flow-h100.json.gz` as the parent of `--isolate-region`. This option compares a region with its pre-exchange policy. It requires unchanged ownership and one to six changed fields. For a different winner, use the actual field names in `--interaction`.

The [controls](RESULTS.md#sharing-rank-work-and-overlapping-the-final-reduction) price local work sharing and connections at each length. Use `--interaction LEFT RIGHT BOTH` for matched trials containing two edits separately and together. The tool forms the difference within each shuffled repeat before taking a median. Negative interaction means the joint change saved more time than a sum of the individual effects would predict. The search confirms complete schedules with fresh replays.

### Reproduce the launch binding search

A placement's `bind` list can move any subset of `n`, `s` and `flags` into the generated code. These are the size, auxiliary scalar and control bits of each packet. Their meanings depend on the chosen implementation. `flow.constants` uses the actual arguments after the scheduler has assigned the jobs and checked PDL edges. The CTA index, pointers, counters, current position, cutoffs computed from live scores and queue tickets stay dynamic.

The binding search groups repeated launches by operand count, immutable values, CTA width and grid size. It can change one group, several compatible groups or the whole active placement. The native index path uses physical block coordinates and barriers even after specialization. The single-thread update, host sampling and the adapter that creates job packets after partitioning are excluded. Window verification has its own layout. Binding changes the ordinary graph only.

Use the [prefix bank](#prefix-preparation-and-earlier-full-window-passes) and run from the repository root. Each pair of timing and interval measurements below shares a GPU allocation. The search can also start from an existing policy without trials. Save outputs separately when changing the emitter.

```bash
export model
export out="$PWD/.agentlog/qwen4-bind"
export bank="$PWD/.agentlog/qwen4-full/bank"
export parent="$PWD/experiments/warp_factory/results/inst-qwen4-cutoff-h100.json.gz"
mkdir -p "$out"
na run bash -eu <<'RUN'
common=(--model "$model" --prefix-bank "$bank")
for i in 0 1 2 3; do
    case "$i" in
        0) points=(16 256 1024) ;;
        1) points=(2048 4096 8192 16384 32768) ;;
        2) points=(65536 131072 262144) ;;
        3) points=(524288 786432 1048511) ;;
    esac
    probe=(python tests/script/warp_qwen4_connections.py "${common[@]}" --parent "$parent"
        --points "${points[@]}" --seed 124956)
    "${probe[@]}" --bindings "$i" --output "$out/bind-$i.json.gz"
    if (( i == 1 || i == 3 )); then
        python tests/script/warp_qwen4_signals.py "${common[@]}" --trials "$out/bind-$i.json.gz" \
            --output "$out/bind-$i-signals.json.gz" --arms body-all body-flags body-s \
            sparse-all sparse-s pc306-all pc308-runtime pc308-flags pc308-s joint \
            link-stream link-published link-static-264 link-w264-q8-p1 link-static-512 link-w512-q1-p1
    fi
    if (( i == 0 || i == 3 )); then
        "${probe[@]}" --bind-sites "$i" --output "$out/place-$i.json.gz"
    fi
done
RUN
common=(--model "$model" --prefix-bank "$bank")
trials=()
for name in bind-{0..3} place-0 place-3; do trials+=(--trials "$out/$name.json.gz"); done
search=(python tests/script/warp_qwen4_flow.py "${common[@]}" --warm "$parent" --parent "$parent" \
    "${trials[@]}" --exchange --probe bind --width 10 --epochs 28 --seed 231954 --output "$out/flow.json.gz")
na run "${search[@]}"
na run "${search[@]}" --resume --extend
na run python tests/script/warp_qwen4_layout.py "${common[@]}" --parent "$out/flow.json.gz" \
    --seed 52819 --tile-widths --rounds 10 --output "$out/layout.json.gz"
na run python tests/script/warp_qwen4_exposure.py "${common[@]}" --policy "$out/flow.json.gz" \
    --output "$out/exposure.json.gz"
python -m qwen4.flow_report --timeline --queues --resources "$out/flow.json.gz" "$out"/bind-?.json.gz
python -m qwen4.flow_report --relative-to joint "$out/bind-3.json.gz"
python -m qwen4.flow_report --relative-to pc308-runtime --resources "$out/bind-3.json.gz"
```

The control names identify sites by the first instruction address in a repeated group. Compare the original launch with the generated runtime version before attributing a cost to a scalar. The default search prioritizes measurements covering every length in its current region. It keeps proposals from other regions through exchange. See the [dispatch controls](RESULTS.md#static-and-runtime-dispatch) and the [wall benchmark](#matched-full-window-and-ordinary-text-runs).

### Reproduce cutoff refinement

Start with the [causal prefix bank](#prefix-preparation-and-earlier-full-window-passes) and the environment above. Use a fresh output directory. The two sets of controls have different reference policies. The direct controls start in the second region and the publication controls start in the last. Use the same GPU for each pair of trials and traces.

```bash
export model
export out="$PWD/.agentlog/qwen4-refine"
export bank="$PWD/.agentlog/qwen4-full/bank"
export parent="$PWD/experiments/warp_factory/results/inst-qwen4-trigger-h100.json.gz"
mkdir -p "$out"
na run bash -eu <<'RUN'
common=(--model "$model" --prefix-bank "$bank")
for mode in direct published; do
    if [[ $mode == direct ]]; then
        points=(2048 4096 8192 16384 32768)
        arms=(prefix warp prefix-warp tiles-8 tiles-8-prefix tiles-8-both)
    else
        points=(65536 131072 524288 1048511)
        arms=(reuse vote tiles-2 tiles-2-reuse tiles-2-both)
    fi
    python tests/script/warp_qwen4_connections.py "${common[@]}" --parent "$parent" \
        --refine "$mode" --points "${points[@]}" --seed 628912 --output "$out/$mode.json.gz"
    python tests/script/warp_qwen4_signals.py "${common[@]}" --trials "$out/$mode.json.gz" \
        --output "$out/$mode-signals.json.gz" --arms "${arms[@]}" combined \
        link-w264-q8-p1 link-static-264 link-w512-q1-p1 link-static-512
done
RUN
common=(--model "$model" --prefix-bank "$bank")
search=(python tests/script/warp_qwen4_flow.py "${common[@]}" \
    --parent "$parent" --warm "$parent" --trials "$out/direct.json.gz" \
    --trials "$out/published.json.gz" --exchange --probe refine --width 9 \
    --epochs 28 --seed 148162 --output "$out/flow.json.gz")
na run "${search[@]}"
na run "${search[@]}" --resume --extend
na run python tests/script/warp_qwen4_layout.py "${common[@]}" --parent "$out/flow.json.gz" \
    --seed 52819 --tile-widths --rounds 10 --output "$out/layout.json.gz"
na run python tests/script/warp_qwen4_exposure.py "${common[@]}" --policy "$out/flow.json.gz" \
    --output "$out/exposure.json.gz"
python -m qwen4.flow_report --queues --timeline "$out/flow.json.gz" \
    "$out/direct.json.gz" "$out/published.json.gz"
```

For a custom run, use `$bank` for the prefix bank in the [matched benchmark](#matched-full-window-and-ordinary-text-runs). The verifier reads `experiments/warp_factory/results/inst-qwen4-layout-h100.json.gz`. Use the matching layout there when evaluating a new policy. The stored verifier layout and policy already match for the checked-in run.

#### Choosing the work per warp

`rank_moves` in `explore.py` varies the number of entries per CTA, the grid issuing the scores and the warps resolving the threshold. `index.cuh::rank_digits` works on both the local tile and a list of candidates gathered by the last arriving CTA. Both keep the output order of all scores above the cutoff, followed by the first required ties.

| Option | When available | Change and cost |
|---|---|---|
| `rank_prefix` | A local tile holds every live score | Count positive values in 512 coarse bins. An interior bin fixes the high bits, leaving two 9-bit passes. A cutoff in a saturated bin requires all four passes. If fewer than 512 positive scores exist, fill the rest with the earliest zeroes. |
| `rank_warp` | Up to 1,024 scores in two stripes | Give all 32 ballot counts to one warp. Larger tiles keep the cooperating block. |
| `rank_reuse` | A last arriving CTA has collected a global candidate list with an interior cutoff | Keep the previous rank and prefix in registers, then let each reader clear its own bin before publishing the next key. Extra live values can outweigh the saved barriers. |

The optimizer only transfers timing evidence for an option when its dispatch path can run on the target inputs. Reprice global worker counts after changing the local layout. The [paired results](RESULTS.md#cutoff-selection-and-worker-costs) include the capped cyclic assignment and the incremental ticket cost.

#### Measure one change on two schedules

Use `--marginals REGION` to price each edit in a region's first promotion alone and as the last addition. It groups repeated changes by field and before/after values. Register coordinates are relative to their owner. The two plans must cover the same instruction ranges and the tested edits must be legal separately. The cost grows linearly with the number of edits. Use `--factor-first` for all combinations of up to six placement groups. These commands use the archived cutoff promotion history.

```bash
trial=(python tests/script/warp_qwen4_connections.py --model "$model" --prefix-bank "$bank" \
    --parent experiments/warp_factory/results/inst-qwen4-cutoff-h100.json.gz)
na run "${trial[@]}" --marginals 0 --points 16 256 1024 --steps 16 --repeats 13 \
    --seed 41245 --output "$out/marginals-0.json.gz"
na run "${trial[@]}" --marginals 2 --points 65536 131072 262144 \
    --seed 318575 --output "$out/marginals-2.json.gz"
na run "${trial[@]}" --marginals 3 --points 524288 786432 1048511 --steps 16 --repeats 13 \
    --seed 41245 --output "$out/marginals-3.json.gz"
python -m qwen4.flow_report "$out"/marginals-*.json.gz
```

`only-*` measures the change against the original plan. `omit-*` measures removal against the complete plan. Reverse that sign to report what the last addition cost. The [paired replays](RESULTS.md#recheck-the-promoted-combinations) show both values.

### Reproduce the handoff search

Use the setup above, the [causal prefix bank](#prefix-preparation-and-earlier-full-window-passes) and a new output directory. The first two measurements share a GPU allocation so the event samples and interval profiles come from the same device.

```bash
out="$PWD/.agentlog/qwen4-timing"
mkdir -p "$out"
results="$PWD/experiments/warp_factory/results"
parent="$results/inst-qwen4-memory-h100.json.gz"
common=(--model "$model" --prefix-bank "$PWD/.agentlog/qwen4-full/bank")
measure_qwen4_connections() {
python tests/script/warp_qwen4_connections.py "${common[@]}" \
    --parent "$parent" --timing --seed 82914 --output "$out/timing.json.gz"
python tests/script/warp_qwen4_signals.py "${common[@]}" \
    --trials "$out/timing.json.gz" --output "$out/timing-signals.json.gz" \
    --arms ranks-1 ranks-4 joint-3 contract-3 packet-1 split-4 arrival-4 \
    cluster-4 cluster-4-early cta-1 carry-long carry-long-atomic stream_hold \
    combined link-w264-q8-p1 link-static-264 link-w512-q1-p1 link-static-512
}
declare -f measure_qwen4_connections > "$out/measure.sh"
declare -p common parent out >> "$out/measure.sh"
echo measure_qwen4_connections >> "$out/measure.sh"
na run bash -e "$out/measure.sh"
search=(python tests/script/warp_qwen4_flow.py "${common[@]}" \
    --parent "$parent" --warm "$parent" --trials "$out/timing.json.gz" \
    --exchange --probe announce --width 12 --epochs 28 --seed 511521 \
    --output "$out/flow.json.gz")
na run "${search[@]}"
na run "${search[@]}" --resume --extend
na run python tests/script/warp_qwen4_layout.py "${common[@]}" \
    --parent "$out/flow.json.gz" --seed 52819 --tile-widths --rounds 10 \
    --output "$out/layout.json.gz"
na run python tests/script/warp_qwen4_exposure.py "${common[@]}" \
    --policy "$out/flow.json.gz" --output "$out/exposure.json.gz"
python -m qwen4.flow_report --queues --timeline --resources \
    "$out/flow.json.gz" "$out/timing.json.gz"
```

Use the two new policy files in the [matched runs](#matched-full-window-and-ordinary-text-runs). Paired trials bind to the exact emitter fingerprint. Recreate trials after a CUDA edit. An earlier policy can still seed the candidate generator.

#### How the new choices work

`retime.continuations` checks whether a result has a single reader, whether its storage aliases any live input and which warp groups cover a complete 128-row tile. The resulting placement can cross two input boundaries. A pure expression can repeat within the tile. Each recurrent row and history slot still has one writer. The compiler enumerates additional work per warp, the warp that reads the result and when to fetch its independent operands.

| Scope | Who continues | Constraint or cost |
|---|---|---|
| Separate launch with PDL | The following grid can issue its own independent loads. | Wait for all writers before reading their outputs. |
| CTA | One warp reads the complete tile from shared memory. | Putting all rows in one block limits the number of active SMs. |
| Last arrival | One warp on the last arriving CTA reads published BF16 rows. | Each CTA does an acquire-release increment. The last CTA resets the counter. No spinning. |
| Cluster | A warp in rank zero reads the other CTAs' shared rows. | Two cluster barriers protect publication and storage lifetime. This emitter supports two, four and eight CTAs per cluster. |

`retime.issues` groups outgoing PDL edges by both emitted grids. It uses the measured producer cost and registers per CTA to order the first probes. Each template supplies four later uniform points in addition to the original trigger. These can follow operand issue, the existing acquire or local arithmetic. Moving the trigger never moves the data wait. A placement spanning several grids binds this choice to the outgoing grid. CUDA continues to choose physical SMs.

The `hold` and `stream_hold` choices keep packed query fragments live across several keys on the same lanes. An incomplete subgroup repeats a valid input load and suppresses the extra store and counter update. Longer register lifetimes can reduce occupancy. Measure the full graph, including subsequent entries and queues.

### Reproduce the grid and register search

Set up the environment above and prepare the [causal prefix bank](#prefix-preparation-and-earlier-full-window-passes). Use an empty output directory for the search. These commands start from the [preceding register policy](../results/inst-qwen4-budget-h100.json.gz). Keep the controls and traces on the same GPU. On a host managed by `na`, the two commands can run sequentially in one allocated foreground shell.

```bash
out="$PWD/.agentlog/qwen4-waves"
mkdir -p "$out"
results="$PWD/experiments/warp_factory/results"
parent="$results/inst-qwen4-budget-h100.json.gz"
common=(--model "$model" --prefix-bank "$PWD/.agentlog/qwen4-full/bank")
na run python tests/script/warp_qwen4_connections.py "${common[@]}" \
    --parent "$parent" --waves --seed 440441 --output "$out/controls.json.gz"
na run python tests/script/warp_qwen4_signals.py "${common[@]}" \
    --trials "$out/controls.json.gz" --output "$out/signals.json.gz" \
    --arms pc48-fit all-fit private split global t256-b396 t256-b528 vote-b4 vote-b8 \
    joined stream published w264-q8-p1 w512-q1-p1
search=(python tests/script/warp_qwen4_flow.py "${common[@]}" \
    --parent "$parent" --warm "$parent" --trials "$out/controls.json.gz" \
    --exchange --seed 521381 --probe privatize --width 16 --epochs 28 \
    --output "$out/flow.json.gz")
na run "${search[@]}"
cp "$out/flow.json.gz" "$out/first.json.gz"
na run "${search[@]}" --resume --extend
na run python tests/script/warp_qwen4_exposure.py "${common[@]}" \
    --policy "$out/flow.json.gz" --output "$out/exposure.json.gz"
na run python tests/script/warp_qwen4_layout.py "${common[@]}" \
    --parent "$out/flow.json.gz" --seed 44923 --tile-widths --rounds 10 \
    --output "$out/layout.json.gz"
python -m qwen4.flow_report --queues --timeline --resources "$out/flow.json.gz" "$out/controls.json.gz"
```

* `registers.slack` considers even low-register launch groups. For a group with B blocks, A resident blocks per SM and S SMs, estimate W = ceil(B / (A × S)) waves. Target at least ceil(B / (W × S)) resident blocks per SM. Round the estimated ceiling down to an eight-register step. Check actual occupancy after compilation. Different placements in the same grid can have different interference with other launches.
* `hist_tiles` places coarse counts. Zero updates global bins directly. A positive count launches that many CTAs to reread the scores. The `cta` setting combines repeated updates locally before publishing nonempty bins. Block count and width change the price of this exchange. `mask_vote` can replace the two serial prefix computations with a single warp scan for both stripes, independently of the input representation selected by `mask_pairs`.
* The `--waves` experiment uses the last region's full assignment for four matched comparisons, including short prefixes. The controls reference that particular parent and the 132-SM device. The search uses each region's own incumbent. Its initial probe reserves up to half a screen for private bins only where live work can use them. It also tries changes inferred from the controlled timings, including edits to multiple disjoint sites. Repeat a budget stop with more epochs and `--resume`. Use `--extend` after reaching a plateau to exchange winners and reopen the search.
* Use `--resources` to inspect the measured occupancy change at matched launch sites. Vary `--incumbent` to compare against the initial policy instead of each immediate parent. The four-length controls verify complete logits and check ticket drainage for every replayed plan. Traces measure overlap separately. The [wall measurement](#matched-full-window-and-ordinary-text-runs) includes token injection and output transfer.

### Reproduce the read policy search

Use the same `common`, `results` and `out` variables as above. To use the saved [first search](../results/inst-qwen4-grid-search-h100.json.gz) directly, start here. The controls use its last region before exchange. The optimizer starts with every region's final winner and measures each transferred edit again.

```bash
parent="$results/inst-qwen4-grid-search-h100.json.gz"
na run python tests/script/warp_qwen4_connections.py "${common[@]}" \
    --parent "$parent" --reads --seed 917316 --output "$out/reads.json.gz"
na run python tests/script/warp_qwen4_signals.py "${common[@]}" \
    --trials "$out/reads.json.gz" --output "$out/read-signals.json.gz" \
    --arms back_read54-stream front_read54-stream all-stream all-no_allocate \
    stream ahead stream_ahead t192-b528-stream joint-no_allocate link-stream \
    link-published link-w264-q8-p1 link-w512-q1-p1
search=(python tests/script/warp_qwen4_flow.py "${common[@]}" \
    --parent "$parent" --warm "$parent" --trials "$out/reads.json.gz" \
    --exchange --seed 121799 --probe cache --width 10 --epochs 28 \
    --output "$out/read-search.json.gz")
na run "${search[@]}"
na run "${search[@]}" --resume --extend
na run python tests/script/warp_qwen4_exposure.py "${common[@]}" \
    --policy "$out/read-search.json.gz" --output "$out/read-exposure.json.gz"
na run python tests/script/warp_qwen4_layout.py "${common[@]}" \
    --parent "$out/read-search.json.gz" --seed 52819 --tile-widths --rounds 10 \
    --output "$out/read-layout.json.gz"
python -m qwen4.flow_report --queues --timeline "$out/read-search.json.gz" "$out/reads.json.gz"
```

`traffic.py` groups immutable reads by port, CTA width and existing cache choice. It proposes single and combined edits, including a return to the default loads. `weight_read` applies to the three streams of a lossless packet. `front_read` and `back_read` apply independently to the two expert weight reads that straddle a reduction. `stream` requests streaming eviction. `no_allocate` requests no new L1 allocation. Cache hints are advisory. The arithmetic and data dependencies stay the same.

For the live key stream, `index_read` also varies issue distance. `ahead` hints the first key owned by that lane group in its next grid iteration. `stream_ahead` combines that hint with streaming loads of the current group. In the read controls, `stream` describes a key load. `link-stream` removes the programmatic handoff on the joint weight and key placement. Regenerate controls for a changed emitter. A new run can have different entry addresses and winners.

### Reproduce the joint search

Start with the [read search winners](../results/inst-qwen4-read-search-h100.json.gz) and the same variables as above. This build shares `cuda.index_actions()` between standalone and cross-position emission. The previous two searches used earlier compiler versions. Their archives preserve their measured inputs and costs. Use newly captured controls when running the earlier procedures on the current version.

```bash
parent="$results/inst-qwen4-read-search-h100.json.gz"
search=(python tests/script/warp_qwen4_flow.py "${common[@]}" \
    --parent "$parent" --warm "$parent" --exchange --probe memory \
    --width 8 --epochs 28 --seed 291209 --output "$out/joint-search.json.gz")
na run "${search[@]}"
na run "${search[@]}" --resume --extend
na run python tests/script/warp_qwen4_exposure.py "${common[@]}" \
    --policy "$out/joint-search.json.gz" --output "$out/joint-exposure.json.gz"
na run python tests/script/warp_qwen4_layout.py "${common[@]}" \
    --parent "$out/joint-search.json.gz" --seed 52819 --tile-widths --rounds 10 \
    --output "$out/joint-layout.json.gz"
python -m qwen4.flow_report --queues --timeline --placements "$out/joint-search.json.gz"
na run python tests/script/warp_qwen4_connections.py "${common[@]}" \
    --parent "$results/inst-qwen4-memory-h100.json.gz" --factor-first 3 \
    --points 524288 786432 1048511 --seed 320351 --output "$out/joint-costs.json.gz"
```

`explore.memory_moves` splits compatible read ports by the actual emitted launch groups, including grid size. It tries each read policy at the current setting, at the estimated maximum register allocation for current residency and one allocation step above. It orders those groups by measured time on the graph. A change to an internal launch keeps the other limits within the same owner. The regular partition and connection proposals remain active during this pass.

`--factor-first` takes the first promotion in a region before exchange. `--factor-restart` takes the first promotion after exchange. Both enumerate every nonempty subset of the changed placement groups, up to six groups, when the owner boundaries match. The example uses the saved search to keep the parent and the six changes fixed. Compare each edit with the initial placement and compare the complete plan with the same plan minus that edit. Use the raw paired samples for both comparisons.

### Reproduce the movement and register searches

Use the environment above, a causal prefix bank and fresh output filenames. Start at the [preceding placement](../results/inst-qwen4-prefetch-h100.json.gz). Keep a copy of the first plateau before restarting. Register controls use that copy, and the second search starts from the winners after restart. A new search can promote a different set of placements. Regenerate controls after emitter changes. The script checks the checkpoint, emitter and sample completeness before transferring evidence.

```bash
out="$PWD/.agentlog/qwen4-full"
results="$PWD/experiments/warp_factory/results"
parent="$results/inst-qwen4-prefetch-h100.json.gz"
common=(--model "$model" --prefix-bank "$out/bank")
control=(python tests/script/warp_qwen4_connections.py "${common[@]}")
trace=(python tests/script/warp_qwen4_signals.py "${common[@]}")
search=(python tests/script/warp_qwen4_flow.py "${common[@]}" --exchange)

na run "${control[@]}" --parent "$parent" --movement --seed 54203 --output "$out/movement.json.gz"
na run "${trace[@]}" --trials "$out/movement.json.gz" --output "$out/movement-traces.json.gz" \
    --arms before-sync slot-0 slot-2 size-12 one-warp late-warps logical writers joint \
    rows-8-2 pairs-4 combined stream published cyclic queue queues
move=("${search[@]}" --parent "$parent" --warm "$parent" --trials "$out/movement.json.gz" \
    --probe movement --epochs 16 --seed 130793 --width 16 --output "$out/move-search.json.gz")
na run "${move[@]}"
cp "$out/move-search.json.gz" "$out/move-first.json.gz"
na run "${move[@]}" --resume --extend

na run "${control[@]}" --parent "$out/move-first.json.gz" --registers --seed 94183 \
    --output "$out/registers.json.gz"
na run "${trace[@]}" --trials "$out/registers.json.gz" --output "$out/register-traces.json.gz" \
    --arms group-0 group-2 group-6 pc18-r40 pc18-r64 pc18-r80 pc34-r64 pc34-r72 \
    pc54-r64 pc54-r72 pc54-r80 pc64-r40 pc64-r64 pc3496-r72
parent="$out/move-search.json.gz"
train=("${search[@]}" --parent "$parent" --warm "$parent" --trials "$out/registers.json.gz" \
    --probe registers --epochs 28 --seed 215771 --width 12 --output "$out/flow.json.gz")
na run "${train[@]}"
cp "$out/flow.json.gz" "$out/reg-first.json.gz"
na run "${train[@]}" --resume --extend
na run "${control[@]}" --parent "$out/reg-first.json.gz" --queue-costs --seed 262321 \
    --output "$out/queue-costs.json.gz"
na run "${trace[@]}" --trials "$out/queue-costs.json.gz" --output "$out/queue-traces.json.gz" \
    --arms stream published static-132 static-264 static-396 static-512 \
    w264-q1-p0 w264-q1-p1 w264-q1-p2 w264-q8-p0 w264-q8-p1 w264-q8-p2 \
    w264-q32-p0 w264-q32-p1 w264-q32-p2 w512-q8-p1 w512-q8-p2
na run python tests/script/warp_qwen4_exposure.py "${common[@]}" --policy "$out/flow.json.gz" \
    --output "$out/exposure.json.gz"
na run python tests/script/warp_qwen4_layout.py "${common[@]}" --parent "$out/flow.json.gz" \
    --seed 28297 --tile-widths --rounds 10 --output "$out/layout.json.gz"
python -m qwen4.flow_report --queues --timeline "$out/flow.json.gz" "$out/registers.json.gz"
```

`--queue-costs` reprices a full grid of 512 independent column tiles and one probability job. A label such as `w264-q8-p1` uses 264 workers, eight queues and one offline wave of 264 jobs. Compare against `static-264` to isolate the additional cost of the runtime loop. With two waves all work is assigned statically and each worker still makes a terminal claim. Worker counts in the trace command assume 132 SMs.

The trace programs require the same physical device as their controls. Register arm labels give the first instruction address of a set of identical launches and the requested register ceiling. Check the report's `arms` if a new placement changes these addresses. The measured `resources` list the actual register count, local bytes, shared bytes, active CTAs per SM and every affected entry point. Use `states[].stop` and the promotions on each side of `isolate_from` to distinguish an exhausted round budget from two plateaus. Resume a budget stop without `--extend` and raise `--epochs`.

`movement.gaps` walks the placement in execution order and can wrap to the next token. Only immutable inputs can be moved ahead by this path. Entry and tail sites work on generated launches. The replicated update also exposes three internal issue points. Each load stream can cover multiple stripes across warps. A prefetch remains advisory and cannot replace an acquire or a required data load. The independent `writers` field sets the number of warps sharing an output fold. The writer mapping must preserve complete two-warp rows.

`index_rows` controls how many independent score rows reuse each query fragment. The live key count comes from the device position. `mask_pairs` changes the handoff from warp ballots to ordered score and ID pairs. Both plans elect the last CTA with a device counter. The pairs reserve a complete 512-record slice per tile, then distribute gather work by inverting the prefix count. Exact threshold selection and ties use the same order on both paths. The dense path still omits this work while the live group count stays at most 512.

### Reproduce warp placement and cross-cut prefetch

Start with the [previous measured policy](../results/inst-qwen4-fuse-h100.json.gz) and the causal prefix bank described below. Use a fresh output directory. The first search moves shared intermediates, rank reductions and ballots. The second search prices the next weight load on the new schedule. Keep each set of controls and its traces on the same physical GPU. The archived tile and issuer runs used successive emitter revisions. Regenerate both sets of controls when running the pipeline on a new revision.

```bash
out="$PWD/.agentlog/qwen4-full"
results="$PWD/experiments/warp_factory/results"
parent="$results/inst-qwen4-fuse-h100.json.gz"
common=(--model "$model" --prefix-bank "$out/bank")
control=(python tests/script/warp_qwen4_connections.py "${common[@]}")
trace=(python tests/script/warp_qwen4_signals.py "${common[@]}")
search=(python tests/script/warp_qwen4_flow.py "${common[@]}" --epochs 16 --exchange)

na run "${control[@]}" --parent "$parent" --tiles --seed 47093 --output "$out/tiles.json.gz"
na run "${trace[@]}" --trials "$out/tiles.json.gz" --output "$out/tile-traces.json.gz" \
    --arms joint cta load-group fold-group columns no-hint stream plain published warp-private \
    cyclic queue-8-1 queue-1-0 combined mask-4 all
tiles=("${search[@]}" --parent "$parent" --warm "$parent" --trials "$out/tiles.json.gz" \
    --probe tile-search --seed 65033 --width 16 --output "$out/tile-search.json.gz")
na run "${tiles[@]}"
cp "$out/tile-search.json.gz" "$out/before-restart.json.gz"
na run "${tiles[@]}" --resume --extend

na run "${control[@]}" --parent "$out/before-restart.json.gz" --issuers --seed 85231 \
    --output "$out/issuers.json.gz"
na run "${trace[@]}" --trials "$out/issuers.json.gz" --output "$out/issue-traces.json.gz" \
    --arms half-grid pair-sync lane-order odd even sm cta cta-8 odd-forward odd-last unpacked \
    cta-sync group-4 narrow wide
parent="$out/tile-search.json.gz"
train=("${search[@]}" --parent "$parent" --warm "$parent" --trials "$out/issuers.json.gz" \
    --probe issue --seed 38011 --width 12 --output "$out/flow.json.gz")
na run "${train[@]}"
na run "${train[@]}" --resume --extend
na run python tests/script/warp_qwen4_exposure.py "${common[@]}" --policy "$out/flow.json.gz" \
    --output "$out/exposure.json.gz"
na run python tests/script/warp_qwen4_layout.py "${common[@]}" --parent "$out/flow.json.gz" \
    --seed 28297 --tile-widths --rounds 10 --output "$out/layout.json.gz"
python -m qwen4.flow_report --queues --timeline "$out/flow.json.gz" "$out/issuers.json.gz"
```

A restart can combine successful edits, reassign a subset of repetitions, and import layouts from other lengths. The optimizer can also transfer a change only to issuers that feed the same operand dimensions and physical representation. Keep `config.groups`, the seed, trial hashes and search width unchanged on resume. Inspect `states[].stop`. A budget stop is inconclusive. Three rounds without a confirmed improvement end a region. The final validation compares logits after every decode step across all 14 lengths.

`tiling.teams` checks each reduction warp's read interval against its writer group before offering a smaller barrier. `axes.joint` keeps the externally visible BF16 output in CTA zero. Other CTAs retain a private tile. `stripe.rank_partition` checks exclusive ownership before allowing key bits in the dead part of the score array. `tiling.issue` can prefetch the immutable packet stream using a CTA index, the current SM ID, or either SM parity. An SM can receive several issuers or none. These hints carry no readiness information. Consumers still execute their dependency acquire and load the full payload.

To price the first short-region promotion after restart, run the following command on a search with a compatible promotion. The archived run changed the placement for a subset of load shapes and changed two projection widths. With this length range the experiment omits inactive sparse selection. The global option changes serve as a control.

```bash
na run "${control[@]}" --parent "$out/flow.json.gz" --factor-restart 0 --points 16 256 1024 \
    --seed 21193 --steps 16 --repeats 13 --output "$out/site-costs.json.gz"
```

### Earlier reduction and connection search

The earlier experiment started from the [previous full-decoder plateau](../results/inst-qwen4-wave-h100.json.gz). Use the environment above and the causal prefix bank from the next section. Prefix files retain canonical column order. A decoder reverses the five low column bits of completed index vectors during restore and at the output of pooling. This lets a scoring warp perform its first reductions within a register fragment. The raw four-key ring, RoPE inputs and attention KV keep their original layout. Choose the format once when constructing a decoder. Switching a live cache requires a conversion.

```bash
out="$PWD/.agentlog/qwen4-full"
results="$PWD/experiments/warp_factory/results"
parent="$results/inst-qwen4-wave-h100.json.gz"
common=(--model "$model" --prefix-bank "$out/bank")
na run python tests/script/warp_qwen4_columns.py "${common[@]}" --parent "$parent" \
    --output "$out/columns.json.gz"
na run python tests/script/warp_qwen4_connections.py "${common[@]}" --parent "$parent" \
    --axes --seed 89729 --output "$out/axes.json.gz"
train=(python tests/script/warp_qwen4_flow.py "${common[@]}" --warm "$parent" --parent "$parent"
    --seed 25367 --probe axes --width 16 --epochs 16 --exchange --trials "$out/axes.json.gz"
    --output "$out/flow.json.gz")
na run "${train[@]}"
cp "$out/flow.json.gz" "$out/plateau.json.gz"
na run "${train[@]}" --resume --extend
na run python tests/script/warp_qwen4_connections.py "${common[@]}" --parent "$out/plateau.json.gz" \
    --coupled --seed 92371 --output "$out/coupled.json.gz"
na run python tests/script/warp_qwen4_signals.py "${common[@]}" --trials "$out/axes.json.gz" \
    --output "$out/axes-signals.json.gz" --arms tree-vector-pair-signal tree vector pair signal \
    wait arrival published defer cyclic queue-8-1 queue-1-0
na run python tests/script/warp_qwen4_signals.py "${common[@]}" --trials "$out/coupled.json.gz" \
    --output "$out/coupled-signals.json.gz" --arms team-16-private team-16-arrival team-8 \
    team-8-arrival team-4 team-4-arrival issue-2 tickets-1 tickets-4 tickets-16 \
    signal-0-atomic-1 signal-1-atomic-1 signal-1-atomic-1-max lanes-1-split-2 lanes-2-split-4
na run python tests/script/warp_qwen4_connections.py "${common[@]}" --parent "$out/flow.json.gz" \
    --isolate --points 524288 786432 1048511 --steps 16 --repeats 13 --seed 19349 \
    --output "$out/isolate.json.gz"
na run python tests/script/warp_qwen4_exposure.py "${common[@]}" --policy "$out/flow.json.gz" \
    --output "$out/exposure.json.gz"
na run python tests/script/warp_qwen4_layout.py "${common[@]}" --parent "$out/flow.json.gz" \
    --seed 23539 --tile-widths --rounds 10 --output "$out/layout.json.gz"
python -m qwen4.flow_report --queues --timeline "$out/flow.json.gz" "$out/axes.json.gz"
```

`axes.py` factors ordered operations into independent groups, enumerates their joint use and also proposes single changes. `stripe.rank_partition` checks readers before moving the activation into the grid producing its two rows. Only the owner of each observable result publishes it. A local rank calculation can coexist with one probability writer, or the final arriving CTA can publish both IDs and probabilities. `span.signal` adds PDL edges before the outstanding-writer check in `flow.protect`. Compiled register and SMEM use determine whether CUDA can place the resulting CTA.

The controls hold the last indexed region fixed, including at short lengths. The optimizer separately retimes each proposed edit on the active region. For a restart that changes fields without changing cuts in the last region, `--isolate` retimes all nonempty subsets of up to six changed fields. A trace may show a larger kernel overlap when an atomic or a queue makes a kernel take longer. Use paired token latency to judge that tradeoff. Recheck the chosen schedule after any change to the layout of live state or to the graph making its inputs.

### Prefix preparation and earlier full-window passes

Use the repository-root setup above. Keep the temporary causal prefix bank outside source control. The full bank takes about 23 GiB beyond the checkpoint and can be resumed. The optional teacher-forced window reads known prompt IDs on the GPU. Omit `--window 8` for single-position prefill.

```bash
out="$PWD/.agentlog/qwen4-full"
results="$PWD/experiments/warp_factory/results"
mkdir -p "$out"
python tests/script/warp_qwen4_flow_check.py
na run python tests/script/warp_qwen4_flow_check.py --gpu
na run python tests/script/warp_qwen4_prefixes.py --model "$model" --output "$out/bank" --window 8
common=(--model "$model" --prefix-bank "$out/bank")
parent="$results/inst-qwen4-ownership-h100.json.gz"
search=(python tests/script/warp_qwen4_flow.py "${common[@]}" --exchange --epochs 16)
first=("${search[@]}" --parent "$parent" --warm "$parent" --seed 58317 --width 24
    --output "$out/stripes.json.gz")
na run "${first[@]}"
na run "${first[@]}" --resume --extend
src="$out/stripes.json.gz"
mask=("${search[@]}" --parent "$src" --warm "$src" --seed 18493 --width 12
    --probe mask --output "$out/mask-search.json.gz")
na run "${mask[@]}"
na run "${mask[@]}" --resume --extend
src="$out/mask-search.json.gz"
last=("${search[@]}" --parent "$src" --warm "$src" --seed 76363 --width 8
    --output "$out/radix.json.gz")
na run "${last[@]}"
na run "${last[@]}" --resume --extend
src="$out/radix.json.gz"
# To start at the measured parent instead, set src="$results/inst-qwen4-radix-h100.json.gz".
na run python tests/script/warp_qwen4_connections.py "${common[@]}" --parent "$src" \
    --replicas --seed 60343 --output "$out/replica-controls.json.gz"
replicas=("${search[@]}" --parent "$src" --warm "$src" --seed 37103 --width 24
    --probe ranks --output "$out/replicas.json.gz")
na run "${replicas[@]}"
cp "$out/replicas.json.gz" "$out/pivot.json.gz"
na run python tests/script/warp_qwen4_connections.py "${common[@]}" --parent "$out/pivot.json.gz" \
    --interactions --seed 84679 --output "$out/interactions.json.gz"
na run "${replicas[@]}" --resume --extend
src2="$out/replicas.json.gz"
learn=("${search[@]}" --parent "$src2" --warm "$src2" --seed 43987 --width 12
    --trials "$out/replica-controls.json.gz" --trials "$out/interactions.json.gz" --output "$out/flow.json.gz")
na run "${learn[@]}"
na run "${learn[@]}" --resume --extend
python -m qwen4.flow_report --queues --placements --timeline "$out/flow.json.gz" "$out/replica-controls.json.gz"
signals=(python tests/script/warp_qwen4_signals.py "${common[@]}")
na run "${signals[@]}" --trials "$out/replica-controls.json.gz" --output "$out/signals.json.gz" \
    --arms repeat repeat-all wait serial rank-cta rank-warp coissue contract history-reuse all-rank
na run "${signals[@]}" --trials "$out/interactions.json.gz" --output "$out/interactions-signals.json.gz" \
    --arms offset-0 offset-8-carry-1 offset-8-carry-0-reduce team-8-early reuse-cyclic reuse-q8-p1 \
    ranks-cyclic ranks-q8-p0 ranks-q8-p1
controls=(python tests/script/warp_qwen4_connections.py "${common[@]}" --parent "$parent")
na run "${controls[@]}" --stripes --seed 88291 --output "$out/cuts.json.gz"
na run "${controls[@]}" --masks --seed 16981 --output "$out/masks.json.gz" \
    --points 2048 4096 8192 16384 32768 65536 131072 524288 1048511
python -m qwen4.flow_report --queues --placements --timeline "$out/flow.json.gz" "$out/cuts.json.gz"
python -m qwen4.flow_report --incumbent "$out/cuts.json.gz" "$out/masks.json.gz"
na run python tests/script/warp_qwen4_layout.py "${common[@]}" \
    --parent "$out/pivot.json.gz" --seed 36571 --tile-widths --rounds 10 --output "$out/layout.json.gz"
na run python tests/script/warp_qwen4_window_check.py --model "$model" --prefix-bank "$out/bank" \
    --policy "$out/flow.json.gz" \
    --points 16 256 1024 2048 4096 8192 16384 32768 65536 131072 262144 524288 786432 1048511
na run python tests/script/warp_qwen4_windows.py --model "$model" --prefix-bank "$out/bank" \
    --parent "$results/inst-qwen4-previous-h100.json.gz" --output "$out/windows.json.gz"
```

The single-position search uses CUPTI on the current best graph, shuffles full decode trials, combines parents and confirms improvements on longer paired runs. A promotion requires a 0.15% gain by both aggregate tests, at least two thirds of paired rounds faster, and no sampled length with a median regression of 1% or more. Three misses stop a region. A budget stop is recorded separately. Use `--through 262144` while preparing longer prefixes. Repeat the same invocation with `--resume` and remove `--through` once all snapshots exist. Add `--extend` to open a fresh pass over untested candidates. `--warm` transfers only schedules across code versions. Each completed search checks every logit over 16 serial steps against its parent.

The archived [cross-cut search](../results/inst-qwen4-stripes-h100.json.gz) preceded the addition of the mask variants. The [mask search](../results/inst-qwen4-mask-search-h100.json.gz) preceded occupancy checks for cross-position kernels. The [radix pass](../results/inst-qwen4-radix-h100.json.gz) provides the starting assignments for the new choices. To rerun the last two searches, use that file as `src` for both `--replicas` and the first `--probe ranks` search. To rerun just the feedback pass, use the archived replica controls and interactions with `src2="$results/inst-qwen4-replicas-h100.json.gz"`. The `--probe FAMILY` option reserves up to half of each region’s first screen for a particular set of proposals. For example, `--probe mask` tests each available mask batch alongside other placements. This affects candidate order only. The usual logit checks and paired promotion criteria apply.

`replica.py` supports reassigning pure intermediate work to its consumers. The adapter verifies live ports, byte ranges and users before offering the move. For a recurrent update the four warps rebuilding history may overlap the row workers. Their input slots are disjoint from the one slot that advances. A second choice contracts the original shuffle tree while preserving the order of FP32 additions. Independent projection tiles and later cache writes can also occupy new grids formed at read/write frontiers.

`stripe.placements` can move a conversion to every warp reading its output. Each consumer repeats the original BF16 rounding, group maximum and FP8 conversion before the tensor operation. Another placement derives a routed row from the scores independently in each warp or once per CTA. Separate jobs produce the shared branch and mixture weights. The early-load mask chooses residuals and coefficients, probabilities, or scales independently. A score-dependent reader cannot advance ahead of its producer. The original publication, PDL and runtime ticket variants remain in the search.

`--trials` accepts a paired controls file from the same emitter and checkpoint. `evidence.py` uses nearby prefix lengths to rank changes by median paired gain discounted by median absolute deviation. It closes ownership changes over both measured plans and the destination. Independent fields or disjoint assignments can be joined. On a restart it also tests applying a change to only the more expensive occurrences according to CUPTI. At most one third of a screen uses these proposals. Replays on the new parent decide promotion. Repeat the flag to combine observations from multiple baselines. Resume checks all report digests. The `--interactions` sweep measures the handoff and maximum at each degree of warp overlap, then remeasures ticket queues on the new assignments. It takes the last indexed schedule from the first pass, preserved under `peers` in the extended search file. If that schedule uses a smaller team or omits an implementation, its unavailable controls are skipped. Omit `--arms` to trace all available variants in a new report.

`warp_qwen4_signals.py` replays selected arms and their immediate controls on the same prefix bank, outside the latency benchmark. It stores per-step CUPTI measurements and reports the change in summed PDL overlap, total overlapping duration, span and the original paired event time in microseconds. Changing a launch cut changes the number of intervals. A long overlap can include a long wait. Use the independent latency test for promotion.

`stripe.cut` matches an independent BF16 projection and a nested fold by their instruction ranges, operands and consumers. It rejects a second observer or an early read from the current launch. It can divide each group of 16 side results at any row. The early CTAs publish their rows to global memory. The remaining rows execute in the next reduction's warps and use its existing shared-memory barrier. Whole-branch placements are the endpoints. The split starts near the predicted last full resident wave. Actual resource limits and replay timings decide promotion.

The key and transpose streams have independent warp ranks. Query rows and shared keys can stay live across different tile widths. Both these jobs and the first half of a split projection support full-grid issue, cyclic scheduling, or one or more ticket queues with an optional static prefix. Use `--stripes` to compare these on identical inputs. With `--incumbent`, the report recomputes the paired latency against the starting plan from raw samples. Without it each row uses the named control. The `--masks` test pairs each batch with the same short-input cutoff. Large comparison sets stage prefix snapshots on the host outside timing.

The [first pass](../results/inst-qwen4-lift-h100.json.gz) explores the additional handoff, packet and queue options. The [exchange pass](../results/inst-qwen4-exchange-h100.json.gz) reserves up to half the proposals for alternate partitions and transfers between context regions. It removes dead sparse selection during dense-region profiling, as in deployment. `exchange.py` follows all instruction assignments shared by either partition until it finds common cuts. It can move one repeated shape, several groups or an entire schedule. It also asks `ready.split` for every contiguous interval it can describe, splits at consumer boundaries and assigns a CTA width to each ready set. The width depends on the number of independent warp jobs and the target number of resident CTAs per SM. On `--resume --extend`, the exchange search also isolates each global option that differs between regions while keeping the local assignments fixed. Legal plans still need compilation, exact replay and fresh confirmation.

The [current search](../results/inst-qwen4-flow-h100.json.gz) also varies the scope of ordered reductions, independent branches and operand issue. On restart it freezes a donor from each region and revisits one or two field changes around the incumbent and promising screens. The distance counts a change repeated across layers once. Up to a quarter of the proposal budget can go to these neighbors. Other proposals include independent index grid, histogram grid and selection cutoff changes for live indexed lengths.

The [earlier paired trials](../results/inst-qwen4-spans-h100.json.gz) use `--spans` with `inst-qwen4-exchange-h100.json.gz` as the starting policy for all four control lengths. Each row names its own reference. Compare changes to nested reduction ownership, register issue, side stream assignment and publication independently. For routed tiles, `full-1` and `full-8` keep the 768-CTA grid, while `ticket-*` caps it at 264 workers. Compare `phase-atomic` with `phase` for a fixed cooperative grid. For the earlier projection and handoff experiment, omit `--spans` and pass `inst-qwen4-previous-h100.json.gz` as the parent.

The [controlled connection trials](../results/inst-qwen4-connections-h100.json.gz) fix a parent for all lengths. Compare queues with the same static worker grid. Compare atomic and named handoffs at the same group size and register layout. A whole-screen delta can include many other changes. At full capacity the exact packets and verification graphs leave little spare device memory. The test harness parks inactive recurrent snapshots on the host and restores them before timing.

The verifier checks residency for each compiled function before capture. `--tile-widths` lets the layout search remove or adjust the scalar projection widths for each window size. A width that fails the native occupancy check is recorded under `infeasible` and skipped. A scalar grid can become infeasible when sharing a register packet across positions. In that case `window.fit_projection` selects a feasible CTA width by resident row coverage, preserving complete row teams. The benchmark records these changes in `resized`.

The [cross-position layout search](../results/inst-qwen4-layout-h100.json.gz) compares warp counts, reuse factors and independent reads of the latest history slots separately at widths 2, 3, 4, 6 and 8. Every screen compares logits to sequential execution. Its unit is the full graph replay, including rejected positions, before draft and commit overhead. It confirms the best two neighbors on fresh paired trials, then tests the isolated winner against the original graph. The application uses the checked-in layout when its emitter hash matches. Use `--resume` to continue from the last completed width. To evaluate a new layout, save the current archive and put the new report at `$results/inst-qwen4-layout-h100.json.gz` before running `warp_qwen4_window_check.py` and the comparison.

The last command repeats the earlier window pilot with the common parent. It keeps several alternative layouts in memory at once. The full-window engine runs below use the selected layouts and the new single-position policy.

The [discovery trials](../results/inst-qwen4-discovery-h100.json.gz), [transfer trials](../results/inst-qwen4-transfer-h100.json.gz), [first full sweep](../results/inst-qwen4-staged-h100.json.gz) and [window pilot](../results/inst-qwen4-windows-h100.json.gz) include unsuccessful choices. These runs used earlier emitter versions. They are evidence for finding candidates. Use the final policy for deployment.

## Earlier single-position search

The earlier [qualified policy](../results/inst-qwen4-converged-h100.json.gz) served as the control for the earlier full-window searches. The previous [246-schedule search](../results/inst-qwen4-fp8-h100.json.gz) supplies a common parent. Reproduce the two passes and fresh validation from the repository root using the environment above.

```bash
out="$PWD/.agentlog/qwen4-convergence"
mkdir -p "$out"
na run python -m qwen4.converge --model "$model" --output "$out/loops.json.gz"
na run python -m qwen4.converge --model "$model" --output "$out/loops.json.gz" --resume --extend
na run python -m qwen4.qualify --model "$model" --search "$out/loops.json.gz" \
    --output "$out/qualified.json.gz" --seed 20470
```

Use `--resume` alone after interruption. To explore beyond a previous stop, copy the qualified file to a new working file and use `--resume --extend`. This retains the measured schedules, opens another pass over untested neighbors including cross-token hints and removes the old qualification. Run `qualify` again before deployment.

* Profile the current graph with CUPTI. Measure ordered variants on three causal prefixes per cache regime. Keep context specialists for crossover. Reject launches with no resident CTA and compare the top two eligible candidates with the current winner in seven fresh shuffled rounds.
* Promote when the geometric mean of median latency ratios and the median paired round both improve by more than 0.4%. At least two thirds of paired rounds must improve, with under 1% median paired regression at every length. A promotion resets patience and triggers a new profile.
* After two misses, reprofile and try wider changes. Stop after four consecutive misses in refinement or when the bounded proposal search yields no unseen feasible schedule. This measures a plateau within the search budget. The optimizer can still miss better placements.
* Validate on other prefixes, including a transition at position 2051 and short prompts with an indexed cache. Every ordered candidate must reproduce the parent’s logits and greedy tokens at every checked step. Both searches preserve the FP32 reduction order.

## Continue the original experiment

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
| Ordered PV dominates | Stage 32, 64 or 128 packed value and BF16 probability elements per lane. Try a PDL edge from softmax | More registers and extra tail work |
| Group selection dominates | Use a 512-thread radix selector and ordered compaction | Shared atomics, ties and bounded capacity |
| A recurrent update blocks gate normalization | Issue independent gate reads and sigmoid before the PDL wait. Also test early normalization weights or E4M3 down-projection tiles | Concurrent residency and longer register lifetimes |
| A late launch has spare bandwidth | Issue first-layer weight hints from the preceding vocabulary projection by CTA or sampled SM | Duplicate or missing hints and contention with logits. CUDA retains physical SM ownership |

Each routed dot uses four E4M3 m16n8k32 instructions per 128-wide block. The token column is replicated to fit the MMA operand. One activation scale per 128 columns and one weight scale per 128 by 128 tile are applied before the ordered FP32 reduction. The recurrent path uses the FlashInfer value-major state layout. The indexed path pools complete groups of four, scores normalized rotated keys, selects 512 groups, and appends up to three tail tokens. The earlier single-CTA selector ranks nonnegative scores one byte at a time and compacts larger scores before threshold ties, in index order within each group. It exits early if all groups fit. The earlier control falls back to PyTorch top-k at capacities above 32771. The full-window policy instead uses the live-key selector in `index.cuh` through the context limit. PyTorch also supplies the final argmax.

`observe.py` uses WarpFactory's CUPTI timeline. Individual durations can overlap. `placement.py` uses measured register counts, shared memory and device limits to propose widths by matrix dimensions. The compiler checks actual CUDA occupancy before graph capture. `tune.py` combines cost-weighted mutation with crossover between context leaders and larger mutations after plateaus. `validate.py` fits context intervals with a switch penalty, compares matched prefetch and width controls, then retimes on independent prefixes.

## Matched vLLM run

Use a separate environment for [the upstream Qwen4 vLLM build](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B). The archived run used [vLLM 0.35.0rc1.dev887+g5d8fb5b03](https://wheels.vllm.ai/5d8fb5b037fee1be5cb579ce992bf22ca201882e/vllm-0.35.0rc1.dev887%2Bg5d8fb5b03-cp311-abi3-manylinux_2_28_x86_64.whl), Python 3.12, PyTorch 2.14.0+cu130, Transformers 5.25.1 and FlashInfer 0.7.6.post1. Set `vpython` to the absolute path of that Python executable. WarpFactory used PyTorch 2.14.1+cu130. The engines run sequentially in one GPU allocation.

```bash
export model out vpython
na run bash -eu <<'RUN'
bench=tests/script/warp_qwen4_compare.py
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
"$vpython" "$bench" --engine vllm --model "$model" --output "$out/device.json"
"$vpython" "$bench" --engine vllm --model "$model" --cpu-offload --output "$out/host.json"
python "$bench" --engine warp --model "$model" --output "$out/warp.json"
RUN
python -m qwen4.compare --warp "$out/warp.json" --vllm "$out/device.json" \
    --offload "$out/host.json" --output "$out/comparison.json.gz"
```

The benchmark supplies identical tokenized prompts with batch one, 8448 positions, BF16 KV, greedy decoding, no speculative head and no prefix caching. Each request generates 65 IDs, measuring 64 decode steps after prefill and the first ID. Take the median of seven runs after one warmup per length. WarpFactory restores a post-prefill snapshot outside the timer and measures synchronized wall time through the final token transfer. vLLM uses the engine's first-to-last token timestamps. The join checks the GPU UUID, model index, prompt hashes and interval. Pass `--policy "$out/qualified.json.gz"` to the WarpFactory command to compare a freshly tuned policy.

[Recorded samples and generated IDs](../results/inst-qwen4-vllm-h100.json.gz) include the CPU and GPU n-gram placements. vLLM used asynchronous scheduling, FULL_AND_PIECEWISE graphs, FlashInfer autotuning and the default TritonExperts MoE configuration. It logged a missing H100 preset for 256 experts and width 512. Each engine follows its own greedy sequence, so the results measure latency with potentially different expert routes. See the [results and accuracy limitations](../../../agents/knowledge/warp-factory.md#qwen4-fp8-on-sm90a).

### Matched full-window and ordinary-text runs

Use the same vLLM environment above. Keep the policy and the bank from the full-window procedure. The loop compares the two engines both in single-position mode and with up to seven proposals. The separate CPU-offload baseline measures the learned n-gram embedding placement, which is independent of speculative n-gram proposals.

```bash
export model out vpython
na run bash -eu <<'RUN'
bench=tests/script/warp_qwen4_compare.py
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
base=(--model "$model" --capacity 1048576 --rounds 3 --steps 64)
sweep=(--lengths 16 256 1024 2048 4096 8192 16384 32768 65536 131072 262144 524288 786432 1048511)
text=(--text-prompts experiments/warp_factory/qwen4/holdout.json)
for n in 0 7; do
  "$vpython" "$bench" --engine vllm "${base[@]}" "${sweep[@]}" --gpu-memory-utilization .99 \
      --ngram "$n" --output "$out/v$n.json"
  "$vpython" "$bench" --engine vllm "${base[@]}" "${text[@]}" --gpu-memory-utilization .99 \
      --ngram "$n" --output "$out/text-v$n.json"
  python "$bench" --engine warp "${base[@]}" "${sweep[@]}" --prefix-bank "$out/bank" \
      --policy "$out/flow.json.gz" --ngram "$n" --output "$out/w$n.json"
  python "$bench" --engine warp "${base[@]}" "${text[@]}" --policy "$out/flow.json.gz" \
      --ngram "$n" --output "$out/text-w$n.json"
done
"$vpython" "$bench" --engine vllm "${base[@]}" "${sweep[@]}" --cpu-offload --output "$out/offload.json"
RUN
python -m qwen4.compare --warp "$out/w0.json" --vllm "$out/v0.json" --offload "$out/offload.json" \
    --warp-window "$out/w7.json" --vllm-window "$out/v7.json" --output "$out/full.json.gz"
python -m qwen4.compare --warp "$out/text-w0.json" --vllm "$out/text-v0.json" \
    --warp-window "$out/text-w7.json" --vllm-window "$out/text-v7.json" --output "$out/holdout.json.gz"
```

The benchmark excludes prefix work and the first generated ID. WarpFactory uses synchronized wall time including output transfer. vLLM reports engine first-to-last token time. Each row is the median of three 64-output intervals after warmup. The matched comparisons are `vllm` and `verified`. The diagnostic `verified_vs_direct` changes both engine and decoding method. Inspect the per-trial acceptance trace in `warp_window.results[].samples[].commits`. Each pair gives the number of positions evaluated and outputs committed. Repeated records favor suffix matching. The separate [five text prompts](holdout.json) include prose, code, arithmetic and Chinese.
