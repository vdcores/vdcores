# Qwen4-35B-A3B-FP8 decode on one H100

**The matched runs missed the 40% latency reduction target.** Ordinary WarpFactory (WF) had 30.1% lower geometric mean latency than ordinary vLLM across 14 prompt lengths. With up to seven n-gram drafts on both engines, WF latency was 0.7% lower. At 16 prompt tokens, reaching 40% requires 2.278 ms and leaves a gap of 0.158 ms. At 1,048,511 prompt tokens, reaching 40% requires 2.387 ms and leaves a gap of 0.592 ms.

## How to read the measurements

Each time is **milliseconds per emitted decode token** at batch one. The token interval excludes prefill and the first generated ID. Each trial emits 65 IDs and times the last 64. Each row gives the median of three trials after warmup. The longest request reaches the checkpoint limit of 1,048,576 positions. Both engines used the same H100 80 GB HBM3 UUID, FP8 checkpoint index, tokenized prompts, BF16 KV and greedy decoding. No prefix cache was enabled. The vLLM samples are from the earlier benchmark on this same GPU. The vLLM build was `0.35.0rc1.dev887+g5d8fb5b03` with the learned n-gram table on device.

WF uses synchronized wall time through output transfer. The verified mode includes drafting, fallback and state commit. vLLM reports first-to-last token timestamps inside the engine. Reductions use `1 − WF / vLLM` at each length and a geometric mean of ratios. Negative reductions mean WF was slower. The last column changes both the engine and the decoding method. It measures the benefit over a deployment with speculation turned off in vLLM.

### Repeated records

| Prompt tokens | Ordinary WF | Ordinary vLLM | Reduction | Verified WF | vLLM n-gram | Reduction | Verified WF vs ordinary vLLM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2.436 | 3.796 | 35.8% | 1.634 | 1.243 | -31.4% | 57.0% |
| 256 | 2.447 | 3.801 | 35.6% | 1.388 | 1.251 | -11.0% | 63.5% |
| 1,024 | 2.487 | 3.806 | 34.7% | 1.326 | 0.968 | -37.0% | 65.2% |
| 2,048 | 2.611 | 3.847 | 32.1% | 1.735 | 1.378 | -25.9% | 54.9% |
| 4,096 | 2.616 | 3.859 | 32.2% | 1.797 | 2.155 | 16.6% | 53.4% |
| 8,192 | 2.624 | 3.863 | 32.1% | 1.735 | 1.976 | 12.2% | 55.1% |
| 16,384 | 2.643 | 3.887 | 32.0% | 1.776 | 2.282 | 22.2% | 54.3% |
| 32,768 | 2.731 | 3.909 | 30.1% | 1.782 | 1.689 | -5.5% | 54.4% |
| 65,536 | 2.736 | 3.703 | 26.1% | 1.788 | 2.099 | 14.8% | 51.7% |
| 131,072 | 2.754 | 3.730 | 26.2% | 1.792 | 1.802 | 0.5% | 52.0% |
| 262,144 | 2.792 | 3.762 | 25.8% | 1.835 | 2.431 | 24.5% | 51.2% |
| 524,288 | 2.852 | 3.837 | 25.7% | 1.898 | 1.777 | -6.8% | 50.5% |
| 786,432 | 2.917 | 3.923 | 25.7% | 1.848 | 1.930 | 4.3% | 52.9% |
| 1,048,511 | 2.979 | 3.978 | 25.1% | 2.015 | 2.194 | 8.2% | 49.3% |
| **Geometric mean** | 2.682 | 3.835 | 30.1% | 1.729 | 1.741 | 0.7% | 54.9% |

Repeated records can make draft acceptance unusually high. Verified WF had 54.9% lower latency than ordinary vLLM on this sweep. This mixed comparison changes the decoding method and cannot establish the matched target. With vLLM's learned embedding on the CPU, ordinary WF had 31.6% lower latency. See the [samples, prompt hashes, commit traces and generated IDs](../results/inst-qwen4-full-window-h100.json.gz).

The [previous run](../results/inst-qwen4-radix-full-window-h100.json.gz) measured 2.924 ms geometric mean for ordinary WF on the same prompts. The new schedule reduced that time by 8.3% and reproduced all 42 ordinary output sequences. Its median was lower at all 14 measured lengths.

### Independent short prompts

| Prompt tokens | Ordinary WF | Ordinary vLLM | Reduction | Verified WF | vLLM n-gram | Reduction | Verified WF vs ordinary vLLM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 2.437 | 3.800 | 35.9% | 2.630 | 3.560 | 26.1% | 30.8% |
| 24 | 2.435 | 3.802 | 35.9% | 2.839 | 5.220 | 45.6% | 25.3% |
| 30 | 2.436 | 3.801 | 35.9% | 2.809 | 2.215 | -26.8% | 26.1% |
| 28 | 2.436 | 3.801 | 35.9% | 2.136 | 3.601 | 40.7% | 43.8% |
| 31 | 2.436 | 3.801 | 35.9% | 2.609 | 5.007 | 47.9% | 31.4% |
| **Geometric mean** | 2.436 | 3.801 | 35.9% | 2.592 | 3.751 | 30.9% | 31.8% |

The [five prompts](holdout.json) include prose, arithmetic, code and Chinese. Ordinary WF latency was 35.9% lower than ordinary vLLM. Verified WF latency was 30.9% lower than speculative vLLM. [Raw samples](../results/inst-qwen4-holdout-h100.json.gz) include the number of outputs accepted per WF call.

### Correctness and scope

* Every logit matched the parent over 16 consecutive steps at each of the 14 lengths in both searches. In a separate paired CUDA-event replay the [first search](../results/inst-qwen4-replicas-h100.json.gz) moved from 2.692 to 2.455 ms at 16 tokens and from 3.239 to 2.995 ms at 1,048,511 tokens. The [feedback pass](../results/inst-qwen4-flow-h100.json.gz) retained the same schedules in every region and again matched the parent logits.
* Verified WF reproduced the complete ordinary WF output on every timed request. The rejection test forces early and late mismatches and checks every accepted logit, recovered continuation, recurrent state and appended cache row through the limit.
* The engines run independently. Their complete 65-ID outputs matched on 2 of 42 ordinary trials across lengths and 3 of 15 on short text. vLLM generated more than one sequence across repeats at 10 of 14 lengths. Different continuations can change expert routes and draft acceptance. These measurements do not establish quality equivalence.

## What changed the schedule

The [first search](../results/inst-qwen4-replicas-h100.json.gz) opened new cuts and operand placements. The [second](../results/inst-qwen4-flow-h100.json.gz) also proposed edits using two sets of paired controls. Together they timed **1,494 candidates over 70 rounds** and promoted 12 changes, including one after a restart. Every region stopped after three rounds without a confirmed gain, then restarted with new choices and reached the same stopping condition. The counts include candidates retimed against different parents.

The first search promoted four placements that rebuild the rank in the consumer CTA, seven combinations and one change to operand issue. The feedback pass then timed 320 alternatives in 24 rounds. These included 41 standalone edits derived from the controls, 37 compatible combinations of edits and 17 edits restricted to the more expensive occurrences of each range. None of the 320 passed confirmation.

Clearing the local assignments and keeping the first short profile’s operand bindings yielded 2,537 proposed moves in 38 families before legality checks and deduplication. This count describes one starting point. It excludes combinations formed during search.

| Profiled lengths | Rounds by pass | Front/back warps, rank owner | History offset and issue | Reuse per warp | Reduction copies and maximum |
|---|---:|---|---|---|---|
| 16–1,024 | 12 + 6 | 40 × 16/4, CTA | 30 × 0 early | 10 × 4 heads, 2 keys | 10 × 1 shared |
| 2,048–32,768 | 10 + 6 | 40 × 16/4, CTA | 30 × 0 early | 10 × 2 heads, 2 keys | 10 × 1 atomic |
| 65,536–262,144 | 12 + 6 | 40 × 16/4, CTA | 30 × 0 early | 10 × 2 heads, 2 keys | 10 × 2 atomic |
| 524,288–1,048,511 | 12 + 6 | 40 × 16/4, CTA | 30 × 0 early | 10 × 2 heads, 2 keys | 10 × 2 atomic |

Counts before × indicate occurrences per decoded token. The history offset identifies the first warp of a four-warp team. Early issue moves independent products before dependency acquire. The compiler can give those warps row updates as well. Rank ownership chooses one lookup per CTA or per warp.

* The compiler moves a pure conversion across the global publication point. Each output warp rebuilds the values it reads, including BF16 rounding, group maximum, FP8 conversion and register shuffles. Independent work prepares probabilities and the shared branch. Only operands with completed writers can move ahead of a PDL wait.
* The compiler can put independent projection ranges on one grid, then co-schedule their cache writes. In the recurrent path it can repeat history arithmetic in multiple CTAs while leaving each state update with a single writer. Contracting the bottom levels of a shuffle reduction increases work per lane and leaves space for more rows.
* The legal moves depend on registered operand adapters. Schedule transfer and combination operate on instruction coverage. The search does not implement an arbitrary CUDA importer or bind CTAs to physical SMs.

### Earlier cross-cut and mask searches

Across the [cross-cut search](../results/inst-qwen4-stripes-h100.json.gz), the [mask search](../results/inst-qwen4-mask-search-h100.json.gz) and the [radix search](../results/inst-qwen4-radix-h100.json.gz), the optimizer measured **1,530 candidates in 88 rounds** and promoted 13 changes. Of these, 3 came after restarting from a plateau. Every length group reached three consecutive rounds without confirmation in each pass. A candidate can recur under a different parent. The stopping condition applies to this search budget and the available instruction variants.

| Profiled lengths | BF16 rows early + late | Query heads × keys per warp | Softmax copies | Mask tiles per CTA | PDL to value reduction |
|---|---:|---:|---:|---:|---|
| 16–1,024 | 8 + 8 | 4 × 2 | 1 | Inactive | Yes |
| 2,048–32,768 | 8 + 8 | 2 × 2 | 1 | 1 | Yes |
| 65,536–262,144 | 7 + 9 | 2 × 2 | 1 | 1 | Yes |
| 524,288–1,048,511 | 8 + 8 | 2 × 2 | 1 | 4 | Yes |

* The first launch splits the independent BF16 branch into groups of 16 rows. Some rows share the FP8 input projection's grid. The rest run on warps that also perform the next FP8 reduction. This eliminates the global write and read of each deferred result. The reduction's existing shared-memory barrier publishes those rows.
* A warp reuses keys across multiple query heads. Independent value transposes can run before or after these warp jobs. The next stage retains its score fragments in registers through maximum and sum, then writes rounded BF16 probabilities. The normalizer can duplicate the reduction to parallelize disjoint output writes.
* Each mask tile covers 512 pooled keys. Positive batch sizes use a single CTA scan over all warp ballot counts up to the short-input cutoff. Larger inputs issue several masks together, then publish a single arrival. The last worker keeps the exact threshold and physical order of ties.

### Earlier work on nested reductions

The [ownership search](../results/inst-qwen4-ownership-h100.json.gz) measured **1,100 candidate schedules in 43 rounds**. It promoted 16 changes, including 6 after reopening the four regions. A schedule can recur under a different parent. Every region stopped after three rounds without a confirmed gain both times. This is a bounded search over implemented instruction variants.

* **Nested folds.** All 40 expert output projections per token keep the intermediate local. A CTA owns 16 output channels for all eight contributors. Two warps per contributor split the four K groups. Each lane keeps the same order of FP32 additions and BF16 conversions. Weight fragments enter registers before waiting on the incoming quantized activation.
* **Independent reads.** The compiler can move loads and three history products ahead of a projection's completion. It waits for the final term before forwarding a trigger. Output projections can issue their residual and coefficient reads separately when the earlier writers are complete.

| Profiled length range | Rounds | Early history issue | Early output operands |
|---|---:|---|---|
| 16–1,024 | 12 | 30 × 16 warps | 40 × 4 warps, both |
| 2,048–32,768 | 10 | 30 × 2 warps | 40 × 8 warps, both |
| 65,536–262,144 | 11 | 30 × 16 warps | 40 × 4 warps, both |
| 524,288–1,048,511 | 10 | 30 × 8 warps | 40 × 8 warps, residual |

The table counts applications of each layout per token and warps per CTA. “Both” means the output projection stages both the incoming residual and its four coefficients. The largest improvement after restarting came from transferring the 65,536–262,144 policy to the longest region, saving 44.3 µs per token in confirmation. Its state-update width, history overlap and output placement changed together. The longest region later stopped after three more rounds without promotion.

### Earlier packet and exchange passes

The [packet and handoff search](../results/inst-qwen4-lift-h100.json.gz) and [exchange search](../results/inst-qwen4-exchange-h100.json.gz) measured 1,306 candidates over 63 rounds and made 20 promotions.

* **Weight traffic.** For the 30 projections with 12,352 rows, 1,236 of 61,410 sampled eight-value records would need a repair at base exponent 108. At 110 the count was 141. For ten 9,216-row projections the count fell from 391 to 58 out of 20,470. Repair records preserve the full BF16 values. The compiler can schedule the unpack before or after PDL acquire. The large vocabulary projection retained 108.
* **Ordered reductions.** Independent warps fetch contiguous terms and can convert operands ahead of their turn. A 32-float shared buffer passes just the running accumulator. The controlled timings below show why this is worth trying on longer reductions. Eager conversion, broadcast, term count and the size of the warp group are separate decisions.
* **Changing partitions.** The exchange search finds common cuts by following instruction ownership across two plans. It can transplant one repeated group, a combination, or an entire plan. It also repartitions the available warp ranges on read and write hazards with separate widths for each ready set. A combined short-context change saved 106–111 µs per token in confirmation. Reusing the 65,536–262,144 plan at the three longest lengths saved 44–46 µs. These are whole-plan effects.
* **Changing connections.** With the warp placement fixed, programmatic dependent launch (PDL) from gated normalization to the output projection saved 46–50 µs across 65,536–262,144 in the first search and 32–34 µs across 2,048–32,768 in the exchange search. PDL lets independent weight loads start early. The consumer still waits for its activation.

The exchange pass screened 56 single-group transfers, 54 multi-group transfers, 54 fresh partitions built from ready sets and 12 whole-region transfers. The fresh partitions cost a median 121.5 µs more than their own parents. None won alone. A promising transfer can still contribute to a combination. Of the five confirmed changes in this pass, one was a whole-region transfer and four combined changes.

## Controlled costs of composition and connection

### Rebuilding private values at use

Each cell is the median paired change in **µs per token** over nine shuffled eight-step trials. Negative values are faster. Each experiment uses the final indexed schedule of a single parent across all four lengths. In particular, the 16-token measurement here still runs index maintenance. Use the end-to-end table above for short-prefix latency. These controls ran on a second H100. Compare each row with its control on that device.

The [39 paired controls](../results/inst-qwen4-replica-controls-h100.json.gz) use the archived radix parent. Rebuilding a private operand avoids both a global arrival and a round trip for each group. The measurement includes the additional arithmetic. Early residual reads and overlap across the launch cut were valuable. Moving just the scales was inconclusive.

| Change | Control | 16 | 2,048 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| Publish conversion after global arrivals | Prior indexed policy | +16.4 | +15.8 | +16.2 | +15.6 |
| Read residual and probability early | Global publication | −53.0 | −55.7 | −53.4 | −53.7 |
| Rebuild conversion per consuming warp | Global publication | −101.3 | −100.1 | −100.5 | −102.5 |
| Early residual and coefficients | Rebuild | −33.7 | −34.8 | −32.8 | −31.4 |
| Early probabilities | Rebuild | −3.0 | −5.3 | −3.6 | −3.3 |
| Early scales | Rebuild | +1.9 | −2.6 | +0.5 | +3.7 |
| All three early | Rebuild | −47.2 | −47.2 | −47.3 | −45.3 |
| Disable PDL on this edge | All three early | +96.2 | +94.6 | +96.6 | +94.2 |
| Issue packets serially | All three early | +35.5 | +34.9 | +34.8 | +34.3 |
| Defer shared rows and probabilities | All three early | +48.9 | +45.6 | +47.9 | +46.7 |
| Move rank lookup into consuming CTA | Deferred | −59.4 | −60.5 | −61.9 | −60.8 |
| Look up rank in each warp | One lookup per CTA | +2.3 | +3.8 | +3.0 | +3.7 |
| Pack independent projections and writes | Prior indexed policy | −49.6 | −48.0 | −49.0 | −48.4 |
| Two terms per lane | Prior indexed policy | −13.6 | −13.3 | −11.8 | −15.6 |
| Rebuild history inputs at use | Prior indexed policy | −27.4 | −25.5 | −27.5 | −26.1 |
| Move history team by eight warps | Rebuild history | −6.4 | −6.4 | −6.7 | −9.1 |
| Combine four changes | Prior indexed policy | −213.9 | −211.5 | −212.3 | −212.3 |
| Also rebuild the rank | Four changes | −6.5 | −9.8 | −10.1 | −9.6 |

### Checking the same costs after changing the partition

The [41 follow-up controls](../results/inst-qwen4-interactions-h100.json.gz) use the longest region’s schedule at the first plateau, before restart. The three load placements affect 81 projections. The carry handoff uses either a named barrier or block-scoped atomic polling in ten ordered folds. The independent maximum can also use an atomic operation. Those comparisons move in different directions. Differences near one microsecond also appear between identical schedules.

| Change | Control | 16 | 2,048 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| Same eight warps load and compute | First plateau | +47.3 | +49.0 | +49.1 | +49.7 |
| Four of eight warps also load | First plateau | +1.5 | +4.0 | +5.0 | +2.9 |
| Disjoint load and compute teams | First plateau | +0.4 | +1.0 | +2.0 | −0.0 |
| Atomic handoff, same warps | Named handoff | +6.0 | +70.3 | +66.2 | +66.4 |
| Atomic handoff, partial sharing | Named handoff | +7.4 | +68.8 | +67.7 | +69.2 |
| Atomic handoff, disjoint | Named handoff | +6.6 | +68.1 | +66.9 | +70.3 |
| Shared maximum, disjoint | Atomic maximum | +1.3 | −2.1 | +2.6 | +1.3 |
| Issue history products early, offset 8 | Products after acquire | +8.4 | +7.9 | +7.3 | +7.0 |
| 264 cyclic workers, key tiles | Uncapped key grid | +20.0 | +132.2 | +169.4 | +169.5 |
| Eight queues, key tiles | Cyclic key grid | +32.1 | +34.5 | +28.9 | +27.4 |
| Eight queues after one wave, key tiles | Cyclic key grid | +30.9 | +30.2 | +23.8 | +23.9 |
| 264 cyclic workers, routed tiles | Uncapped routed grid | +48.4 | +52.9 | +52.5 | +52.3 |
| One queue, routed tiles | Cyclic routed grid | +267.5 | +267.9 | +269.2 | +267.5 |
| Eight queues, routed tiles | Cyclic routed grid | +333.1 | +332.9 | +334.2 | +332.8 |
| Eight queues after one wave, routed tiles | Cyclic routed grid | +181.2 | +180.9 | +181.8 | +180.1 |

Queue comparisons keep 264 workers and the same tile code. The cost of capping parallelism appears separately in the cyclic rows. A fixed first wave decreased the ticket cost, but the regular tiles still favored a full grid. In the first experiment eight queues cost about 250 µs relative to cyclic assignment on the routed tiles. On the new assignment that difference grew to about 333 µs. The optimizer retains the ticket variants and rechecks them when the work changes.

### Does more overlap help?

The [first profiles](../results/inst-qwen4-replica-controls-signals-h100.json.gz) and [follow-up profiles](../results/inst-qwen4-interactions-signals-h100.json.gz) replay the same policies and prefixes on the same GPU as their controls. PDL overlap is the sum of intersections between the physical kernel intervals on each annotated dependency. Each cell shows the change in µs per token against the corresponding control above. Overlap is a difference of medians from five CUPTI samples. Latency comes from the separate uninstrumented paired trials.

| Change vs its control | PDL overlap at 16 | Latency at 16 | PDL overlap at 1,048,511 | Latency at 1,048,511 |
|---|---:|---:|---:|---:|
| Rebuild vs global publication | −221.3 | −101.3 | −197.3 | −102.5 |
| Earlier reads on the rebuild path | −55.5 | −47.2 | −63.5 | −45.3 |
| Disable this PDL edge | −98.1 | +96.2 | −92.1 | +94.2 |
| Two terms per lane | +245.7 | −13.6 | +245.5 | −15.6 |
| Combine four changes | −191.4 | −213.9 | −192.3 | −212.3 |
| Also rebuild rank | +80.4 | −6.5 | +86.2 | −9.6 |
| Share all eight load warps | +125.4 | +47.3 | +172.1 | +49.7 |
| Atomic handoff, disjoint | −4.8 | +6.6 | +15.4 | +70.3 |
| Eight queues after a fixed wave | +5.2 | +181.2 | +32.3 | +180.1 |

Removing an intermediate can shrink both the useful work and the overlapping intervals. Removing PDL on the rebuilt path also shrank the overlap, but delayed the consumer. Conversely, sharing load and compute warps increased overlapping time while slowing the graph. Kernel intervals include waits. A change in the sum alone cannot predict the sign of the latency change.

### Earlier cross-cut placement and runtime queues

The [36 paired changes](../results/inst-qwen4-cuts-h100.json.gz) hold the indexed parent fixed across four lengths. Values are median paired **µs per decode token** over nine shuffled trials of eight steps on a second H100. Negative changes are faster. Each change has its own control. All logits matched and the counters returned to zero.

| Change | Control | 16 | 2,048 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| All 16 rows early, generated split code | Parent | +10.1 | +9.4 | +10.8 | +10.5 |
| All 16 rows late | All early | −2.7 | −4.5 | −3.9 | −4.3 |
| 8 early and 8 late | All early | −18.0 | −16.8 | −16.4 | −15.5 |
| 9 early and 7 late | All early | −17.6 | −16.9 | −18.4 | −17.5 |
| Late rows after packet loads | 8 + 8, before loads | +29.0 | +27.0 | +25.8 | +23.0 |
| Late rows after PDL wait | 8 + 8, before loads | +48.9 | +50.0 | +48.3 | +44.7 |
| Ordinary stream edge | 8 + 8, PDL | +88.7 | +88.0 | +87.8 | +86.9 |
| Keep scores in registers | Parent | −1.3 | −21.1 | −21.2 | −20.7 |
| Atomic maximum | Shuffle and shared maximum | +0.1 | −0.8 | −1.7 | −2.0 |
| Two heads and two keys | Parent | +8.6 | −11.1 | −9.5 | −11.7 |
| 8 + 8 with key reuse and retained scores | Parent | −3.4 | −39.9 | −36.1 | −38.5 |
| 264 cyclic workers | 8 + 8, full grid | +536.7 | +536.3 | +536.1 | +535.3 |
| One queue | 264 cyclic workers | −279.5 | −276.8 | −277.2 | −277.2 |
| Eight queues | 264 cyclic workers | −363.3 | −362.5 | −361.7 | −363.4 |
| Eight queues after one static wave | 264 cyclic workers | −355.1 | −355.6 | −353.4 | −355.5 |
| 264 cyclic workers for key tiles | Full grid for key tiles | +6.1 | +129.5 | +168.8 | +168.4 |
| Eight queues for key tiles | 264 cyclic key workers | +33.6 | +32.7 | +28.3 | +28.6 |

A capped grid can create an imbalance that tickets help correct. On the split projection, eight queues saved about 363 µs against the cyclic worker cap. Against the original uncapped parent they cost 166–169 µs. In contrast, adding tickets to the already capped key tiles slowed them further. Use `flow_report --incumbent` to compute these comparisons directly from the paired samples. The branch issue trials also show that deferring too much work beyond the activation wait can erase the benefit of the split.

### Mask publication and selection

The [12 paired variants](../results/inst-qwen4-masks-h100.json.gz) cover nine lengths. This subset shows µs per token relative to the original placement at the same 8,192-group cutoff. The trial starting at 32,768 tokens crosses from the single-CTA reduction to global mask publication during decoding.

| Change | Control | 2,048 | 8,192 | 16,384 | 32,768 | 131,072 | 524,288 | 1,048,511 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 tile per CTA | Original | −16.5 | −27.8 | −29.5 | −14.5 | −5.4 | +5.6 | +20.8 |
| 2 tiles per CTA | Original | −18.5 | −26.8 | −29.3 | −13.1 | −3.1 | −9.1 | −3.7 |
| 4 tiles per CTA | Original | −16.4 | −23.6 | −29.0 | −9.7 | −0.4 | −8.0 | −19.2 |
| 8 tiles per CTA | Original | −16.6 | −26.7 | −31.3 | −10.2 | −0.7 | −9.1 | −21.9 |
| 16 tiles per CTA | Original | −16.5 | −25.9 | −30.0 | −11.4 | −0.3 | −7.0 | −20.9 |

Batching helps where the cost of collecting many CTA arrivals dominates. At 131,072 the wider batches provided little benefit. At the limit, the one-tile version increased latency while the eight-tile version reduced it. This is why the width stays in the per-region search.

### Nested reductions, side branches and runtime work assignment

The [33 paired variants](../results/inst-qwen4-spans-h100.json.gz) use the same indexed parent at every length. Each cell is a median paired **change in µs per decode token** over nine shuffled trials of eight steps. Negative values are faster. All variants reproduced every parent logit and reset their counters. These are full-graph CUDA events on a separate H100. Compare each row with its own control.

| Change | Reference in archive | 16 | 2,048 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| Keep both reductions inside a CTA | `incumbent` | -43.7 | -43.1 | -42.0 | -42.3 |
| Add a bulk L2 hint | `cta` | +7.3 | +6.4 | +6.1 | +7.3 |
| Load weight fragments into registers | `cta` | -49.8 | -49.8 | -50.2 | -47.8 |
| Pass the first fold through another shared buffer | `cta-register` | +1.6 | -0.3 | +3.8 | +0.8 |
| Publish output tiles to a global consumer | `incumbent` | +40.4 | +40.8 | +39.7 | +41.5 |
| Retile history reads without overlap | `incumbent` | +5.3 | +4.4 | +6.9 | +5.9 |
| Move history loads ahead of the PDL wait | `history` | -19.5 | -19.6 | -20.5 | -18.9 |
| Also advance the three independent products | `history-load` | +2.6 | +1.3 | +2.1 | +0.4 |
| Unpack before waiting with eight warps | `incumbent` | -16.9 | -17.5 | -16.8 | -15.5 |
| Also read residuals early | `unpack` | -40.9 | -43.4 | -41.0 | -44.2 |
| Also read coefficients early | `unpack` | -28.6 | -29.9 | -29.3 | -30.8 |
| Also read both operand sets early | `unpack` | -42.1 | -44.9 | -43.2 | -44.2 |
| Use a separate activation launch | `incumbent` | +16.6 | +13.6 | +18.1 | +15.6 |
| Publish from the writing warp instead of the CTA | `block-publish` | +4.5 | +9.2 | +5.1 | +3.9 |
| Reuse the same warps | `warp-publish` | -1.5 | -5.4 | -1.4 | -2.4 |
| Assign one extra warp | `warp-publish` | -30.5 | -35.2 | -32.3 | -31.6 |
| Assign two extra warps | `warp-publish` | -39.2 | -44.0 | -44.2 | -40.8 |
| Assign four extra warps | `warp-publish` | +144.9 | +139.3 | +141.8 | +144.3 |
| One queue on the full grid | `tile` | +97.1 | +100.5 | +98.5 | +98.7 |
| Eight queues on the full grid | `tile` | +90.3 | +91.3 | +91.1 | +89.5 |
| Eight queues on 264 workers | `tile` | +319.4 | +322.1 | +324.1 | +322.5 |
| One cooperative grid with 132 workers | `tile` | +630.5 | +639.3 | +639.5 | +639.1 |
| Replace the grid barrier with an atomic rendezvous | `phase` | +20.3 | +18.1 | +16.9 | +18.3 |
| Use one queue within that cooperative grid | `phase` | +37.1 | +34.3 | +34.8 | +35.2 |
| Use eight queues within that cooperative grid | `phase` | -2.4 | -3.9 | -3.6 | -4.1 |
| Use atomic polling for the ordered fold | `carry-named` | +9.5 | +71.6 | +67.3 | +69.9 |

* The `cta` control keeps the intermediate local without staging the next weights. Its 128 CTAs each own 16 output channels. The register load can hide latency before the incoming operand is ready, but a bulk hint still requires a demand load. The `unpack` control and the history controls isolate issue time from the change in CTA width.
* The `warp-publish` control assigns the independent BF16 branch to separate CTAs. Two dedicated warps help relative to that control. Four warps make the combined placement slower. The deployed reference already uses an interleaved grid with atomic tile completion. The two-warp variant recovers the extra cost of splitting publication from that layout.
* The `tile` reference uses 768 CTAs and nonblocking last arrivals. A dynamic ticket on the same launch grid still adds work, including one terminal ticket per worker. A 264-worker cap makes this worse. The `phase` control keeps 132 CTAs resident for a grid-wide handoff. Eight queues help slightly inside this plan, which remains far slower than tile release. The `carry-named` control uses a named barrier between the four warps of each ordered attention fold.

### Projection controls on the earlier emitter

The [paired experiment](../results/inst-qwen4-connections-h100.json.gz) uses one indexed parent with early input issue disabled in every arm. Each cell is the **median paired change in µs per decode token** over nine shuffled eight-step trials. Negative values are faster. All logits matched and the queue counters returned to zero after replay.

| Placement change | Control | 16 | 2,048 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| 264 static workers | Original grid | +172.4 | +171.1 | +173.9 | +173.4 |
| One queue, one job per ticket | 264 static workers | +8.8 | +10.2 | +5.1 | +6.3 |
| Eight queues, one job per ticket | 264 static workers | +58.4 | +56.6 | +56.6 | +55.5 |
| Eight queues after one offline wave | 264 static workers | +15.0 | +15.5 | +11.7 | +13.1 |
| Eight queues after four offline waves | 264 static workers | +5.8 | +2.0 | +2.9 | +1.9 |
| One queue, four jobs per ticket | 264 static workers | +104.6 | +104.2 | +100.8 | +104.2 |
| Named barrier handoff | Original fold | +2.8 | -97.0 | -101.0 | -96.4 |
| Block atomic handoff | Named barrier handoff | +6.3 | +50.2 | +49.7 | +50.7 |

The first six rows cover 30 projections with 12,352 rows. A worker runs eight warps. Most of the slowdown of the fully dynamic plan came from restricting the grid to 264 workers. With that restriction held fixed, the initial offline waves reduced the overhead of eight queues nearly to that of one. Tickets covering four jobs still cost substantially more on this regular grid. The final two rows use four warps, 64 terms per warp and conversion before the handoff for the ten ordered folds. Block-scoped atomic polling gives up roughly half the named-barrier improvement at indexed lengths.

### Remaining latency

In the final CUPTI traces at 16 and 1,048,511 tokens, median time outside every kernel was 10.7 and 11.3 µs. Removing gaps alone would recover little of the remaining time. Summing concurrent kernel durations double counts 2130 and 2106 µs, including waits inside kernels. This overlap cannot quantify useful parallel work by itself. Run `python -m qwen4.flow_report --queues --timeline` on the search files for all lengths.

The profiler counted 553 logical calls at 16 tokens and 583 at 1,048,511, with 461 PDL consumers in both schedules. A compound call can emit several CUDA launches. Launch gaps are much smaller than the remaining latency gap in both cases.

### Earlier searches


The [discovery run](../results/inst-qwen4-discovery-h100.json.gz) and [previous full sweep](../results/inst-qwen4-previous-h100.json.gz) both measured alternative connections. The table gives median changes in **µs per decode token** versus each screen's current parent. They include the accompanying changes in occupancy, job layout and overlap. A negative value means a faster schedule. The queue rows group candidates by the stripe counts present in the schedule. Mixed stripe counts are omitted here. Run `python -m qwen4.flow_report --queues` with one or more search files for all groups.

| Candidate family | Discovery screens | Median change | Best screen | Previous screens | Previous median change |
|---|---:|---:|---:|---:|---:|
| PDL edge changes | 21 | +1.7 | −16.3 | 17 | +5.7 |
| Per-tile last arrival | 23 | +35.9 | −24.5 | 20 | +33.0 |
| Shared staging | 22 | +24.6 | −4.3 | 20 | +29.6 |
| Register fusion | 12 | +252.8 | +242.4 | 7 | +263.2 |
| Cooperative grid barrier | 24 | +217.7 | −1.9 | 20 | +122.4 |
| Atomic rendezvous | 24 | +275.9 | −4.7 | 20 | +300.3 |
| One ticket queue | 15 | +327.5 | +45.1 | 12 | +294.5 |
| Eight striped ticket queues | 6 | +262.6 | +110.0 | 8 | +267.5 |
| One queue with tile arrivals | 10 | +122.6 | +38.1 | 11 | +148.4 |
| Eight queues with tile arrivals | 13 | +414.7 | +124.4 | 9 | +171.9 |
| Atomic rendezvous with four queues | 20 | +551.5 | +1.6 | 14 | +292.5 |

* For some consumers, running as soon as their last input tile arrived reduced latency. The best confirmed change saved 16.8 µs. Full-grid waiting and striped queues had no standalone promotions in discovery. Keep them available for irregular work with a measurable tail.
* The largest confirmed crossover in discovery saved 133.6 µs. It changed the live-key grid, selection and staging together. This number cannot be assigned to one primitive.
* The [transfer run](../results/inst-qwen4-transfer-h100.json.gz) found a placement with eight load warps disjoint from eight compute warps that saved 28.3 µs. Moving a weight hint from the later projection to an earlier launch and using SM IDs for prefetch saved 8.4 µs in a short-context region. The [first full sweep](../results/inst-qwen4-staged-h100.json.gz) also retained disjoint staging at long context. That previous full sweep found a small short-context win from reusing the same four warps for loading and computing. Allowing programmatic dependent launch (PDL) from residual combination to normalization saved 14.0 µs in the 65,536–262,144 group and 19.7 µs in the 524,288–1,048,511 group.

## Cross-position composition

The [layout search](../results/inst-qwen4-layout-h100.json.gz) measured 379 candidates over 18 rounds. It skipped 12 infeasible placements. It varies how many positions share an immutable packet, how warps map to projection rows and which position supplies each slot of the convolution history. True recurrent dependencies stay ordered.

Sharing a vocabulary packet across four positions increased register use to 111 per thread at verification width eight. The inherited 21-warp CTA had zero residency. The compiler therefore selected a 16-warp CTA before timing the control. The layout search then retiled this projection along with other changes. The improvement below measures the full combination.

Times are **ms for the entire verification graph** before drafting and committing tokens. The control and selected layouts were compiled in isolation and ran on the same causal state. The first three warp counts are per CTA. Split sharing is the number of positions using one output weight packet.

| Positions | Output warps | Mix warps | Vocabulary warps | Split sharing | 16 tokens | 131,072 tokens | 1,048,511 tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 16 | 20 | 1 | 4.183 → 4.027 | 4.633 → 4.479 | 5.058 → 4.910 |
| 3 | 4 | 16 | 4 | 1 | 4.937 → 4.583 | 5.427 → 5.071 | 6.006 → 5.654 |
| 4 | 4 | 16 | 4 | 2 | 5.822 → 5.238 | 6.363 → 5.771 | 7.117 → 6.529 |
| 6 | 4 | 16 | 4 | 3 | 7.619 → 6.626 | 8.265 → 7.277 | 9.350 → 8.371 |
| 8 | 4 | 16 | 4 | 2 | 9.342 → 8.034 | 10.285 → 8.976 | 11.858 → 10.540 |

See the [reproduction commands](README.md#full-window-scheduling) and the [matched engine benchmark](README.md#matched-full-window-and-ordinary-text-runs).
