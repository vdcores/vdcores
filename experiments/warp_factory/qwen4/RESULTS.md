# Qwen4-35B-A3B-FP8 decode on one H100

**The matched runs missed the 40% latency reduction target.** Ordinary WarpFactory (WF) had 23.7% lower geometric mean latency than ordinary vLLM across 14 prompt lengths. With up to seven n-gram drafts on both engines, WF latency was 3.8% higher. At 16 prompt tokens, reaching 40% requires 2.278 ms and leaves a gap of 0.397 ms. At 1,048,511 prompt tokens, reaching 40% requires 2.387 ms and leaves a gap of 0.837 ms.

## How to read the measurements

Each time is **milliseconds per emitted decode token** at batch one. The token interval excludes prefill and the first generated ID. Each trial emits 65 IDs and times the last 64. Each row gives the median of three trials after warmup. The longest request reaches the checkpoint limit of 1,048,576 positions. Both engines used the same H100 80 GB HBM3 UUID, FP8 checkpoint index, tokenized prompts, BF16 KV and greedy decoding. No prefix cache was enabled. The vLLM samples are from the earlier benchmark on this same GPU. The vLLM build was `0.35.0rc1.dev887+g5d8fb5b03` with the learned n-gram table on device.

WF uses synchronized wall time through output transfer. The verified mode includes drafting, fallback and state commit. vLLM reports first-to-last token timestamps inside the engine. Reductions use `1 − WF / vLLM` at each length and a geometric mean of ratios. Negative reductions mean WF was slower. The last column changes both the engine and the decoding method. It measures the benefit over a deployment with speculation turned off in vLLM.

### Repeated records

| Prompt tokens | Ordinary WF | Ordinary vLLM | Reduction | Verified WF | vLLM n-gram | Reduction | Verified WF vs ordinary vLLM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2.675 | 3.796 | 29.5% | 1.707 | 1.243 | -37.3% | 55.0% |
| 256 | 2.682 | 3.801 | 29.4% | 1.415 | 1.251 | -13.1% | 62.8% |
| 1,024 | 2.722 | 3.806 | 28.5% | 1.356 | 0.968 | -40.1% | 64.4% |
| 2,048 | 2.849 | 3.847 | 25.9% | 1.825 | 1.378 | -32.5% | 52.6% |
| 4,096 | 2.854 | 3.859 | 26.0% | 1.894 | 2.155 | 12.1% | 50.9% |
| 8,192 | 2.863 | 3.863 | 25.9% | 1.828 | 1.976 | 7.5% | 52.7% |
| 16,384 | 2.885 | 3.887 | 25.8% | 1.866 | 2.282 | 18.2% | 52.0% |
| 32,768 | 2.969 | 3.909 | 24.1% | 1.868 | 1.689 | -10.6% | 52.2% |
| 65,536 | 2.978 | 3.703 | 19.6% | 1.881 | 2.099 | 10.4% | 49.2% |
| 131,072 | 3.004 | 3.730 | 19.5% | 1.869 | 1.802 | -3.7% | 49.9% |
| 262,144 | 3.035 | 3.762 | 19.3% | 1.929 | 2.431 | 20.7% | 48.7% |
| 524,288 | 3.098 | 3.837 | 19.3% | 1.988 | 1.777 | -11.9% | 48.2% |
| 786,432 | 3.165 | 3.923 | 19.3% | 1.919 | 1.930 | 0.6% | 51.1% |
| 1,048,511 | 3.224 | 3.978 | 19.0% | 2.115 | 2.194 | 3.6% | 46.8% |
| **Geometric mean** | 2.924 | 3.835 | 23.7% | 1.807 | 1.741 | -3.8% | 52.9% |

Repeated records can make draft acceptance unusually high. Verified WF had 52.9% lower latency than ordinary vLLM on this sweep. This mixed comparison changes the decoding method and cannot establish the matched target. With vLLM's learned embedding on the CPU, ordinary WF had 25.4% lower latency. See the [samples, prompt hashes, commit traces and generated IDs](../results/inst-qwen4-full-window-h100.json.gz).

The [previous run](../results/inst-qwen4-ownership-full-window-h100.json.gz) measured 2.983 ms geometric mean for ordinary WF on the same prompts. The new schedule reduced that time by 2.0% and reproduced all 42 ordinary output sequences. Its median was lower at all 14 measured lengths.

### Independent short prompts

| Prompt tokens | Ordinary WF | Ordinary vLLM | Reduction | Verified WF | vLLM n-gram | Reduction | Verified WF vs ordinary vLLM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 2.674 | 3.800 | 29.6% | 2.841 | 3.560 | 20.2% | 25.3% |
| 24 | 2.668 | 3.802 | 29.8% | 3.019 | 5.220 | 42.2% | 20.6% |
| 30 | 2.670 | 3.801 | 29.8% | 2.937 | 2.215 | -32.6% | 22.7% |
| 28 | 2.672 | 3.801 | 29.7% | 2.276 | 3.601 | 36.8% | 40.1% |
| 31 | 2.675 | 3.801 | 29.6% | 2.845 | 5.007 | 43.2% | 25.2% |
| **Geometric mean** | 2.672 | 3.801 | 29.7% | 2.770 | 3.751 | 26.2% | 27.1% |

The [five prompts](holdout.json) include prose, arithmetic, code and Chinese. Ordinary WF latency was 29.7% lower than ordinary vLLM. Verified WF latency was 26.2% lower than speculative vLLM. [Raw samples](../results/inst-qwen4-holdout-h100.json.gz) include the number of outputs accepted per WF call.

### Correctness and scope

* On the [qualification runs](../results/inst-qwen4-flow-h100.json.gz), every logit matched the earlier WarpFactory policy over 16 consecutive steps at each of the 14 lengths. The last two scalar passes retained identical schedules after the verifier’s resource check changed the compiler fingerprint. Their differences in qualification time reflect timing variation. The earlier [cross-cut](../results/inst-qwen4-stripes-h100.json.gz) and [mask](../results/inst-qwen4-mask-search-h100.json.gz) runs checked the same full logit vectors against their own parents. At 1,048,511 tokens, paired CUDA events moved from 3.328 to 3.275 ms and from 3.254 to 3.223 ms respectively. Each pair was measured in a separate run.
* Verified WF reproduced the complete ordinary WF output on every timed request. The rejection test forces early and late mismatches and checks every accepted logit, recovered continuation, recurrent state and appended cache row through the limit.
* The engines run independently. Their complete 65-ID outputs matched on 2 of 42 ordinary trials across lengths and 3 of 15 on short text. vLLM generated more than one sequence across repeats at 10 of 14 lengths. Different continuations can change expert routes and draft acceptance. These measurements do not establish quality equivalence.

## What changed the schedule

Across the [cross-cut search](../results/inst-qwen4-stripes-h100.json.gz), the [mask search](../results/inst-qwen4-mask-search-h100.json.gz) and the [final search](../results/inst-qwen4-flow-h100.json.gz), the optimizer measured **1,530 candidates in 88 rounds** and promoted 13 changes. Of these, 3 came after restarting from a plateau. Every length group reached three consecutive rounds without confirmation in each pass. A candidate can recur under a different parent. The stopping condition applies to this search budget and the available instruction variants.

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

### Cross-cut placement and runtime queues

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

In the final CUPTI traces at 16 and 1,048,511 tokens, median time outside every kernel was 17.9 and 18.3 µs. Removing gaps alone would recover little of the remaining time. Summing concurrent kernel durations double counts 2376 and 2363 µs, including waits inside kernels. This overlap cannot quantify useful parallel work by itself. Run `python -m qwen4.flow_report --queues --timeline` on the search files for all lengths.

At the endpoints the profiler counted 603 and 633 logical calls with 491 and 491 PDL consumers. A compound call can emit several CUDA launches. Launch gaps are much smaller than the remaining latency gap in both cases.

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

The [layout search](../results/inst-qwen4-layout-h100.json.gz) measured 401 candidates over 19 rounds. It skipped 13 infeasible placements. It varies how many positions share an immutable packet, how warps map to projection rows and which position supplies each slot of the convolution history. True recurrent dependencies stay ordered.

Sharing a vocabulary packet across four positions increased register use to 111 per thread at verification width eight. The inherited 21-warp CTA had zero residency. The compiler therefore selected a 16-warp CTA before timing the control. The layout search then retiled this projection along with other changes. The improvement below measures the full combination.

Times are **ms for the entire verification graph** before drafting and committing tokens. The control and selected layouts were compiled in isolation and ran on the same causal state. The first three warp counts are per CTA. Split sharing is the number of positions using one output weight packet.

| Positions | Output warps | Mix warps | Vocabulary warps | Split sharing | 16 tokens | 131,072 tokens | 1,048,511 tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 16 | 20 | 1 | 4.197 → 4.032 | 4.629 → 4.469 | 5.087 → 4.932 |
| 3 | 4 | 16 | 4 | 1 | 4.955 → 4.604 | 5.424 → 5.079 | 6.069 → 5.716 |
| 4 | 4 | 16 | 4 | 2 | 5.839 → 5.258 | 6.351 → 5.770 | 7.150 → 6.567 |
| 6 | 4 | 16 | 4 | 3 | 7.570 → 6.591 | 8.208 → 7.240 | 9.503 → 8.479 |
| 8 | 4 | 16 | 2 | 2 | 9.282 → 8.001 | 10.234 → 8.943 | 11.867 → 10.538 |

See the [reproduction commands](README.md#full-window-scheduling) and the [matched engine benchmark](README.md#matched-full-window-and-ordinary-text-runs).
