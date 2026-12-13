# Qwen4-35B-A3B-FP8 decode on one H100

**The matched runs missed the 40% latency reduction target.** Ordinary WarpFactory (WF) had 22.2% lower geometric mean latency than ordinary vLLM across 14 prompt lengths. With up to seven n-gram drafts on both engines, WF latency was 6.0% higher. At 16 prompt tokens, reaching 40% requires 2.278 ms and leaves a gap of 0.413 ms. At 1,048,511 prompt tokens, reaching 40% requires 2.387 ms and leaves a gap of 0.915 ms.

## How to read the measurements

Each time is **milliseconds per emitted decode token** at batch one. The token interval excludes prefill and the first generated ID. Each trial emits 65 IDs and times the last 64. Each row gives the median of three trials after warmup. The longest request reaches the checkpoint limit of 1,048,576 positions. Both engines used the same H100 80 GB HBM3 UUID, FP8 checkpoint index, tokenized prompts, BF16 KV and greedy decoding. No prefix cache was enabled. The vLLM samples are from the earlier benchmark on this same GPU. The vLLM build was `0.35.0rc1.dev887+g5d8fb5b03` with the learned n-gram table on device.

WF uses synchronized wall time through output transfer. The verified mode includes drafting, fallback and state commit. vLLM reports first-to-last token timestamps inside the engine. Reductions use `1 − WF / vLLM` at each length and a geometric mean of ratios. Negative reductions mean WF was slower. The last column changes both the engine and the decoding method. It measures the benefit over a deployment with speculation turned off in vLLM.

### Repeated records

| Prompt tokens | Ordinary WF | Ordinary vLLM | Reduction | Verified WF | vLLM n-gram | Reduction | Verified WF vs ordinary vLLM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2.691 | 3.796 | 29.1% | 1.726 | 1.243 | -38.8% | 54.5% |
| 256 | 2.712 | 3.801 | 28.7% | 1.439 | 1.251 | -15.0% | 62.1% |
| 1,024 | 2.766 | 3.806 | 27.3% | 1.380 | 0.968 | -42.6% | 63.7% |
| 2,048 | 2.928 | 3.847 | 23.9% | 1.862 | 1.378 | -35.1% | 51.6% |
| 4,096 | 2.933 | 3.859 | 24.0% | 1.938 | 2.155 | 10.1% | 49.8% |
| 8,192 | 2.942 | 3.863 | 23.8% | 1.867 | 1.976 | 5.5% | 51.7% |
| 16,384 | 2.963 | 3.887 | 23.8% | 1.914 | 2.282 | 16.1% | 50.8% |
| 32,768 | 3.027 | 3.909 | 22.6% | 1.906 | 1.689 | -12.8% | 51.3% |
| 65,536 | 3.031 | 3.703 | 18.2% | 1.911 | 2.099 | 8.9% | 48.4% |
| 131,072 | 3.048 | 3.730 | 18.3% | 1.936 | 1.802 | -7.5% | 48.1% |
| 262,144 | 3.092 | 3.762 | 17.8% | 1.967 | 2.431 | 19.1% | 47.7% |
| 524,288 | 3.157 | 3.837 | 17.7% | 2.031 | 1.777 | -14.3% | 47.1% |
| 786,432 | 3.242 | 3.923 | 17.4% | 1.966 | 1.930 | -1.8% | 49.9% |
| 1,048,511 | 3.302 | 3.978 | 17.0% | 2.165 | 2.194 | 1.3% | 45.6% |
| **Geometric mean** | 2.983 | 3.835 | 22.2% | 1.845 | 1.741 | -6.0% | 51.9% |

Repeated records can make draft acceptance unusually high. Verified WF had 51.9% lower latency than ordinary vLLM on this sweep. This mixed comparison changes the decoding method and cannot establish the matched target. With vLLM's learned embedding on the CPU, ordinary WF had 23.9% lower latency. See the [samples, prompt hashes, commit traces and generated IDs](../results/inst-qwen4-full-window-h100.json.gz).

The [previous run](../results/inst-qwen4-exchange-full-window-h100.json.gz) measured 3.192 ms geometric mean for ordinary WF on the same prompts. The new schedule reduced that time by 6.5% and reproduced all 42 ordinary output sequences.

### Independent short prompts

| Prompt tokens | Ordinary WF | Ordinary vLLM | Reduction | Verified WF | vLLM n-gram | Reduction | Verified WF vs ordinary vLLM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 2.684 | 3.800 | 29.4% | 2.860 | 3.560 | 19.7% | 24.7% |
| 24 | 2.683 | 3.802 | 29.4% | 3.042 | 5.220 | 41.7% | 20.0% |
| 30 | 2.684 | 3.801 | 29.4% | 2.967 | 2.215 | -33.9% | 21.9% |
| 28 | 2.685 | 3.801 | 29.4% | 2.292 | 3.601 | 36.3% | 39.7% |
| 31 | 2.684 | 3.801 | 29.4% | 2.856 | 5.007 | 42.9% | 24.8% |
| **Geometric mean** | 2.684 | 3.801 | 29.4% | 2.790 | 3.751 | 25.6% | 26.6% |

The [five prompts](holdout.json) include prose, arithmetic, code and Chinese. Ordinary WF latency was 29.4% lower than ordinary vLLM. Verified WF latency was 25.6% lower than speculative vLLM. [Raw samples](../results/inst-qwen4-holdout-h100.json.gz) include the number of outputs accepted per WF call.

### Correctness and scope

* On the [qualification runs](../results/inst-qwen4-flow-h100.json.gz), every logit matched the earlier WarpFactory policy over 16 consecutive steps at each of the 14 lengths. In this separate CUDA-event comparison with the cache set to the model limit, the medians moved from 2.929 to 2.709 ms at 16 and from 3.538 to 3.323 ms at 1,048,511.
* Verified WF reproduced the complete ordinary WF output on every timed request. The rejection test forces early and late mismatches and checks every accepted logit, recovered continuation, recurrent state and appended cache row through the limit.
* The engines run independently. Their complete 65-ID outputs matched on 2 of 42 ordinary trials across lengths and 3 of 15 on short text. vLLM generated more than one sequence across repeats at 10 of 14 lengths. Different continuations can change expert routes and draft acceptance. These measurements do not establish quality equivalence.

## What changed the schedule

The [new two-pass search](../results/inst-qwen4-flow-h100.json.gz) measured **1,100 candidate schedules in 43 rounds**. It promoted 16 changes, including 6 after reopening the four regions. A schedule can recur under a different parent. Every region stopped after three rounds without a confirmed gain both times. This is a bounded search over implemented instruction variants.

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

In the final CUPTI traces at 16 and 1,048,511 tokens, median time outside every kernel was 16.8 and 18.7 µs. Removing gaps alone would recover little of the remaining time. Summing concurrent kernel durations double counts 2276 and 2310 µs, including waits inside kernels. This overlap cannot quantify useful parallel work by itself. Run `python -m qwen4.flow_report --queues --timeline` on the search files for all lengths.

The final 16-token trace still has 603 launches, 491 of them PDL consumers. The longest trace has 633 launches and 481 PDL consumers. At full context, each of the ten sparse index passes takes about 30 µs. Even removing that entire cost would leave a substantial gap to 40%. Future experiments need to reduce time inside the projections and routed work as well as index selection.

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

The [layout search](../results/inst-qwen4-layout-h100.json.gz) tried 140 candidate layouts over 15 rounds. In the measured winners every position reads each ring slot from the latest writer, removing serialization through the preceding position's history copy. All positions share the low-rank weight packet, while the split output projections load their own packets. State updates that depend on prior arithmetic remain ordered.

Times here are **ms for one graph evaluating the entire width**. Each cell compares original and selected layouts in recompiled isolation on the same causal state. These measurements exclude proposal and commit. They should only be used for comparing layouts.

| Positions | Output warps per CTA | Mix warps per CTA | 16 tokens | 131,072 tokens | 1,048,511 tokens |
|---:|---:|---:|---:|---:|---:|
| 2 | 8 | 8 | 4.223 → 4.058 | 4.657 → 4.488 | 5.144 → 4.983 |
| 3 | 8 | 16 | 4.965 → 4.500 | 5.439 → 4.975 | 6.121 → 5.656 |
| 4 | 4 | 16 | 5.787 → 5.234 | 6.255 → 5.713 | 7.153 → 6.608 |
| 6 | 4 | 16 | 7.527 → 6.575 | 8.217 → 7.284 | 9.485 → 8.542 |
| 8 | 4 | 8 | 9.094 → 8.056 | 10.002 → 8.967 | 11.775 → 10.739 |

See the [reproduction commands](README.md#full-window-scheduling) and the [matched engine benchmark](README.md#matched-full-window-and-ordinary-text-runs).
