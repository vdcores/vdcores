# Qwen4-35B-A3B-FP8 decode on one H100

**The matched runs missed the 40% latency reduction target.** Ordinary WarpFactory (WF) had 16.8% lower geometric mean latency than ordinary vLLM across 14 prompt lengths. With up to seven n-gram drafts on both engines, WF latency was 9.7% higher. At 16 tokens, the 40% threshold is 2.278 ms and the remaining gap is 0.619 ms. At 1,048,511 tokens, the 40% threshold is 2.387 ms and the remaining gap is 1.121 ms.

## How to read the measurements

Each time is **milliseconds per emitted decode token** at batch one. The token interval excludes prefill and the first generated ID. Each trial emits 65 IDs and times the last 64. Each row gives the median of three trials after warmup. The longest request reaches the checkpoint limit of 1,048,576 positions. Both engines used the same H100 80 GB HBM3 UUID, FP8 checkpoint index, tokenized prompts, BF16 KV and greedy decoding. No prefix cache was enabled. The vLLM samples are from the earlier benchmark on this same GPU. The vLLM build was `0.35.0rc1.dev887+g5d8fb5b03` with the learned n-gram table on device.

WF uses synchronized wall time through output transfer. The verified mode includes drafting, fallback and state commit. vLLM reports first-to-last token timestamps inside the engine. Reductions use `1 − WF / vLLM` at each length and a geometric mean of ratios. Negative reductions mean WF was slower. The last column changes both the engine and the decoding method. It measures the benefit over a deployment with speculation turned off in vLLM.

### Repeated records

| Prompt tokens | Ordinary WF | Ordinary vLLM | Reduction | Verified WF | vLLM n-gram | Reduction | Verified WF vs ordinary vLLM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2.897 | 3.796 | 23.7% | 1.804 | 1.243 | -45.1% | 52.5% |
| 256 | 2.920 | 3.801 | 23.2% | 1.462 | 1.251 | -16.9% | 61.5% |
| 1,024 | 2.975 | 3.806 | 21.8% | 1.400 | 0.968 | -44.7% | 63.2% |
| 2,048 | 3.140 | 3.847 | 18.4% | 1.937 | 1.378 | -40.5% | 49.7% |
| 4,096 | 3.142 | 3.859 | 18.6% | 2.020 | 2.155 | 6.3% | 47.7% |
| 8,192 | 3.153 | 3.863 | 18.4% | 1.944 | 1.976 | 1.6% | 49.7% |
| 16,384 | 3.179 | 3.887 | 18.2% | 1.998 | 2.282 | 12.5% | 48.6% |
| 32,768 | 3.239 | 3.909 | 17.1% | 1.984 | 1.689 | -17.5% | 49.2% |
| 65,536 | 3.234 | 3.703 | 12.7% | 1.986 | 2.099 | 5.4% | 46.4% |
| 131,072 | 3.259 | 3.730 | 12.6% | 1.980 | 1.802 | -9.9% | 46.9% |
| 262,144 | 3.296 | 3.762 | 12.4% | 2.043 | 2.431 | 16.0% | 45.7% |
| 524,288 | 3.363 | 3.837 | 12.3% | 2.110 | 1.777 | -18.8% | 45.0% |
| 786,432 | 3.447 | 3.923 | 12.2% | 2.031 | 1.930 | -5.2% | 48.2% |
| 1,048,511 | 3.508 | 3.978 | 11.8% | 2.242 | 2.194 | -2.2% | 43.6% |
| **Geometric mean** | 3.192 | 3.835 | 16.8% | 1.910 | 1.741 | -9.7% | 50.2% |

The continuation can repeat parts of earlier records. This makes speculative results prompt dependent. Comparing verified WF to ordinary vLLM gives 50.2% lower latency on this sweep, with reductions ranging from 43.6% to 63.2%. This mixed comparison changes the decoding method and cannot establish the matched target. Against vLLM with the learned embedding on the CPU, ordinary WF had 18.6% lower latency. [Prompt hashes, acceptance traces, samples and IDs](../results/inst-qwen4-full-window-h100.json.gz) are available for inspection.

The [previous matched run](../results/inst-qwen4-previous-window-h100.json.gz) measured 3.428 ms geometric mean for ordinary WF and a 10.6% reduction against the same vLLM samples. This version took 6.9% less time than that WarpFactory run. Its ordinary output IDs matched across all 42 trials.

### Independent short prompts

| Prompt tokens | Ordinary WF | Ordinary vLLM | Reduction | Verified WF | vLLM n-gram | Reduction | Verified WF vs ordinary vLLM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 2.887 | 3.800 | 24.0% | 3.035 | 3.560 | 14.8% | 20.1% |
| 24 | 2.890 | 3.802 | 24.0% | 3.196 | 5.220 | 38.8% | 15.9% |
| 30 | 2.891 | 3.801 | 23.9% | 3.072 | 2.215 | -38.7% | 19.2% |
| 28 | 2.891 | 3.801 | 23.9% | 2.405 | 3.601 | 33.2% | 36.7% |
| 31 | 2.891 | 3.801 | 24.0% | 3.054 | 5.007 | 39.0% | 19.6% |
| **Geometric mean** | 2.890 | 3.801 | 24.0% | 2.938 | 3.751 | 21.7% | 22.7% |

The [five prompts](holdout.json) include prose, arithmetic, code and Chinese. Ordinary WF latency was 24.0% lower against ordinary vLLM. Verified WF latency was 21.7% lower against speculative vLLM and 22.7% lower against ordinary vLLM. This small set illustrates the cost of poor draft acceptance. [Raw samples and generated IDs](../results/inst-qwen4-holdout-h100.json.gz) include the width and number of accepted outputs for each WF call.

### Correctness and scope

* On the [qualification runs](../results/inst-qwen4-flow-h100.json.gz), every logit matched the earlier WarpFactory policy over 16 consecutive steps at each of the 14 lengths. In this separate CUDA-event comparison with the cache set to the model limit, the medians moved from 3.078 to 2.923 ms at 16 and from 3.791 to 3.533 ms at 1,048,511.
* Verified WF reproduced the complete ordinary WF output on every timed request. The rejection test forces early and late mismatches and checks every accepted logit, recovered continuation, recurrent state and appended cache row through the limit.
* The engines run independently. Their complete 65-ID outputs matched on 2 of 42 ordinary trials across lengths and 3 of 15 on short text. vLLM generated more than one sequence across repeats at 10 of 14 lengths. Different continuations can change expert routes and speculative acceptance. This experiment establishes timing and same-engine preservation. Cross-engine quality parity remains unverified.

## What changed the schedule

The [packet and handoff search](../results/inst-qwen4-lift-h100.json.gz) and [exchange search](../results/inst-qwen4-flow-h100.json.gz) measured **1,306 candidates over 63 rounds and made 20 promotions**. Including earlier passes, the totals are 2,585 candidates, 137 rounds and 39 promotions. Configurations can recur in different rounds. Both searches reached three consecutive rounds without a confirmed gain in all four regions. The exchange search reopened each region once to isolate global options. This is a plateau within a bounded search. CUDA adapters limit the instructions the compiler can emit and CUDA assigns physical SMs.

* **Weight traffic.** For the 30 projections with 12,352 rows, 1,236 of 61,410 sampled eight-value records would need a repair at base exponent 108. At 110 the count was 141. For ten 9,216-row projections the count fell from 391 to 58 out of 20,470. Repair records preserve the full BF16 values. The compiler can schedule the unpack before or after PDL acquire. The large vocabulary projection retained 108.
* **Ordered reductions.** Independent warps fetch contiguous terms and can convert operands ahead of their turn. A 32-float shared buffer passes just the running accumulator. The controlled timings below show why this is worth trying on longer reductions. Eager conversion, broadcast, term count and the size of the warp group are separate decisions.
* **Changing partitions.** The exchange search finds common cuts by following instruction ownership across two plans. It can transplant one repeated group, a combination, or an entire plan. It also repartitions the available warp ranges on read and write hazards with separate widths for each ready set. A combined short-context change saved 106–111 µs per token in confirmation. Reusing the 65,536–262,144 plan at the three longest lengths saved 44–46 µs. These are whole-plan effects.
* **Changing connections.** With the warp placement fixed, programmatic dependent launch (PDL) from gated normalization to the output projection saved 46–50 µs across 65,536–262,144 in the first search and 32–34 µs across 2,048–32,768 in the exchange search. PDL lets independent weight loads start early. The consumer still waits for its activation.

The exchange pass screened 56 single-group transfers, 54 multi-group transfers, 54 fresh partitions built from ready sets and 12 whole-region transfers. The fresh partitions cost a median 121.5 µs more than their own parents. None won alone. A promising transfer can still contribute to a combination. Of the five confirmed changes in this pass, one was a whole-region transfer and four combined changes.

## Controlled costs of composition and connection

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

In the final CUPTI traces at 16 and 1,048,511 tokens, median time outside every kernel was 20.9 and 23.0 µs, respectively. That leaves little opportunity from eliminating launch gaps alone. Kernel intervals overlap. Summing all their durations double counts 2063 and 1880 µs, respectively. This overlap includes waits inside kernels. It does not directly measure useful parallel work. Run `python -m qwen4.flow_report --queues --timeline` on the search files for all lengths.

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
| 2 | 8 | 8 | 4.217 → 4.049 | 4.648 → 4.481 | 5.151 → 4.989 |
| 3 | 8 | 16 | 4.982 → 4.514 | 5.434 → 4.970 | 6.113 → 5.651 |
| 4 | 4 | 16 | 5.765 → 5.238 | 6.274 → 5.729 | 7.166 → 6.618 |
| 6 | 8 | 8 | 7.519 → 6.557 | 8.260 → 7.302 | 9.465 → 8.520 |
| 8 | 4 | 8 | 9.118 → 8.076 | 10.005 → 8.976 | 11.791 → 10.757 |

See the [reproduction commands](README.md#full-window-scheduling) and the [matched engine benchmark](README.md#matched-full-window-and-ordinary-text-runs).
