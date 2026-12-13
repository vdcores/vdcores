# Qwen4-35B-A3B-FP8 decode on one H100

**The matched runs missed the 40% latency reduction target.** Ordinary WarpFactory (WF) had 10.6% lower geometric mean latency than ordinary vLLM across 14 prompt lengths. With up to seven n-gram drafts on both engines, WF latency was 12.5% higher. At 16 tokens, the 40% threshold is 2.278 ms and the remaining gap is 0.776 ms. At 1,048,511 tokens, the 40% threshold is 2.387 ms and the remaining gap is 1.377 ms.

## How to read the measurements

Each time is **milliseconds per emitted decode token** at batch one. The token interval excludes prefill and the first generated ID. Each trial emits 65 IDs and times the last 64. Each row gives the median of three trials after warmup. The longest request reaches the checkpoint limit of 1,048,576 positions. Both engines used the same H100 80 GB HBM3 UUID, FP8 checkpoint index, tokenized prompts, BF16 KV and greedy decoding. No prefix cache was enabled. The vLLM build was `0.35.0rc1.dev887+g5d8fb5b03` with the learned n-gram table on device.

WF uses synchronized wall time through output transfer. The verified mode includes drafting, fallback and state commit. vLLM reports first-to-last token timestamps inside the engine. Reductions use `1 − WF / vLLM` at each length and a geometric mean of ratios. Negative reductions mean WF was slower. The last column changes both the engine and the decoding method. It measures the benefit over a deployment with speculation turned off in vLLM.

### Repeated records

| Prompt tokens | Ordinary WF | Ordinary vLLM | Reduction | Verified WF | vLLM n-gram | Reduction | Verified WF vs ordinary vLLM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 3.054 | 3.796 | 19.6% | 1.825 | 1.243 | -46.8% | 51.9% |
| 256 | 3.095 | 3.801 | 18.6% | 1.450 | 1.251 | -15.9% | 61.8% |
| 1,024 | 3.184 | 3.806 | 16.4% | 1.402 | 0.968 | -44.8% | 63.2% |
| 2,048 | 3.383 | 3.847 | 12.1% | 2.008 | 1.378 | -45.8% | 47.8% |
| 4,096 | 3.390 | 3.859 | 12.2% | 2.094 | 2.155 | 2.8% | 45.7% |
| 8,192 | 3.400 | 3.863 | 12.0% | 2.009 | 1.976 | -1.7% | 48.0% |
| 16,384 | 3.425 | 3.887 | 11.9% | 2.062 | 2.282 | 9.7% | 46.9% |
| 32,768 | 3.485 | 3.909 | 10.9% | 2.047 | 1.689 | -21.2% | 47.6% |
| 65,536 | 3.501 | 3.703 | 5.5% | 2.059 | 2.099 | 1.9% | 44.4% |
| 131,072 | 3.520 | 3.730 | 5.6% | 2.036 | 1.802 | -13.0% | 45.4% |
| 262,144 | 3.554 | 3.762 | 5.5% | 2.108 | 2.431 | 13.3% | 44.0% |
| 524,288 | 3.618 | 3.837 | 5.7% | 2.175 | 1.777 | -22.4% | 43.3% |
| 786,432 | 3.699 | 3.923 | 5.7% | 2.074 | 1.930 | -7.4% | 47.1% |
| 1,048,511 | 3.764 | 3.978 | 5.4% | 2.311 | 2.194 | -5.3% | 41.9% |
| **Geometric mean** | 3.428 | 3.835 | 10.6% | 1.958 | 1.741 | -12.5% | 48.9% |

The continuation can repeat parts of earlier records. This makes speculative results prompt dependent. Verified WF reduced latency relative to ordinary vLLM by 41.9% to 63.2% across the 14 tested lengths, with a geometric mean reduction of 48.9%. This mixed comparison is the only one that cleared 40% at every measured length. Against vLLM with the learned embedding on the CPU, ordinary WF had 12.6% lower latency. [Prompt hashes, acceptance traces, samples and IDs](../results/inst-qwen4-full-window-h100.json.gz) are available for inspection.

### Independent short prompts

| Prompt tokens | Ordinary WF | Ordinary vLLM | Reduction | Verified WF | vLLM n-gram | Reduction | Verified WF vs ordinary vLLM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 3.061 | 3.800 | 19.4% | 3.177 | 3.560 | 10.8% | 16.4% |
| 24 | 3.061 | 3.802 | 19.5% | 3.300 | 5.220 | 36.8% | 13.2% |
| 30 | 3.062 | 3.801 | 19.4% | 3.123 | 2.215 | -41.0% | 17.8% |
| 28 | 3.064 | 3.801 | 19.4% | 2.491 | 3.601 | 30.8% | 34.5% |
| 31 | 3.063 | 3.801 | 19.4% | 3.219 | 5.007 | 35.7% | 15.3% |
| **Geometric mean** | 3.062 | 3.801 | 19.4% | 3.047 | 3.751 | 18.8% | 19.8% |

The [five prompts](holdout.json) include prose, arithmetic, code and Chinese. Ordinary WF latency was 19.4% lower against ordinary vLLM. Verified WF latency was 18.8% lower against speculative vLLM and 19.8% lower against ordinary vLLM. This small set illustrates the cost of poor draft acceptance. [Raw samples and generated IDs](../results/inst-qwen4-holdout-h100.json.gz) include the width and number of accepted outputs for each WF call.

### Correctness and scope

* On the [qualification runs](../results/inst-qwen4-flow-h100.json.gz), every logit matched the earlier WarpFactory policy over 16 consecutive steps at each of the 14 lengths. In this separate CUDA-event comparison with the cache set to the model limit, the medians moved from 4.254 to 3.083 ms at 16 and from 4.695 to 3.788 ms at 1,048,511.
* Verified WF reproduced the complete ordinary WF output on every timed request. The rejection test forces early and late mismatches and checks every accepted logit, recovered continuation, recurrent state and appended cache row through the limit.
* The engines run independently. Their complete 65-ID outputs matched on 2 of 42 ordinary trials across lengths and 3 of 15 on short text. vLLM generated more than one sequence across repeats at 10 of 14 lengths. Different continuations can change expert routes and speculative acceptance. This experiment establishes timing and same-engine preservation. Cross-engine quality parity remains unverified.

## What changed the schedule

There were 74 rounds, 1,279 measured whole-graph candidates and 19 promotions across discovery, transfer, and two full sweeps. Repeated configurations can count in different rounds. The final run stopped after three rounds without a promotion in each of four regions starting at 0, 2,048, 65,536 and 524,288. Timings measure a bounded search. The CUDA adapters limit the available instructions and CUDA assigns the physical SMs.

The [discovery run](../results/inst-qwen4-discovery-h100.json.gz) and [final sweep](../results/inst-qwen4-flow-h100.json.gz) both measured alternative connections. The table gives median changes in **µs per decode token** versus each screen's current parent. They include the accompanying changes in occupancy, job layout and overlap. A negative value means a faster schedule. The queue rows group candidates by the stripe counts present in the schedule. Mixed stripe counts are omitted here. Run `python -m qwen4.flow_report --queues` with one or more search files for all groups.

| Candidate family | Discovery screens | Median change | Best screen | Final screens | Final median change |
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
* The [transfer run](../results/inst-qwen4-transfer-h100.json.gz) found a placement with eight load warps disjoint from eight compute warps that saved 28.3 µs. Moving a weight hint from the later projection to an earlier launch and using SM IDs for prefetch saved 8.4 µs in a short-context region. The [first full sweep](../results/inst-qwen4-staged-h100.json.gz) also retained disjoint staging at long context. The last sweep found a small short-context win from reusing the same four warps for loading and computing. Allowing programmatic dependent launch (PDL) from residual combination to normalization saved 14.0 µs in the 65,536–262,144 group and 19.7 µs in the 524,288–1,048,511 group.

## Cross-position composition

The [layout search](../results/inst-qwen4-layout-h100.json.gz) tried 131 candidate layouts over 14 rounds. In the measured winners every position reads each ring slot from the latest writer, removing serialization through the preceding position's history copy. All positions share the low-rank weight packet, while the split output projections load their own packets. State updates that depend on prior arithmetic remain ordered.

Times here are **ms for one graph evaluating the entire width**. Each cell compares original and selected layouts in recompiled isolation on the same causal state. These measurements exclude proposal and commit. They should only be used for comparing layouts.

| Positions | Output warps per CTA | Mix warps per CTA | 16 tokens | 131,072 tokens | 1,048,511 tokens |
|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 8 | 4.240 → 4.093 | 4.672 → 4.531 | 5.152 → 5.016 |
| 3 | 8 | 16 | 4.977 → 4.513 | 5.451 → 4.990 | 6.120 → 5.660 |
| 4 | 4 | 16 | 5.782 → 5.234 | 6.285 → 5.746 | 7.179 → 6.644 |
| 6 | 8 | 8 | 7.562 → 6.600 | 8.180 → 7.241 | 9.476 → 8.538 |
| 8 | 4 | 8 | 9.066 → 8.036 | 10.014 → 8.985 | 11.659 → 10.655 |

See the [reproduction commands](README.md#full-window-scheduling) and the [matched engine benchmark](README.md#matched-full-window-and-ordinary-text-runs).
