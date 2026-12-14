# Qwen4-35B-A3B-FP8 decode on one H100

The [latest policy](../results/inst-qwen4-network-h100.json.gz) took **2.16743 ms per decode token** across 14 lengths, compared with **2.16835 ms** for its parent and **3.87159 ms** for vLLM on the same H100. That is 44.02% lower latency than vLLM. The WarpFactory policies were effectively tied and the joint policy remains the default. See the [correctness review](#correctness-review) for the fixes and the [wall measurements](#independent-wall-measurements) for differences in generated sequences.

## How to read the measurements

Each time is **milliseconds per emitted decode token** at batch one. The token interval excludes prefill and the first generated ID. Each trial emits 65 IDs and times the last 64. Each row gives the median of three trials after warmup. The longest request reaches the checkpoint limit of 1,048,576 positions. Both engines used the same H100 80 GB HBM3 UUID, FP8 checkpoint index, tokenized prompts, BF16 KV and greedy decoding. No prefix cache was enabled. The joint comparison reran all three policies on the same GPU. Earlier tables reused vLLM samples from their respective benchmark GPU. The vLLM build was `0.35.0rc1.dev887+g5d8fb5b03` with the learned n-gram table on device.

WF uses synchronized wall time through output transfer. The verified mode includes drafting, fallback and state commit. vLLM reports first-to-last token timestamps inside the engine. Reductions use `1 − WF / vLLM` at each length and a geometric mean of ratios. Negative reductions mean WF was slower. In the earlier speculative comparison, the last column compares verified WF with ordinary vLLM and changes both the engine and the decoding method.

### Search from the full lane graph

The [search archive](../results/inst-qwen4-network-h100.json.gz) starts from the instruction schedule below. The [replay procedure](README.md#replay-the-full-graph-search) covers compiler versions, the prefix bank, search, checks and deployment. The full-logit control imports all 3,504 indexed actions into 42,821 lane expressions per step. It runs with its own cuts. The timed greedy decoder uses that graph to replace spans in the incumbent. It retains specialized implementations, including the greedy projection and commit. External interfaces must preserve private operands. Within a span the scheduler can change the warp layout and add launch cuts.

The campaign made 496 proposals in 20 rounds. It rejected 41 infeasible plans and eight duplicates, leaving 447 measured alternatives including 63 controls. Each round profiled the incumbent, then considered resource demand, overlap, launch gaps and exposure alongside timing. The resource bounds estimate contention from calibrated rates and compiled usage. They are not per-instruction counter measurements. After three rounds without a promotion the optimizer rechecked controls in each region. None of the final controls qualified. This is a stopping condition for a bounded search.

| Cached positions | Rounds | Measured | Decision | Wall change vs parent |
|---|---:|---:|---|---:|
| 16 to 1,024 | 4 | 83 | Keep the parent | −0.022% |
| 2,048 to 32,768 | 5 | 117 | Run the 42 expressions at PCs 98–100 in one warp per row, three copies per CTA, two workers | −0.036% |
| 65,536 to 262,144 | 6 | 136 | Move the local prefetch to warps 14 and 15 on odd SM IDs, read 1 MiB in 16 KiB requests and announce the PDL successor earlier | +0.075% |
| 524,288 to 1,048,511 | 5 | 111 | Advance the expert reduction's PDL announcement from slot 3 to slot 1 | −0.188% |

The hybrid queue at PCs 98–100 has enough workers for all first-pass jobs. Its win gives no evidence that work stealing helped. SM IDs gate the prefetch after CUDA assigns a CTA. The placement does not pin blocks to SMs. The earlier PDL announcement precedes the independent operand loads and the producer's wait. The consumption point still waits for its inputs. The largest region improved at all three lengths. The prefetch and PDL combination in the preceding region lost time on two of three lengths in the independent sweep.

#### Correctness review

* Two different row guards on one warp could reuse a live asynchronous copy slot. An H100 regression reproduced 4,096 corrupted values. Allocation now follows the issuing CTA rank and warp. The overlapping 32-row and 64-row test passed with one, two and eight stages.
* A pilot schedule replaced selection while retaining a native producer that accumulates private histogram counts. The replacement picked the same IDs but left 1,024 counts for the next layer. The compiler now closes cuts over private storage lifetimes. All four regions were searched again after the fix. The archive excludes the pilot runs.
* Intermediate comparisons exposed a wrong value-plane offset in the new PLE lowering even while the first three greedy IDs matched. After correction, both warp layouts matched all 1,288 sampled intermediates. The [full-logit replay](../results/inst-qwen4-network-check-h100.json) matched 13,905,920 single-step and 6,952,960 pair-end logits plus the updated state at all 14 causal prefixes.
* Across 111 finalists and the extra prompt checks there were zero activation mismatches in 25,408 checks and zero violations in 6,309,314,560 score bounds. Each round also compared 95 output and state tensors after a 64-step replay from one rotating prefix.
* [Replay](../../../tests/script/warp_qwen4_joint_replay.py) started six positions before each region boundary and at 1,048,505. The deployed policy and a stress run using linked groups of 3, 4, 2 and 3 steps each matched all 280 full-projection IDs, all 69,529,600 bounds and the updated state. Both reproduced the stored causal prefixes.

**Open numerical discrepancy.** The [shared-history check](../results/inst-qwen4-network-reference-h100.json) examined the five short prompts and the 16, 256 and 1,024 token sweep prompts. It replayed each from the beginning through the first difference between engines, or the last prediction for a matched sequence. The unfused [PyTorch equations](reference.py) chose vLLM's ID in six of the seven disagreements and WarpFactory's ID in one. These cases were selected for disagreement, so the ratio cannot estimate accuracy on arbitrary tokens.

At 1,024 prompt tokens the difference occurred on the first prediction. The existing full projection scored IDs 198 and 6269 at 16.625 each. WarpFactory chose the lower ID. PyTorch scored them at 16.500 and 16.625 and chose 6269, as did vLLM. The discrepancy predates the new schedule and survives a fresh prefill without the prefix bank or the greedy screen. Its upstream cause remains unresolved. The evidence supports preservation of WarpFactory's existing arithmetic on the tested inputs. It cannot establish model quality parity with vLLM.

#### Independent wall measurements

The [length sweep](../results/inst-qwen4-network-full-window-h100.json.gz) and [five short texts](../results/inst-qwen4-network-holdout-h100.json.gz) reran vLLM, the parent and the new policy on H100 `e4e41214-ef43-a1c0-80ab-391fd7b067a5`. The median within-length range over three trials was 0.153% for the new policy and 0.086% for the parent. Even the unchanged region moved by 0.022%. The 0.042% overall reduction is too small to establish a new performance record. The short texts took 1.98275 ms for the new policy, 1.98402 ms for the parent and 3.79560 ms for vLLM.

All 42 sweep sequences and 15 short-text sequences matched both the parent and the archived WarpFactory full projection, including the first generated ID. vLLM matched 2 of 42 and 3 of 15 complete sequences, respectively. Its outputs varied between trials at 10 of 14 sweep lengths. The comparison measures free-running decode on identical prompts. Output equivalence with vLLM remains unverified.

| Cached positions | Schedule parent | New policy | vLLM | Change vs parent |
|---:|---:|---:|---:|---:|
| 16 | 1.99484 | 1.99352 | 3.80021 | -0.066% |
| 256 | 1.99951 | 1.99902 | 3.80395 | -0.024% |
| 1,024 | 2.03408 | 2.03461 | 3.81782 | +0.026% |
| 2,048 | 2.13032 | 2.12721 | 3.85281 | -0.146% |
| 4,096 | 2.13528 | 2.13527 | 3.86318 | -0.000% |
| 8,192 | 2.14267 | 2.14203 | 3.86223 | -0.030% |
| 16,384 | 2.15952 | 2.15465 | 3.88558 | -0.226% |
| 32,768 | 2.19499 | 2.19983 | 3.90982 | +0.221% |
| 65,536 | 2.18143 | 2.18188 | 3.93535 | +0.021% |
| 131,072 | 2.19291 | 2.19926 | 3.96047 | +0.290% |
| 262,144 | 2.23224 | 2.23031 | 3.76071 | -0.086% |
| 524,288 | 2.27680 | 2.27299 | 3.84771 | -0.167% |
| 786,432 | 2.33437 | 2.32920 | 3.92436 | -0.221% |
| 1,048,511 | 2.38759 | 2.38337 | 3.98525 | -0.177% |

### Resource-aware instruction search

The [instruction search archive](../results/inst-qwen4-schedule-h100.json.gz) contains the hardware probes, 51 CUPTI traces summarized by logical owner, proposed offsets and warp assignments, compiled resource records, randomized timing samples, queue counters and decisions. Use the [reproduction procedure](README.md#replay-the-instruction-search) to verify it. Each region ran on one H100, with calibration on that GPU. Cold dependent loads took 689–692 cycles, warmed reads 286–287 cycles, and streaming reads reached 3.03–3.04 TB/s.

| Cached positions in the timing set | Rounds | Alternatives measured | Qualified change |
|---|---:|---:|---|
| 16 to 1,024 | 4 | 85 | Retain the parent |
| 2,048 to 32,768 | 4 | 87 | Retain the parent |
| 65,536 to 262,144 | 5 | 116 | Move the 2 MiB prefetch to a later issue slot, using four warps on even SM IDs with reverse traversal and 8 KiB requests |
| 524,288 to 1,048,511 | 4 | 94 | Retain the parent |

The search excluded 22 infeasible assignments and seven duplicate executables. An earlier exploratory run had promoted a change to the cache setting for the head projection at PC 3496. Greedy lowering removes that projection. The rerun discarded that proposal after comparing the actual emitted launch sequence and argument packets with the incumbent. Only the rerun is included here.

The 382 timed challengers include 46 changes to warp layout and staging, 35 changes to cuts, 48 changes to worker and CTA assignment, 48 iteration plans, 71 alternatives from existing implementations, 73 changes to movement and 61 controls. The changes have different scopes. The synthetic stream suite checks individual mechanisms in isolation. The decoder timings measure their net effect with the surrounding schedule. Neither clustered movement nor a different token handoff won promotion. On the longest region, forcing the transformed vocabulary screen saved 0.279% on the standard prefixes but lost 1.38% geometrically on the appended endings, including a 5.99% loss on one input.

One hundred finalists underwent 22,464 activation checks and 5,578,260,480 comparisons of score upper bounds against the full BF16 projection, with zero errors. Each finalist also replayed a 64-step block from one rotating prefix with 95 state and output tensors checked. The screen checks IDs. The stronger tests run during confirmation and deployment replay. A plateau means the budgeted proposals and controls stopped improving, with no guarantee of global optimality.

#### Same-device wall time

The [length sweep](../results/inst-qwen4-schedule-full-window-h100.json.gz) and [short texts](../results/inst-qwen4-schedule-holdout-h100.json.gz) ran on H100 `e4e41214-ef43-a1c0-80ab-391fd7b067a5`. The prefetch change reduced paired confirmation time by 0.073% over its three lengths. In this independent sweep it saved 0.020% geometrically at those lengths, with one of the three getting slower. Across the full sweep the new schedule was faster at seven lengths and slower at seven. On the five short texts, geometric times were 1.98450 ms for the instruction schedule, 1.98256 ms for the joint parent and 3.79581 ms for vLLM.

Both WarpFactory policies reproduced the earlier full-projection IDs on all 42 length-sweep and 15 short-text runs. The vLLM sequences matched WarpFactory for 1 of 42 and 3 of 15 complete trajectories. This comparison measures free-running decode on matched prompts. It does not show cross-engine numerical equivalence.

| Prompt tokens | Joint parent | Instruction schedule | vLLM | Reduction vs vLLM |
|---:|---:|---:|---:|---:|
| 16 | 1.99102 | 1.99312 | 3.79895 | 47.535% |
| 256 | 1.99840 | 1.99909 | 3.80184 | 47.418% |
| 1,024 | 2.03567 | 2.03424 | 3.81894 | 46.733% |
| 2,048 | 2.12992 | 2.12595 | 3.85159 | 44.803% |
| 4,096 | 2.13463 | 2.13575 | 3.86093 | 44.683% |
| 8,192 | 2.14228 | 2.14278 | 3.86341 | 44.537% |
| 16,384 | 2.15429 | 2.15209 | 3.88833 | 44.653% |
| 32,768 | 2.19521 | 2.19912 | 3.90815 | 43.730% |
| 65,536 | 2.17904 | 2.17870 | 3.93770 | 44.671% |
| 131,072 | 2.19366 | 2.19597 | 3.95729 | 44.508% |
| 262,144 | 2.23164 | 2.22831 | 3.99336 | 44.200% |
| 524,288 | 2.27549 | 2.27582 | 3.84186 | 40.763% |
| 786,432 | 2.33218 | 2.33138 | 3.92691 | 40.631% |
| 1,048,511 | 2.38650 | 2.38615 | 3.98779 | 40.163% |

### Joint schedule and fresh engine comparison

The [14 lengths](../results/inst-qwen4-joint-full-window-h100.json.gz) and [five short texts](../results/inst-qwen4-joint-holdout-h100.json.gz) include the raw samples for both WarpFactory policies and vLLM on GPU `9f44187f-5d42-6d12-f16d-ab1d2251019c`. Each engine ran separately. **Earlier WF** replays the preceding pipeline policy. **Joint WF** is the current default.

| Prompt tokens | Earlier WF | Joint WF | vLLM | Joint reduction vs vLLM |
|---:|---:|---:|---:|---:|
| 16 | 1.99566 | 1.99369 | 3.79532 | 47.470% |
| 256 | 1.99841 | 1.99775 | 3.79956 | 47.422% |
| 1,024 | 2.03390 | 2.03572 | 3.81454 | 46.632% |
| 2,048 | 2.13157 | 2.12757 | 3.84841 | 44.716% |
| 4,096 | 2.13546 | 2.13520 | 3.86248 | 44.719% |
| 8,192 | 2.14282 | 2.14238 | 3.86343 | 44.547% |
| 16,384 | 2.15514 | 2.15387 | 3.88404 | 44.546% |
| 32,768 | 2.19389 | 2.19476 | 3.90609 | 43.812% |
| 65,536 | 2.18101 | 2.17886 | 3.93738 | 44.662% |
| 131,072 | 2.19963 | 2.19457 | 3.95692 | 44.538% |
| 262,144 | 2.23045 | 2.22851 | 3.99726 | 44.249% |
| 524,288 | 2.27361 | 2.27427 | 4.06957 | 44.115% |
| 786,432 | 2.33276 | 2.33105 | 3.92733 | 40.645% |
| 1,048,511 | 2.38971 | 2.38622 | 3.97400 | 39.954% |
| **Geometric mean** | 2.16817 | 2.16679 | 3.90184 | 44.467% |

On the five short texts joint WF took 1.98274 ms geometrically, compared with 3.79619 ms for vLLM (47.77% lower). Both WF policies reproduced all 57 sequences from the archived full projection. vLLM followed its own greedy history and matched WF on 3 of 42 complete sequences in the length sweep and 3 of 15 on short texts. Different continuations can change expert routes and the number of rows rescored. This comparison measures free-running latency and does not establish numerical parity with vLLM.

### What changed during joint scheduling

The [search archive](../results/inst-qwen4-joint-h100.json.gz) records 17 proposal rounds and nine control sweeps on four H100s, one per region. Of 481 attempted alternatives, 475 ran and six were infeasible. These are trial counts, including repeated controls. Of the 336 alternatives screened outside the controls, 185 changed instruction ownership. None of those changes reached the promotion threshold in confirmation. Local work sharing, warp-local exact work, atomic handoffs and last-CTA publication also competed with the previous policy.

| Cached positions | Rounds including controls | Changes accepted | Final controls |
|---|---:|---|---:|
| 0–2,047 | 5 | Drop the 12 MiB hint on the last carry iteration | 14 |
| 2,048–65,535 | 11 | Change both packet readers, issue 1 MiB from two warps on even SMs and enable PDL between activation preparation and the row scan | 15 |
| 65,536–524,287 | 5 | Keep the starting placement | 14 |
| 524,288–1,048,575 | 5 | Keep runtime selection and suppress the early read of the undetermined projection | 20 |

The previous pipeline archive had one missed win. With prefix work enabled, a single queue beat eight in all seven paired blocks at short context. The fresh entry and exit sweeps measured gains of 0.021% and 0.005% for that control, below the 0.06% threshold. In the second region PDL passed a control sweep, reopening the search for three more rounds and another full control sweep. All four regions stopped under the [same rule](README.md#replay-the-joint-search). This establishes a plateau among tested candidates. Implemented instruction adapters, sampling and the two-finalist screen limit coverage.

The final long-context sweep favored a fixed three-bit scan by 0.269% on three plain prefixes. Across all 13 cases it cost 0.993% and the worst median regression was 5.96%. Keeping the query packed gained 0.069% on plain prefixes and only 0.048% overall. Waiting for the dispatch choice before issuing 1, 2 or 4 MiB cost 0.150%, 0.274% and 0.617% respectively. The selected graph skips that hint. These figures use whole-decoder CUDA events, separately from the synchronized engine comparison.

The [boundary replay](../../../tests/script/warp_qwen4_joint_replay.py) covered 70 steps each from 2,042, 65,530, 524,282 and 1,048,505. All 280 IDs matched full-logit argmax. All 69,529,600 bounds held. Single-step and batched runs reproduced recurrent state, history, position, activation and appended KV and index rows. Teacher forcing to each milestone reproduced its cached causal state and first prediction.

### Pipeline scheduling and per-token work

The earlier schedule reduced latency by 43.46% geometrically. Its smallest reduction was 40.035% with 1.4 µs of headroom. This table uses the earlier H100 and its original vLLM samples.

The [search and prompt checks](../results/inst-qwen4-pipeline-h100.json.gz) tested 306 proposals in 28 rounds. The four region searches promoted eight changes. Reopening the longest region with rolling key reads and a transformed vocabulary scan added one promotion. The original search stopped after three failed rounds and recorded controls separately. The joint search above makes those controls eligible for promotion. The [replay procedure](README.md#replay-the-pipeline-search) describes the search budget and numerical checks.

The **plain** column uses the winner before testing alternative text endings. **Pipeline** is the earlier policy after that test. Only the last region changes policy between columns. The headroom is 60% of the vLLM median minus the pipeline median, in µs/token.

| Prompt tokens | Plain WF | Pipeline WF | vLLM | Pipeline reduction | Headroom (µs) |
|---:|---:|---:|---:|---:|---:|
| 16 | 1.99339 | 1.99708 | 3.79636 | 47.395% | 280.7 |
| 256 | 2.00026 | 2.00106 | 3.80144 | 47.360% | 279.8 |
| 1,024 | 2.03632 | 2.03672 | 3.80630 | 46.491% | 247.1 |
| 2,048 | 2.12874 | 2.12814 | 3.84694 | 44.680% | 180.0 |
| 4,096 | 2.13777 | 2.13645 | 3.85884 | 44.635% | 178.9 |
| 8,192 | 2.14447 | 2.14513 | 3.86273 | 44.466% | 172.5 |
| 16,384 | 2.15514 | 2.15613 | 3.88659 | 44.524% | 175.8 |
| 32,768 | 2.19865 | 2.19743 | 3.90908 | 43.786% | 148.0 |
| 65,536 | 2.18218 | 2.18143 | 3.70300 | 41.090% | 40.4 |
| 131,072 | 2.19707 | 2.19691 | 3.72984 | 41.099% | 41.0 |
| 262,144 | 2.23159 | 2.23214 | 3.76173 | 40.662% | 24.9 |
| 524,288 | 2.27064 | 2.27581 | 3.83690 | 40.686% | 26.3 |
| 786,432 | 2.32679 | 2.32800 | 3.92334 | 40.663% | 26.0 |
| 1,048,511 | 2.38061 | 2.38556 | 3.97827 | 40.035% | 1.4 |
| **Geometric mean** | 2.16753 | 2.16853 | 3.83511 | **43.456%** | |

The [pipeline sweep](../results/inst-qwen4-pipeline-full-window-h100.json.gz) and [plain sweep](../results/inst-qwen4-plain-full-window-h100.json.gz) store the raw trials. For the pipeline policy all nine combinations of engine samples cleared 40% at 13 lengths. At 1,048,511 tokens seven of nine cleared 40%, with reductions of 39.887–40.359%. Those combinations reuse the same three samples per engine. The plain winner reached 2.38061 ms there, with a 40.160% reduction and all nine combinations above 40%. These measurements sample the context range and do not bound the cost of every input or run.

On [five short texts](../results/inst-qwen4-pipeline-holdout-h100.json.gz) pipeline WF took 1.98585 ms geometrically against 3.80105 ms for vLLM, a 47.76% reduction. The [plain control](../results/inst-qwen4-plain-holdout-h100.json.gz) took 1.98498 ms. Each WF variant matched the full-projection WF sequence on all 57 timed requests. WF and vLLM agreed on 2 of 42 complete sweep sequences and 3 of 15 short-text sequences. These are independent trajectories. The timing comparison does not establish quality equivalence.

#### Why the demo uses the adaptive scan

For positions from 524,288 onward, the final CTA that packs the activation also computes its L2 norm. At or below 124 it applies a fixed change of basis and the three-bit interval screen with one activation digit. Above that value it uses the original four-bit screen with two digits. The threshold predicts the amount of extra work. It never drops a row. A row can be discarded only if its conservative bound and tie order cannot beat an already scored row. The [error analysis](README.md#why-a-transformed-screen-preserves-the-greedy-decision) describes the additional rounding allowance. The extra three-bit weights and row metadata use about 186 MiB. Earlier regions retain the four-bit screen.

The optimizer tested five text endings on two long prefixes in addition to the three plain prefixes. The story ending increased the price of the fixed three-bit scan because many more rows survived. At 1,048,511 tokens, the plain continuation had 59 of 64 activation norms at or below 124. All 32 norms after the story ending were above it. On that ending the median number of queued rows fell from 86,461 to 3,712.5 per step when the switch was enabled. The following times are whole-decoder CUDA-event medians in ms/token during qualification, outside the wall-time comparison.

| Prefix | Ending | Before refinement | Fixed three-bit | Adaptive |
|---:|---|---:|---:|---:|
| 524,288 | Plain | 2.29101 | 2.26988 | 2.27590 |
| 524,288 | Story | 2.30364 | 2.42073 | 2.31015 |
| 1,048,511 | Plain | 2.40684 | 2.38246 | 2.38774 |
| 1,048,511 | Story | 2.41947 | 2.56109 | 2.41503 |

#### How much each placement costs

The [matched controls](../results/inst-qwen4-pipeline-controls-h100.json.gz) change one decision relative to the deployed long-region schedule. Each cell gives the difference of CUDA-event medians in **µs per decode token** from nine shuffled blocks of 64 steps on a second H100. A positive value is the extra time for that alternative. These changes interact and should not be added.

| Alternative | 524,288 | 786,432 | 1,048,511 |
|---|---:|---:|---:|
| Replace the named carry barrier with block atomics | +36.65 | +36.52 | +36.06 |
| Assign exact rows to fixed warps | +19.77 | +22.29 | +20.05 |
| Use CTA-local work distribution | +15.32 | +20.32 | +16.64 |
| Start with dynamic tickets immediately | +1.41 | +1.47 | +1.41 |
| Use eight queues after the static prefix | +0.71 | +0.37 | +0.42 |
| Disable PDL from activation packing to scoring | +0.93 | +1.33 | +0.79 |
| Remove the last-trip read of the next projection | +2.10 | +2.12 | +1.64 |
| Restore the earlier read in 32-warp streams | +2.56 | +2.73 | +2.71 |
| Remove next-trip register loading | +18.41 | +26.35 | +33.77 |
| Keep query fragments packed until use | -1.40 | -0.74 | -1.28 |
| Use the four-bit scan throughout | +12.47 | +12.04 | +13.71 |
| Use two digits for rotated activations | +3.16 | +2.98 | +3.23 |
| Use the three-bit scan throughout | -6.37 | -5.76 | -5.57 |

* **Warp assignment.** The final writer and its early reads can move together. When the writer consumes shared partials the compiler moves the barrier participants as a group. In the longest region warp 15 retires the residual for each 32-warp FP8 tile. Moving its PDL announcement and the next launch’s forwarded announcement are separate decisions.
* **Overlapping memory operations.** A four-warp ordered fold issues a hint for 12 MiB of packed weights on its fourth pass. The 32-warp streams delay a 4 MiB hint until after their own weight reads. SM parity selects issuers for the latter. Missing hints have no correctness effect. Index scoring uses 16 lanes per row, four rows per iteration and a 128-register ceiling. The next group’s BF16 keys can be in flight while the warp computes on the current FP32 values.
* **Runtime scheduling.** The selected tail starts each warp with one static job, then uses one global queue. Variable survivor counts justify stealing work here. The short, ordered dependency inside a CTA favors a named barrier. The PDL effect on the final edge alone is small. Leaving the query packed saved 0.049% geometrically in the follow-up control, below the 0.05% promotion threshold.

### Previous packet scheduling and prompt qualification

The [earlier packet search](../results/inst-qwen4-repair-h100.json.gz) repriced the order of lossless BF16 restoration, access to correction records and register limits together with the greedy reduction. Across both searches WarpFactory tested 518 proposals in 70 rounds and promoted 16 placements. Seven promotions came after exchanging schedules across context regions. Both searches stopped twice in each region after three rounds without a confirmed improvement. See [reproduction steps](README.md#reprice-packet-access-and-check-prompt-sensitivity).

| Prompt tokens | First greedy WF | Qualified WF | vLLM | Reduction | Gap (µs) |
|---:|---:|---:|---:|---:|---:|
| 16 | 2.0027 | 2.0044 | 3.7964 | 47.203% | -273.5 |
| 256 | 2.0071 | 2.0086 | 3.8014 | 47.163% | -272.3 |
| 1,024 | 2.0481 | 2.0460 | 3.8063 | 46.247% | -237.8 |
| 2,048 | 2.1418 | 2.1427 | 3.8469 | 44.300% | -165.4 |
| 4,096 | 2.1465 | 2.1491 | 3.8588 | 44.308% | -166.2 |
| 8,192 | 2.1539 | 2.1558 | 3.8627 | 44.190% | -161.8 |
| 16,384 | 2.1680 | 2.1692 | 3.8866 | 44.189% | -162.8 |
| 32,768 | 2.2060 | 2.2080 | 3.9091 | 43.516% | -137.4 |
| 65,536 | 2.1892 | 2.1846 | 3.7030 | 41.004% | -37.2 |
| 131,072 | 2.2060 | 2.1989 | 3.7298 | 41.046% | -39.0 |
| 262,144 | 2.2371 | 2.2318 | 3.7617 | 40.671% | -25.3 |
| 524,288 | 2.2974 | 2.2946 | 3.8369 | 40.197% | -7.5 |
| 786,432 | 2.3556 | 2.3508 | 3.9233 | 40.081% | -3.2 |
| 1,048,511 | 2.4170 | 2.4121 | 3.9783 | 39.369% | +25.1 |
| **Geometric mean** | 2.1810 | 2.1797 | 3.8351 | 43.166% | |

[Wall-time data](../results/inst-qwen4-repair-full-window-h100.json.gz) use ordinary greedy decoding on both engines. The gap is WF latency minus 60% of vLLM latency. [Five short text prompts](../results/inst-qwen4-repair-holdout-h100.json.gz) averaged 1.9939 ms for WF and 3.8010 ms for vLLM geometrically (47.54% lower). The same texts also served as long-context qualification endings. All 57 complete WF outputs matched full projection. Independent WF and vLLM trajectories agreed on 2 of 42 sweep trials and 3 of 15 short text trials. These timings do not establish quality equivalence.

Eleven lengths cleared 40% in every pairing of the three samples from each engine. At 524,288 tokens six of nine pairings cleared 40% (39.85–40.29%). At 786,432 seven of nine did (39.83–40.35%). At the limit none did (39.28–39.67%). These are observed ranges. The nine pairings reuse the same samples. vLLM generated more than one sequence over the three timed trials at ten lengths.

Each row below gives the correction load policy, traversal and register ceiling by physical reduction shape. Local uses normal cached loads and global uses the L2-only load. Paired order restores one quartet at a time. The dot still accumulates in its original order. Here PDL connects activation packing to row scoring.

| Starting position | One piece | Two pieces | Screen bits | Queues | PDL |
|---:|---|---|---:|---:|---|
| 0–2,047 | local, paired, 72 | global, linear, 64 | 4 | 8 | no |
| 2,048–65,535 | local, paired, 80 | global, linear, 64 | 4 | 1 | no |
| 65,536–524,287 | local, paired, 80 | local, linear, 64 | 4 | 1 | yes |
| 524,288–1,048,575 | local, paired, 80 | Inherited | 4 | 1 | no |

#### Check the cost of data-dependent work

The longest region initially favored a three-bit screen on the repeated records. The qualification pass appended each text to two causal prefixes. For each ending it excluded those additional prompt tokens and timed 32 further decode steps in five shuffled blocks. The table compares layouts differing only in code width. Rows are median exact-work counts per step after seeding. Times are CUDA event medians for the entire decoder in ms/token.

| Prefix | Ending | Rows at 3 bits | Rows at 4 bits | 3 bits | 4 bits | Difference (µs) |
|---:|---|---:|---:|---:|---:|---:|
| 524,288 | Geography | 18,943.0 | 348.0 | 2.3304 | 2.2965 | +33.9 |
| 524,288 | Code | 5,076.5 | 202.5 | 2.3204 | 2.2970 | +23.3 |
| 524,288 | Arithmetic | 30,273.0 | 438.0 | 2.3541 | 2.2964 | +57.7 |
| 524,288 | Story | 146,213.5 | 2,766.0 | 2.5318 | 2.3060 | +225.9 |
| 524,288 | Chinese | 47,142.5 | 372.5 | 2.4159 | 2.2991 | +116.8 |
| 1,048,511 | Geography | 5,965.5 | 181.5 | 2.4192 | 2.4116 | +7.6 |
| 1,048,511 | Code | 1,503.0 | 120.5 | 2.4196 | 2.4139 | +5.7 |
| 1,048,511 | Arithmetic | 22,634.0 | 379.0 | 2.4639 | 2.4126 | +51.3 |
| 1,048,511 | Story | 174,738.5 | 3,712.5 | 2.6885 | 2.4240 | +264.5 |
| 1,048,511 | Chinese | 63,271.0 | 551.5 | 2.5500 | 2.4159 | +134.0 |

The release test compares each candidate against the search winner on these ten cases and the three plain long cases. It requires a confirmed geometric improvement over shuffled blocks and less than 1% regression at every point. Four bits won on all ten appended cases, saving 5.7–264.5 µs per token. The final schedule uses four bits throughout that region. No text classification runs during generation.

#### Why the decoder kept direct index scoring

A separate [H100 experiment](../results/inst-qwen4-index-cutoff-h100.json.gz) tested 54 placements with two ways to connect a lower-bound histogram to the exact rescore. One launches a CTA to publish a threshold. The other gives each lane four counts and recomputes the threshold in each warp. An integer tensor operation scores 16 keys against two signed digits per query head. Warp ballots assign surviving rows to groups of lanes that repeat the original FP32 dot with BF16 inputs. Every score tied at the top-512 boundary must survive.

With a fixed query at each of nine layers, direct scoring took 232.3 µs in total. One layout grouped eight lanes per row, read 16 rows per warp and used 792 tensor CTAs. Holding the rest fixed, a separate cutoff took 231.1 µs and a warp cutoff took 220.1 µs, including query preparation. Each median covers 19 shuffled blocks.

In whole-decoder trials the key and query conversion shared a launch with normalization and rotation. The pilot kept the original BF16 cache plus 340 MiB of key codes and bounds for ten layers. A 12-step screen covered 36 placements. The four fastest alternatives then replayed 48 steps at each length in nine shuffled blocks. IDs, recurrent state and newly completed index rows matched the direct path in the checks. The table reports the lowest alternative median at each length in µs/token. The best alternatives used 32 rows per warp and eight lanes per row.

| Prompt tokens | Direct | Best alternative | Added time | Tensor CTAs |
|---:|---:|---:|---:|---:|
| 524,288 | 2,298.8 | 2,340.2 | +41.5 | 264 |
| 786,432 | 2,355.4 | 2,399.2 | +43.8 | 264 |
| 1,048,511 | 2,407.3 | 2,423.7 | +16.4 | 792 |

All four alternatives lost every paired block. The isolated test used fixed queries, nine layers and pre-encoded keys. The decoder included changing queries, all ten layers, live key append and the downstream selection. These trials cannot attribute the difference to any single component. The prototype stayed out of the deployed schedule.

### First single-position greedy search

The greedy schedule uses the ID as the live output of the last projection. The full column retains the previous schedule that computes all logits. Each reduction compares the new greedy path to ordinary on-device vLLM. The final column is the difference from 60% of vLLM latency in µs. Negative values meet the target.

| Prompt tokens | Full WF | Greedy WF | vLLM | Reduction | Gap (µs) |
|---:|---:|---:|---:|---:|---:|
| 16 | 2.149 | 2.003 | 3.796 | 47.25% | -275.1 |
| 256 | 2.163 | 2.007 | 3.801 | 47.20% | -273.8 |
| 1,024 | 2.203 | 2.048 | 3.806 | 46.19% | -235.7 |
| 2,048 | 2.301 | 2.142 | 3.847 | 44.32% | -166.3 |
| 4,096 | 2.304 | 2.147 | 3.859 | 44.37% | -168.8 |
| 8,192 | 2.310 | 2.154 | 3.863 | 44.24% | -163.7 |
| 16,384 | 2.325 | 2.168 | 3.887 | 44.22% | -164.0 |
| 32,768 | 2.364 | 2.206 | 3.909 | 43.57% | -139.4 |
| 65,536 | 2.349 | 2.189 | 3.703 | 40.88% | -32.6 |
| 131,072 | 2.362 | 2.206 | 3.730 | 40.86% | -31.9 |
| 262,144 | 2.393 | 2.237 | 3.762 | 40.53% | -19.9 |
| 524,288 | 2.455 | 2.297 | 3.837 | 40.12% | -4.7 |
| 786,432 | 2.514 | 2.356 | 3.923 | 39.96% | +1.6 |
| 1,048,511 | 2.571 | 2.417 | 3.978 | 39.24% | +30.1 |
| **Geometric mean** | 2.337 | 2.181 | 3.835 | 43.13% | |

The [14-length archive](../results/inst-qwen4-greedy-full-window-h100.json.gz) retains warm synchronized trials and ordinary vLLM samples including the earlier separate offload control. On [five independent text prompts](../results/inst-qwen4-greedy-holdout-h100.json.gz) the geometric means were 1.993 ms for greedy WF and 3.801 ms for vLLM, a 47.56% reduction. All 57 measured continuations matched the full-projection WF archive token for token, including the first ID. Complete WF and vLLM outputs agreed in 2 of 42 trials across lengths and 3 of 15 text trials. These are independent greedy trajectories. A speed comparison does not establish equivalent outputs or model quality.

The [search](../results/inst-qwen4-greedy-h100.json.gz) tested 296 placements in 33 rounds. It made 7 promotions, 3 after restarting. All four regions stopped twice after three successive rounds without a confirmed improvement. Final validation checked 222,494,720 row bounds and all 896 input activations and greedy IDs against the preceding full projection. There were no mismatches or violated bounds. [Method and rerun instructions](README.md#reproduce-the-greedy-output-search) describe the arithmetic and the output contract.

### Greedy queue controls

The projection has 248,320 rows. All placements selected in the first search read four-bit weight codes, split the activation into two signed digits, assign a row to a warp in four-warp CTAs and retarget an earlier prefetch. Each seed CTA nominates one row for exact evaluation. The first two regions use 768 four-warp CTAs, the third uses 256 eight-warp CTAs and the fourth uses 256 four-warp CTAs. A second pass compacts every row that can still win into one queue. The first 2,112 entries have predetermined workers in 528 CTAs. Atomic ticket claims cover any excess. The final reduction publishes the next token and advances history together.

[Matched controls](../results/inst-qwen4-greedy-controls-h100.json.gz) report five shuffled 64-step blocks per length. Each cost is the median paired change in µs per decoded token relative to the chosen schedule. Positive numbers cost time. The count is the median number of rows actually enqueued per step. The spill column counts steps out of 64 that issued any dynamic claims. Counts come from a separate untimed replay.

| Tokens | Rows | Spill | Warp intervals | CTA masks | All tickets | Eight queues | Eight, all tickets | PDL | No prefetch | Separate advance | Three bits |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1198 | 24 | +16.1 | +19.9 | -0.6 | -1.5 | +1.8 | -0.4 | -0.9 | +0.2 | +162.8 |
| 256 | 278.5 | 5 | +16.3 | +16.8 | +0.7 | -0.6 | +2.0 | -1.4 | -0.8 | +1.1 | +55.1 |
| 1024 | 193.5 | 1 | +15.7 | +13.6 | +0.3 | -1.0 | +1.7 | -1.0 | +0.2 | +0.5 | +16.8 |
| 2048 | 161.5 | 0 | +14.5 | +11.8 | +0.7 | +0.0 | +1.8 | -1.8 | +0.5 | +0.4 | +19.0 |
| 4096 | 227 | 1 | +15.7 | +13.1 | +1.5 | +0.0 | +2.3 | -1.2 | +0.2 | -0.1 | +19.3 |
| 8192 | 178.5 | 0 | +15.2 | +11.5 | +0.6 | -0.2 | +1.3 | -1.8 | +1.6 | +0.2 | +13.3 |
| 16384 | 205.5 | 0 | +14.9 | +11.5 | +0.8 | -0.4 | +1.4 | -2.3 | +0.7 | -0.6 | +13.8 |
| 32768 | 180 | 0 | +14.1 | +10.9 | -0.8 | -1.5 | +0.7 | -3.2 | +0.6 | -1.1 | +6.1 |
| 65536 | 199 | 0 | +16.2 | +12.3 | +2.2 | +0.8 | +2.1 | +0.4 | +1.6 | +2.3 | +12.6 |
| 131072 | 110 | 0 | +13.0 | +9.0 | +1.8 | +1.1 | +1.5 | -0.4 | +1.0 | +2.6 | -5.9 |
| 262144 | 80.5 | 0 | +11.7 | +7.4 | +0.4 | +0.1 | +1.1 | -1.3 | +0.4 | +1.4 | +4.9 |
| 524288 | 87 | 0 | +11.5 | +6.5 | +0.6 | +0.4 | +1.4 | -1.1 | +0.8 | +0.4 | -2.0 |
| 786432 | 147.5 | 0 | +13.2 | +7.9 | +0.2 | -0.8 | +1.1 | -1.8 | +0.5 | -0.4 | -1.2 |
| 1048511 | 104 | 0 | +11.4 | +6.1 | +0.1 | -0.2 | +0.7 | -1.1 | -0.0 | -0.2 | -5.1 |

At 16 tokens the queue ranged up to 41,397 rows. At the context limit it peaked at 745. Only 31 of the 896 steps needed dynamic claims. The producer still used atomic reservations to compact the rows on every step with survivors. Median savings across lengths were 14.7 µs over independent warp intervals and 11.5 µs over CTA mask sharing. The incremental cost of claiming every job by ticket was 0.6 µs at the median length. This explains how compaction can win even on traces with no dynamic claims.

The last five controls change striping plus the static prefix, enable PDL between activation packing and scoring, remove the upstream code prefetch, restore a separate history update, or use three-bit codes. The last option reads less but its wider bounds can send many more rows to exact evaluation. PDL and three bits won at some longer lengths in these independent controls. Check their interaction over a full region before promotion. Results for atomic arrivals and queues on regular FP8 projection work appear [below](#sharing-rank-work-and-overlapping-the-final-reduction).

## Earlier full-projection and speculative comparisons

The following tables retain the full-projection baseline (39.1% ordinary latency reduction, 7 lengths at the target) and the previous opt-in verification path. They predate the greedy rewrite.

### Repeated records

| Prompt tokens | Ordinary WF | Ordinary vLLM | Reduction | Verified WF | vLLM n-gram | Reduction | Verified WF vs ordinary vLLM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2.149 | 3.796 | 43.4% | 1.551 | 1.243 | -24.8% | 59.1% |
| 256 | 2.163 | 3.801 | 43.1% | 1.377 | 1.251 | -10.1% | 63.8% |
| 1,024 | 2.203 | 3.806 | 42.1% | 1.309 | 0.968 | -35.2% | 65.6% |
| 2,048 | 2.301 | 3.847 | 40.2% | 1.631 | 1.378 | -18.4% | 57.6% |
| 4,096 | 2.304 | 3.859 | 40.3% | 1.689 | 2.155 | 21.6% | 56.2% |
| 8,192 | 2.310 | 3.863 | 40.2% | 1.639 | 1.976 | 17.1% | 57.6% |
| 16,384 | 2.325 | 3.887 | 40.2% | 1.669 | 2.282 | 26.9% | 57.0% |
| 32,768 | 2.364 | 3.909 | 39.5% | 1.666 | 1.689 | 1.4% | 57.4% |
| 65,536 | 2.349 | 3.703 | 36.6% | 1.667 | 2.099 | 20.6% | 55.0% |
| 131,072 | 2.362 | 3.730 | 36.7% | 1.683 | 1.802 | 6.6% | 54.9% |
| 262,144 | 2.393 | 3.762 | 36.4% | 1.725 | 2.431 | 29.1% | 54.1% |
| 524,288 | 2.455 | 3.837 | 36.0% | 1.796 | 1.777 | -1.1% | 53.2% |
| 786,432 | 2.514 | 3.923 | 35.9% | 1.764 | 1.930 | 8.6% | 55.0% |
| 1,048,511 | 2.571 | 3.978 | 35.4% | 1.895 | 2.194 | 13.6% | 52.4% |
| **Geometric mean** | 2.337 | 3.835 | 39.1% | 1.640 | 1.741 | 5.8% | 57.2% |

The [previous run](../results/inst-qwen4-binding-full-window-h100.json.gz) measured 2.354 ms geometric mean for ordinary WF. The new run measured 2.337 ms (-0.74%). It had a lower median at 14 of 14 lengths and reproduced all 42 ordinary WF output sequences.

Pairing each of the three WF samples with each of the three vLLM samples gives a range of 43.3%–43.5% lower latency at 16 tokens and 35.3%–35.7% at the maximum prompt. Across all nine pairings, 7 of 14 lengths cleared the target in every case. These ranges describe the observed runs. The engines ran at different times and the ranges do not estimate run-to-run uncertainty on other systems.

Repeated records make draft acceptance unusually high. Verified WF had 57.2% lower latency than ordinary vLLM. That comparison changes decoding methods. With vLLM's learned embedding on the CPU, ordinary WF had 40.4% lower latency. See the [samples, prompt hashes, commit traces and generated IDs](../results/inst-qwen4-full-window-h100.json.gz).

### Independent short prompts

| Prompt tokens | Ordinary WF | Ordinary vLLM | Reduction | Verified WF | vLLM n-gram | Reduction | Verified WF vs ordinary vLLM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 2.148 | 3.800 | 43.5% | 2.385 | 3.560 | 33.0% | 37.2% |
| 24 | 2.147 | 3.802 | 43.5% | 2.644 | 5.220 | 49.3% | 30.4% |
| 30 | 2.149 | 3.801 | 43.5% | 2.685 | 2.215 | -21.2% | 29.4% |
| 28 | 2.149 | 3.801 | 43.5% | 1.989 | 3.601 | 44.8% | 47.7% |
| 31 | 2.149 | 3.801 | 43.5% | 2.336 | 5.007 | 53.4% | 38.6% |
| **Geometric mean** | 2.149 | 3.801 | 43.5% | 2.394 | 3.751 | 36.2% | 37.0% |

The [five prompts](holdout.json) include prose, arithmetic, code and Chinese. Ordinary WF latency was 43.5% lower than ordinary vLLM. Verified WF latency was 36.2% lower than speculative vLLM. [Raw samples](../results/inst-qwen4-holdout-h100.json.gz) include the number of outputs accepted per WF call.

### Correctness and scope

* The warp team search matched every logit of the preceding schedule over 16 consecutive decode steps at every length. In that test, event latency moved from 2.179 to 2.167 ms at 16 tokens, from 2.333 to 2.320 ms at 4,096 and from 2.606 to 2.587 ms at 1,048,511. The tables above use wall time.
* Verified WF reproduced the complete ordinary WF output on every timed request. The rejection test forces early and late mismatches and checks every accepted logit, recovered continuation, recurrent state and appended cache row through the limit.
* The engines run independently. Their complete 65-ID outputs matched on 2 of 42 ordinary trials across lengths and 3 of 15 on short text. vLLM generated more than one sequence across repeats at 10 of 14 lengths. Different continuations can change expert routes and draft acceptance. These measurements do not establish quality equivalence.

## What changed the schedule

### Share lookups across a subset of warps

The [latest search](../results/inst-qwen4-flow-h100.json.gz) measured **467 schedules in 44 rounds**. It promoted 7 changes, including 2 after exchanging schedules and restarting. Each of four regions stopped three times after three rounds without a confirmed gain. The compiler measured 19 distinct partitions. In 104 trials the instruction groups differed from the current placement. The candidate counts include 42 schedules with dynamic tickets, 8 with whole-grid atomic waits and 11 with cooperative grid barriers. Categories overlap.

In all four regions the compiler changed the allocation of work within 40 FP8 projections. Each CTA has 32 warps. Four teams of eight warps each consume two consecutive ranks. Warp six in each team walks the ordered keys once and writes its two rank IDs. The first four warps compute independent BF16 rows. Each team uses its own named barrier. After the incoming PDL wait, 16 threads read probabilities while the warps reconstruct FP8 activations.

The direct layout has 16 threads perform both ordered sums. In the other layout four warps compute 128 independent partial sums, round them to BF16 and publish them in shared memory. The final 16 threads keep the original order over eight experts. See the [matched controls](#sharing-rank-work-and-overlapping-the-final-reduction).

The first restart exchanged schedules across regions. The second reserved a portion of the screen for simultaneous changes to block size, block count and query lifetime. It found two improvements after the first restart stalled. Both longer regions kept the query in registers and reduced the grid from 528 to 264 blocks. The chosen 256-thread block assigns eight lanes to two rows. This halves the number of rows covered in one pass from 33,792 to 16,896, giving each worker more opportunities to reuse the same query.

The last column shows the median change across each region's sampled lengths, relative to the [preceding placement](../results/inst-qwen4-binding-h100.json.gz) replayed with this emitter.

| Prompt lengths | Rounds in each pass | Promotions | First sum | µs/token |
|---|---:|---:|---|---:|
| 16–1,024 | 4 + 3 + 3 | 1 | Four warps | -11.9 |
| 2,048–32,768 | 4 + 3 + 3 | 1 | Four warps | -14.3 |
| 65,536–262,144 | 4 + 3 + 4 | 2 | Direct | -21.7 |
| 524,288–1,048,511 | 6 + 3 + 4 | 3 | Direct | -22.2 |

### Decide which dispatch choices to compile

The [launch binding search](../results/inst-qwen4-binding-h100.json.gz) timed 293 plans in 27 rounds. All three promotions came before the restarts. Every region stopped twice after three rounds without a confirmed gain. The search also timed 43 plans with dynamic tickets, 4 with whole-grid atomic waits and 6 with cooperative grid barriers. These counts can overlap.

The trigger, cutoff and binding searches measured 953 schedules across 84 rounds and promoted 11 changes. The archived assignments contain 25 distinct ways of grouping instruction addresses into owners. In 254 trials the grouping differed from the incumbent for that round. Counting owners ignores changes to warp widths, issue order and connections within each group. An owner may emit several CUDA launches. Of the measured schedules, 118 used dynamic tickets, 25 used whole-grid atomic waits and 26 used cooperative grid barriers. The search is bounded by the registered implementations and operand layouts.

The compiler groups placements by argument counts, scalar settings, launch widths and grid sizes. It can compile a subset of the fixed operands into one placement or change multiple placements together. The same compiled launch handles changing positions and live score cutoffs. The optimizer tests ordinary full decode under each alternative. See the [matched controls](#static-and-runtime-dispatch).

The table gives rounds before + after restart. The last column is the median validation change across sampled lengths relative to the [preceding policy](../results/inst-qwen4-cutoff-h100.json.gz) recompiled on the same emitter. Negative values are faster.

| Sampled prompts | Rounds | Promotions | First decision | µs/token |
|---|---:|---:|---|---:|
| 16–1,024 | 3 + 3 | 0 | Keep existing launches | +0.5 |
| 2,048–32,768 | 4 + 3 | 1 | Bind score and selection arguments together | -4.8 |
| 65,536–262,144 | 4 + 3 | 1 | Bind the selection arguments only | -23.1 |
| 524,288–1,048,511 | 4 + 3 | 1 | Bind only the local tile limit for selection | -22.4 |

### Refine an ordered threshold

The [cutoff search](../results/inst-qwen4-cutoff-h100.json.gz) measured 286 plans in 28 rounds and promoted 4. Each region reached three rounds without a confirmed gain twice, with a restart and exchange between regions. Of the measured plans, 30 used dynamic tickets, 11 used whole-grid atomic waits and 10 used cooperative grid barriers. Counts can overlap.

The compiler can now give the last arriving CTA the same digit reduction as the CTA that owns an entire local tile. A short positive-score histogram may resolve the cutoff immediately, narrow the calculation to two passes or require a full scan of all bits. The decision depends on the data. The schedule can assign the final ballot scan to one warp and choose where to retain or clear counts.

The table gives rounds before + after restart. The last column is the median event-time change across the region's sampled lengths relative to the [preceding policy](../results/inst-qwen4-trigger-h100.json.gz) on the same emitter. Negative values are faster. See the [control trials](#cutoff-selection-and-worker-costs) for the individual contributions.

| Sampled prompts | Rounds | Promotions | First promotion | µs/token |
|---|---:|---:|---|---:|
| 16–1,024 | 4 + 3 | 1 | Stream 40 packed weights and 40 first expert reads | -1.9 |
| 2,048–32,768 | 4 + 3 | 1 | Narrow the cutoff before the exact scan | -12.3 |
| 65,536–262,144 | 4 + 3 | 1 | Retile score reads and publication, reorder work, change register limits | -0.5 |
| 524,288–1,048,511 | 4 + 3 | 1 | Stream 40 packed inputs, reuse the rank scan barriers and assign a warp to the ballots | -6.4 |

### Trigger placement and ownership of the next reduction

The [handoff search](../results/inst-qwen4-trigger-h100.json.gz) timed 374 candidate plans in 29 rounds. All four promotions came before the regional restarts. Each region stopped after three rounds without a confirmed gain, restarted and reached that condition again. This bounds the search effort. New transformations can still improve the result.

The table counts changes from the [preceding policy](../results/inst-qwen4-memory-h100.json.gz) by instruction site. Rounds show the first search plus the restart. The last column is the median change across the region's sampled lengths in the final GPU event test. Negative values are faster.

| Sampled prompts | Rounds | Promotions | PDL triggers moved | Longer segments | Register limits changed | µs/token |
|---|---:|---:|---:|---:|---:|---:|
| 16–1,024 | 5 + 3 | 1 | 40 | 0 | 0 | -2.8 |
| 2,048–32,768 | 4 + 3 | 1 | 40 | 10 | 0 | -6.5 |
| 65,536–262,144 | 4 + 3 | 1 | 40 | 10 | 37 | -5.6 |
| 524,288–1,048,511 | 4 + 3 | 1 | 40 | 10 | 0 | -5.2 |

All four schedules deferred the expert reduction's outgoing trigger until after the first independent reads. The data wait stayed in place. At indexed lengths, four warps each issue 128 contiguous attention terms per turn, up from 64. Only the FP32 accumulator passes between warps. The 65,536–262,144 region also raised the ceiling from 56 to 64 registers in 37 grids. The search evaluated 45 plans with dynamic tickets, 10 with whole-grid atomic waits and 10 with cooperative grid barriers. The [matched controls](#when-to-signal-the-next-grid) separate assignment costs from the costs of their connections.

### Work per CTA, register use and cache policy

The [grid search](../results/inst-qwen4-grid-search-h100.json.gz) measured 533 candidates in 31 rounds and promoted 5. The [read policy search](../results/inst-qwen4-read-search-h100.json.gz) started from those winners, measured 446 candidates in 40 rounds and promoted 9. The [joint search](../results/inst-qwen4-memory-h100.json.gz) split read groups by emitted grid and tried register ceilings around the occupancy threshold. Both decoding modes use the same index generator. It measured 218 candidates in 25 rounds and promoted 1. Across the three searches, 2 of 15 promotions came after the regional restarts. Every region reached three rounds without a confirmed gain both before and after restart. This is a stopping rule for the sampled neighborhood. Other legal assignments remain unexplored.

The table shows rounds before + after restart and the median change in GPU event time across lengths in each region, in µs per token. Each search measures its own parent. Negative values are faster. The final grid column gives blocks × threads, histogram location and threshold prefix algorithm. The last column counts nondefault weight reads by launch site, then gives the key read choice. Bypass requests no new L1 allocation. The dense region skips scoring. The next region switches from a direct scan to global counters above 8,192 live groups. CTA means each block accumulates its own counts before publishing them.

| Sampled prompts | Grid rounds | Change | Read rounds | Change | Joint rounds | Change | Final grid | Weight sites / key read |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 16–1,024 | 4 + 3 | -13.1 | 7 + 3 | -19.4 | 3 + 3 | -0.1 | dense | 111 bypass, 1 stream |
| 2,048–32,768 | 4 + 3 | -11.9 | 4 + 5 | -19.4 | 3 + 3 | -0.9 | 264 × 128, global, serial | 71 bypass, 41 stream / default |
| 65,536–262,144 | 7 + 3 | -19.4 | 7 + 6 | -18.6 | 3 + 3 | 0.0 | 660 × 256, CTA, scan | 31 bypass, 81 stream / default |
| 524,288–1,048,511 | 4 + 3 | -21.6 | 5 + 3 | -17.8 | 4 + 3 | -5.1 | 528 × 256, CTA, serial | 71 bypass, 41 stream / stream |

None of the 16 joint read and register probes earned a promotion on its own. The final gain came from [combining six groups of changes](#can-a-slower-edit-be-useful-in-a-combined-placement).

The searches retimed **134** plans using dynamic tickets, **33** using whole-grid atomic waits and **24** using a cooperative grid barrier. These counts can overlap. A candidate can change the assignment on either side of a connection. The [controlled comparisons](#where-to-accumulate-counts-and-when-to-use-a-queue) separate those changes.

### Moving reads and writes, then budgeting registers

The [movement search](../results/inst-qwen4-movement-search-h100.json.gz) measured 751 candidates in 44 rounds and promoted 11 changes. The [register search](../results/inst-qwen4-budget-h100.json.gz) started with those winners and added per-launch register limits. It measured 398 candidates in 31 rounds and promoted 7. Restarts contributed 5 of the 18 promotions. Each region stopped after three consecutive rounds without a confirmed gain, exchanged placements with the other regions and reached the same stopping condition again. This is a plateau within a bounded search.

The searches also retimed whole graphs with runtime connections. The first and second searches evaluated 28 and 7 candidates with ticket queues, 8 and 7 with a whole-grid atomic rendezvous and 9 and 12 with a cooperative grid barrier. Counts can overlap. All four winners retained direct work assignment on the routed grids. They issued 4 MiB of packed weight hints before the shared barrier in 30 updates and assigned four adjacent lanes to each final row at 40 sites.

Changes are median differences in GPU event time in µs per token across the listed samples. Each search measured its own parent. Rounds show the counts before and after restart. The score shape gives lanes per key × rows per subgroup. The last column shows requested register ceiling × number of launches per token.

| Sampled prompt range | Movement rounds | Change | Register rounds | Change | Score shape | Register ceilings |
|---|---:|---:|---:|---:|---|---|
| 16–1,024 | 4 + 3 | -32.4 | 5 + 3 | -72.0 | inactive | 40 × 3, 64 × 40, 72 × 1, 80 × 80, 96 × 10 |
| 2,048–32,768 | 4 + 8 | -46.3 | 5 + 3 | -77.2 | 8 × 1 | 40 × 3, 64 × 40, 72 × 1, 80 × 80, 96 × 10 |
| 65,536–262,144 | 5 + 12 | -75.5 | 4 + 3 | -60.6 | 8 × 1 | 48 × 3, 56 × 40, 64 × 40, 72 × 2, 80 × 40, 96 × 10 |
| 524,288–1,048,511 | 5 + 3 | -79.4 | 5 + 3 | -78.0 | 8 × 2 | 64 × 80, 80 × 40 |

The compiler can place a future immutable read on an earlier launch, assign output writers independently of the dot products and change subgroup size independently of row reuse. For the sparse gather it can compact each 512-row tile in parallel, publish a count, then find each requested output by binary search over the prefix counts. The old ballot path and the dense bypass remain available. These moves use the registered operand layouts. The compiler still needs an adapter for an unfamiliar collective or storage format. CUDA places the CTAs on physical SMs. Register trials group launches by emitted code, block size and grid size. Edits to two launches can be combined even if a single placement owns both of them.

### Previous tile and issuer searches

The [tile search](../results/inst-qwen4-tile-search-h100.json.gz) measured 607 candidates in 38 rounds and promoted 11. The [issuer search](../results/inst-qwen4-prefetch-h100.json.gz) started with those winners. It measured 503 candidates in 38 rounds and promoted 7. The two restarts contributed 7 of the 18 promotions. Each region stopped after three consecutive rounds without a confirmed win, both before and after the restart. This stop applies to the sampled candidates.

The columns show rounds before + after restart and median paired changes in **µs per decode token** across each region's measurement points. Each search replayed its own parent. Changes from separate runs include timing scatter. The issuer counts refer to weight hints on the four-way mix. The mask column count falls back to 16 whenever a narrower layout lacks capacity. Odd means only CTAs assigned to odd-numbered SMs issue these hints. The assignment itself stays with CUDA.

| Sampled prompt range | Tile rounds | Tile change | Issuer rounds | Issuer change | Hint route × sites | Mask columns |
|---|---:|---:|---:|---:|---|---:|
| 16–1,024 | 6 + 4 | -56.0 | 5 + 8 | -25.9 | odd × 81 | inactive |
| 2,048–32,768 | 6 + 4 | -84.8 | 4 + 3 | -16.1 | odd × 81 | 4 |
| 65,536–262,144 | 4 + 4 | -98.0 | 5 + 6 | -13.8 | odd × 81 | 4 |
| 524,288–1,048,511 | 6 + 4 | -59.9 | 4 + 3 | -16.0 | odd × 81 | 16 |

The table below counts selected sites. A mix entry gives warps per CTA / warps per barrier group. CTA means all warps synchronize together. A rank entry gives the warp counts of the score grid and following FP8 grid.

| Sampled prompt range | Joint reductions | Both handoffs local to one group | Mix widths × sites | Rank widths × sites |
|---|---:|---:|---|---|
| 16–1,024 | 81 | 81 | 32 / CTA × 41, 16 / 2 × 40 | 16 / 16 × 40 |
| 2,048–32,768 | 81 | 81 | 16 / CTA × 81 | 16 / 16 × 40 |
| 65,536–262,144 | 81 | 81 | 16 / CTA × 81 | 16 / 16 × 40 |
| 524,288–1,048,511 | 81 | 81 | 16 / CTA × 81 | 16 / 16 × 40 |

The candidate generator starts from the split instruction stream. For an eligible pair it can execute the normalization in each projection CTA and retain the value in shared memory. One CTA still publishes the normalized vector to other readers. Only groups whose complete read ranges stay inside their producer group can use a named barrier.

On the FP8 branch a warp can construct the rank key once, pass a word of activation per lane, or issue independent output tiles side by side. A pair of complementary tiles can apply the gate before publication. The scheduler varies where weights enter the pipeline and which threads or SMs issue the requests. The adapters still require supported operand shapes. CUDA assigns CTAs to SMs.

### Earlier factorization search

The [preceding search](../results/inst-qwen4-fuse-h100.json.gz) retimed **570 candidates in 34 rounds**. It promoted seven changes, including one after the restart. Each region stopped after three rounds without a confirmed gain, exchanged schedules across regions and stopped on the same test again. This is a bounded plateau. The last column is the median change in µs per token over the measured lengths in each region, on the same cache layout.

| Sampled prompt range | Rounds before + after restart | Promotions | Change in µs |
|---|---:|---:|---:|
| 16–1,024 | 6 + 3 | 2 | -82.8 |
| 2,048–32,768 | 4 + 3 | 1 | -80.3 |
| 65,536–262,144 | 5 + 3 | 2 | -82.7 |
| 524,288–1,048,511 | 4 + 6 | 2 | -90.4 |

The four regions all selected the following placements. They apply to supported warp instructions and operand layouts in this model. CUDA still places the CTAs on SMs.

* Split four independent terms between two warps for each of eight contributions, then rebuild the original ordered sum in shared memory. This replaced the previous load and compute teams in 81 projections.
* Change the lane mapping in 84 normalizations. A lane holds two adjacent BF16 positions and combines the same FP32 subtrees as the original scalar mapping.
* Split each of 40 projections by its readers. Place the two inputs of each gate in neighboring warps and compute the gate inside their CTA. The later consumer can now begin its independent branch before waiting for the routed data. Warps reconstruct rank locally while a single warp writes probabilities.
* Trigger ten output projections during the preceding value reductions. The compiler checks every outstanding writer before issuing independent loads and still waits before using the dependent values.

The [index-layout experiment](../results/inst-qwen4-columns-h100.json.gz) used one policy and changed only the physical positions of completed index columns. Reversing the five low column bits lets four lanes exchange one FP32 partial each after the local adds. It preserves the high-bit-first addition order, with two shuffle instructions per head in place of sixteen. The median change was +0.6 µs at 16, −6.6 µs at 131,072 and −25.8 µs at 1,048,511. The reversed layout won all nine paired trials at the last two points. Restore and conversion were outside timed decoding.

### Earlier replication and rank placement

The [first search](../results/inst-qwen4-replicas-h100.json.gz) opened new cuts and operand placements. The [second](../results/inst-qwen4-wave-h100.json.gz) also proposed edits using two sets of paired controls. Together they timed **1,494 candidates over 70 rounds** and promoted 12 changes, including one after a restart. Every region stopped after three rounds without a confirmed gain, then restarted with new choices and reached the same stopping condition. The counts include candidates retimed against different parents.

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

### Query lifetime and work per block

The [65,536–262,144](../results/inst-qwen4-trips-2-h100.json.gz) and [524,288–1,048,511](../results/inst-qwen4-trips-3-h100.json.gz) controls replayed each field of the last promotion on the same pre-exchange schedule. Each of 15 repeats shuffles four alternatives and measures 12 steps. The table shows median changes in µs per token. Negative changes save time. The interaction measures the additional effect of applying both changes together within each repeat.

| Prompt tokens | Keep query | Halve block count | Both | Interaction |
|---:|---:|---:|---:|---:|
| 65,536 | -1.4 | -3.5 | -6.9 | -1.3 |
| 131,072 | +1.1 | +1.7 | -10.6 | -12.9 |
| 262,144 | +4.3 | +7.6 | -7.3 | -19.4 |
| 524,288 | -1.6 | +11.2 | -10.2 | -19.0 |
| 786,432 | -2.7 | +18.5 | -9.1 | -24.8 |
| 1,048,511 | -0.5 | +26.3 | -6.1 | -31.7 |

At 262,144 tokens both individual changes cost time. Taking both saved 7.3 µs per token. At 65,536 tokens even the smaller grid can cover all 16,384 rows in one pass. The mode changes the placement of reads within a pass as well as their reuse between passes. A speedup at this length cannot be attributed to reuse across passes.

### Sharing rank work and overlapping the final reduction

Each of 25 alternatives per region ran eight decode steps with nine shuffled repeats at each sampled length. All reproduced every logit. The controls used four H100s, one for each region. The [short](../results/inst-qwen4-teams-0-h100.json.gz), [2,048–32,768](../results/inst-qwen4-teams-1-h100.json.gz), [65,536–262,144](../results/inst-qwen4-teams-2-h100.json.gz) and [long](../results/inst-qwen4-teams-3-h100.json.gz) trials use the respective parent placements.

The first change shares lookups and runs independent BF16 rows within each team. The second moves probability reads earlier and divides a sum among four warps. All entries are medians of paired differences in µs per token. The interaction subtracts both individual changes from the combined change within each repetition, before taking the median.

| Prompt tokens | Share and overlap | Read and fold | Both | Interaction |
|---:|---:|---:|---:|---:|
| 16 | -2.3 | +2.7 | -9.6 | -9.4 |
| 4,096 | +1.1 | +0.4 | -11.5 | -11.5 |
| 65,536 | +3.0 | +1.5 | -9.5 | -13.5 |
| 131,072 | +1.8 | +2.3 | -7.8 | -13.1 |
| 524,288 | -0.6 | -0.7 | -12.1 | -9.9 |
| 1,048,511 | -1.2 | -0.3 | -12.0 | -11.0 |

At 65,536 tokens both changes lost in isolation. Applying them together saved 9.5 µs. The interaction was favorable at every length. Screen these choices together when the same pure lookup is repeated by many warps and independent work can fill the wait for its result. Recheck the direct sum once the placement changes.

The next table uses the joint change as the reference except for the queues. The 513 jobs on the earlier grid comprise 512 independent tiles and one probability job. The capped controls loop over jobs with fixed strides. The queue controls use fixed assignments for one wave before taking tickets.

| Change | Relative to | 16 | 4,096 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| Wait until after the first sum to read probabilities | `joint` | +13.3 | +19.4 | +12.8 | +15.6 |
| Run side rows after issuing the selected weights | `joint` | +12.9 | +17.6 | +11.6 | +12.5 |
| Choose a lookup warp that also computes a side row | `joint` | +4.2 | +7.5 | +4.6 | +8.1 |
| Use one barrier for all 32 warps | `joint` | +12.2 | +14.7 | +13.3 | +12.8 |
| Keep both sums on the final 16 threads | `joint` | -2.8 | -4.2 | -2.6 | -2.0 |
| Remove the independent weight prefetch | `joint` | +14.2 | +15.9 | +14.9 | +13.7 |
| Remove the PDL handoff to the first FP8 grid | `joint` | +29.9 | +33.0 | +29.2 | +29.9 |
| Publish ranks via atomic arrivals upstream | `joint` | +115.4 | +116.9 | +114.6 | +116.2 |
| Cap static workers at 264 | `joint` | +74.5 | +77.6 | +78.0 | +78.7 |
| Use eight queues after a static wave of 264 | `link-static-264` | +10.7 | +9.8 | +7.8 | +9.1 |
| Cap static workers at 512 | `joint` | +104.8 | +106.6 | +106.1 | +107.3 |
| Use one queue after a static wave of 512 | `link-static-512` | -36.4 | -34.9 | -39.6 | -37.9 |

* **Connection.** At 1,048,511 tokens the single queue reduced the cost of the cap at 512 workers. Against the full direct grid it still added 68.8 µs. The eight-queue placement with 264 workers added 87.6 µs. The atomic arm replaces the local lookup with upstream rank publication and moves the independent rows back after weight issue. Its timing includes both changes.
* **Overlap.** The [near-limit traces](../results/inst-qwen4-teams-3-signals-h100.json.gz) showed 146.9 µs more summed overlap from atomic publication while latency rose 116.2 µs. A CTA-wide barrier added 11.4 µs of overlap and 12.8 µs of latency. The [other traces](../results/inst-qwen4-teams-1-signals-h100.json.gz) cover 2,048–32,768 tokens. Use measured latency for the decision and overlap to investigate the mechanism.

### Static and runtime dispatch

The search used 188 matched full-decoder comparisons. Each arm reproduced every logit over eight consecutive decode steps. The values are medians of nine paired differences in µs/token. Negative values are faster. Each region ran on its own H100. All arms in a given comparison ran on the same GPU. The joint arm changes both generated launch coverage and binding. The site experiments separate those effects.

* The [short controls](../results/inst-qwen4-bind-0-h100.json.gz) omit inactive selection. At 16 tokens, compiling every eligible launch cost 30.2 µs. The [short site tests](../results/inst-qwen4-place-0-h100.json.gz) found 26.1 µs of overhead just from replacing 30 gated normalization launches. Binding their flags saved 3.0 µs relative to that replacement.
* The [middle controls](../results/inst-qwen4-bind-2-h100.json.gz) at 65,536 through 262,144 found that compiling the selection threshold and dispatch bits saved 20.0–23.1 µs. Binding the score grids too had a smaller effect. This control prices the whole generated plan against the original, including any change to launch code.

[Local selection trials](../results/inst-qwen4-bind-1-h100.json.gz) and [overlap traces](../results/inst-qwen4-bind-1-signals-h100.json.gz) cover a region that can cross the direct dispatch threshold inside a replay.

| Change | Relative to | 2,048 | 4,096 | 8,192 | 16,384 | 32,768 |
|---|---|---:|---:|---:|---:|---:|
| Wrap selection without folding constants | `incumbent` | +0.6 | +1.9 | +2.6 | +2.8 | +3.6 |
| Bind the local tile limit | `incumbent` | +2.4 | +0.3 | +2.7 | -0.5 | -0.7 |
| Bind dispatch bits | `incumbent` | -3.8 | -4.2 | +1.2 | -0.8 | -13.3 |
| Bind all three selection scalars | `incumbent` | -3.1 | -5.3 | -1.2 | -0.7 | -13.8 |
| Bind score and selection scalars | `incumbent` | -4.6 | -5.0 | -0.4 | -0.5 | -12.6 |
| Bind other eligible launches | `incumbent` | +29.9 | +29.3 | +30.8 | +29.7 | +29.7 |
| Bind all eligible launches | `incumbent` | +24.1 | +24.6 | +28.0 | +29.1 | +15.5 |

[Long selection trials](../results/inst-qwen4-bind-3-h100.json.gz) and [traces](../results/inst-qwen4-bind-3-signals-h100.json.gz) include the same PDL, publication and queue alternatives applied after joint binding.

| Change | Relative to | 524,288 | 786,432 | 1,048,511 |
|---|---|---:|---:|---:|
| Wrap selection without folding constants | `incumbent` | +0.3 | -1.9 | +2.3 |
| Bind the local tile limit | `incumbent` | -25.0 | -25.7 | -22.8 |
| Bind dispatch bits | `incumbent` | -22.3 | -24.7 | -24.0 |
| Bind all three selection scalars | `incumbent` | -24.9 | -24.3 | -23.9 |
| Bind score and selection scalars | `incumbent` | -22.5 | -23.5 | -24.0 |
| Bind other eligible launches | `incumbent` | +31.1 | +30.9 | +30.0 |
| Bind all eligible launches | `incumbent` | +7.2 | +4.0 | +8.1 |
| Remove the PDL handoff | `joint` | +29.1 | +28.3 | +27.3 |
| Publish ranks with atomic arrivals | `joint` | +101.8 | +105.5 | +101.0 |
| Limit the cyclic grid to 264 workers | `joint` | +62.0 | +62.3 | +62.3 |
| Use eight queues after one wave | `link-static-264` | +15.0 | +15.0 | +15.3 |
| Limit the cyclic grid to 512 workers | `joint` | +88.8 | +90.5 | +91.1 |
| Use one queue after one wave | `link-static-512` | -22.5 | -23.4 | -23.3 |

* **Resource use.** At the longest length, each selection CTA uses 512 threads. The runtime wrapper used 72 registers per thread and 33,380 shared bytes per CTA. Compiling the local tile limit reduced these to 40 and 16,932, raising maximum resident CTAs per SM from one to three. Binding only control bits kept the limit at one CTA and saved a similar amount of time. Both grids have 128 blocks on 132 SMs.
* **Overlap.** The joint arm added 60.8 µs of summed overlap and cost 8.1 µs per token at maximum context. Removing its PDL edge cost a further 27.3 µs. The alternative that publishes ranks with atomic arrivals cost 101.0 µs. These are changes to dependency handling and work assignment.
* **Runtime work.** At the same length, one ticket queue after a 512-worker offline wave saved 23.3 µs relative to the capped cyclic grid. The cap cost 91.1 µs. With 264 workers the eight queues cost an additional 15.3 µs. Paired directly against uncapped dispatch, the one-queue and eight-queue plans cost 66.0 and 76.8 µs respectively. Use `flow_report --relative-to joint` to recompute these contrasts from the same trials.

[Individual launch groups](../results/inst-qwen4-place-3-h100.json.gz) vary only the sites under test. The flags row compares against the generated runtime version. Every other row uses the incoming plan.

| Change | Relative to | 524,288 | 786,432 | 1,048,511 |
|---|---|---:|---:|---:|
| Move gated normalization to generated launches | `incumbent` | +24.8 | +22.6 | +22.4 |
| Bind its flags | `pc32-runtime` | -4.8 | -2.7 | -2.0 |
| Bind all scalars in the four-way mix | `incumbent` | +6.2 | +5.9 | +7.6 |
| Bind all scalars in the vocabulary projection | `incumbent` | +4.0 | +4.1 | +5.0 |
| Bind all scalars in 30 input projections | `incumbent` | -2.1 | -1.9 | -1.9 |
| Bind all scalars in ten attention score grids | `incumbent` | -2.9 | -2.4 | -2.4 |

### Cutoff selection and worker costs

The [22 local controls](../results/inst-qwen4-direct-h100.json.gz) start from the preceding 2,048–32,768 region. The [21 publication controls](../results/inst-qwen4-published-h100.json.gz) start from its longest region. Each value is the median of nine paired differences in µs per token over eight consecutive decode steps. Each variant reproduced its parent's logits. The two tables use different parents.

| Change | Relative to | 2,048 | 4,096 | 8,192 | 16,384 | 32,768 |
|---|---|---:|---:|---:|---:|---:|
| Narrow the high bits locally | `incumbent` | -13.7 | -16.0 | -11.1 | -13.0 | -5.7 |
| One warp scans two stripes | `incumbent` | +0.7 | +0.6 | +1.3 | +0.3 | +0.4 |
| Use one warp after narrowing | `prefix` | +0.1 | -0.2 | +0.0 | -1.1 | -0.4 |
| Narrow with eight tiles per CTA | `tiles-8` | -13.6 | -14.4 | -11.5 | -13.5 | -3.9 |
| Eight tiles per CTA and 132 score CTAs | `prefix-warp` | -0.5 | +1.2 | +0.9 | +8.0 | +16.0 |
| Remove the PDL handoff | `combined` | +30.1 | +30.5 | +29.6 | +32.4 | +31.7 |
| Publish ranks with atomic arrivals | `combined` | +108.1 | +106.6 | +108.9 | +109.2 | +109.2 |
| Limit the cyclic grid to 264 workers | `combined` | +76.7 | +76.9 | +77.0 | +78.2 | +79.8 |
| Use eight queues after one wave | `link-static-264` | +6.5 | +5.9 | +5.9 | +6.0 | +5.6 |
| Limit the cyclic grid to 512 workers | `combined` | +107.6 | +108.9 | +108.4 | +109.6 | +108.3 |
| Use one queue after one wave | `link-static-512` | -39.8 | -41.0 | -40.4 | -41.4 | -40.8 |

The local `combined` arm narrows the threshold, assigns a warp to the short scan and reduces the grid to 132 score CTAs with eight tiles per selection CTA. It saved 14.1 µs relative to the original plan at 2,048 and cost 7.8 µs at 32,768. The [local traces](../results/inst-qwen4-direct-signals-h100.json.gz) show why the instrumented span cannot replace a shuffled timing. At 4,096, narrowing the cutoff shortened the traced span by 27.0 µs while the paired timing saved 16.0 µs.

| Change | Relative to | 65,536 | 131,072 | 524,288 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| Reuse prefix barriers at four tiles per CTA | `incumbent` | +2.9 | -0.0 | -0.2 | -1.8 |
| One warp writes ballot offsets | `incumbent` | +5.9 | +2.5 | +1.5 | +4.2 |
| Add barrier reuse to that warp assignment | `vote` | -1.3 | -0.5 | -3.3 | -2.6 |
| Reuse barriers at two tiles per CTA | `tiles-2` | +3.2 | +2.9 | +2.4 | +2.5 |
| One warp writes offsets at two tiles per CTA | `tiles-2-reuse` | -3.7 | -3.5 | +0.1 | -6.8 |
| Remove the PDL handoff | `combined` | +31.4 | +31.5 | +32.5 | +29.2 |
| Publish ranks with atomic arrivals | `combined` | +111.6 | +111.4 | +111.3 | +108.2 |
| Limit the cyclic grid to 264 workers | `combined` | +76.2 | +77.8 | +77.5 | +76.6 |
| Use eight queues after one wave | `link-static-264` | +6.2 | +6.8 | +4.9 | +6.2 |
| Limit the cyclic grid to 512 workers | `combined` | +109.6 | +110.6 | +112.3 | +108.5 |
| Use one queue after one wave | `link-static-512` | -41.4 | -42.9 | -41.6 | -42.6 |

The publication `combined` arm reuses the prefix scan barriers and puts the ballot offsets on a single warp. At maximum length it cost 1.3 µs relative to the original assignment. Reducing mask work to two tiles per CTA changed the incremental benefit of that warp from a loss in the four-tile control to a saving of 6.8 µs on the two-tile plan with reuse. The [long traces](../results/inst-qwen4-published-signals-h100.json.gz) show 21.7 µs more overlap when a queue claimed the final job under a 512-worker cap. That queue saved 42.6 µs over the cap. A direct paired comparison against the uncapped plan still measured 68.0 µs extra.

### Recheck the promoted combinations

The compiler grouped identical field changes across sites. For each group it tested the change on its own and removed it from the first promotion. This costs two trials per group plus the full plan. The first three columns give paired median changes against the starting plan. The last three give the cost of adding that change to the otherwise complete plan. Negative values are faster. All entries are µs per token. The tables show selected groups.

The [short replay](../results/inst-qwen4-marginals-0-h100.json.gz) used 13 repeats of 16 steps. The combination of streaming reads at the projection and the first expert grid saved 2.1, 2.5 and 2.2 µs at 16, 256 and 1,024. The reduction was smaller than the search's 0.15% promotion threshold in this independent run.

The [65K–262K replay](../results/inst-qwen4-marginals-2-h100.json.gz) measured 29 arms with nine repeats of eight steps. Its 14 changes would otherwise require 16,383 nonempty subsets. The complete transfer saved 3.9, 3.9 and 7.6 µs.

| Change | Alone 65,536 | Alone 131,072 | Alone 262,144 | Added last 65,536 | Added last 131,072 | Added last 262,144 |
|---|---:|---:|---:|---:|---:|---:|
| Stream compressed keys | -0.4 | +5.1 | +15.4 | +0.3 | -2.5 | -1.9 |
| Two rows per lane group | -3.5 | -2.0 | +0.5 | -0.5 | +1.3 | -3.6 |
| 528 blocks for score reads | +0.8 | +0.8 | +2.0 | +0.1 | +1.4 | -6.1 |
| One selection tile per block | +1.5 | +1.7 | +1.7 | +3.2 | +1.4 | +2.9 |
| Reuse the scan barriers | +1.0 | 0.0 | -0.8 | -0.5 | -0.3 | +0.6 |
| Five warps for 12,352-row inputs | +0.9 | +2.5 | +3.7 | +1.3 | -0.3 | +2.2 |

At 262,144, streaming keys alone cost 15.4 µs but saved 1.9 µs when added last. None of the omissions or individual edits met the confirmation criterion against the complete plan. The fastest omission by geometric mean removed the change to selection tiles and saved 0.11%.

The [longest replay](../results/inst-qwen4-marginals-3-h100.json.gz) used 13 repeats of 16 steps. The complete transfer saved 3.7, 3.7 and 6.1 µs.

| Change | Alone 524,288 | Alone 786,432 | Alone 1,048,511 | Added last 524,288 | Added last 786,432 | Added last 1,048,511 |
|---|---:|---:|---:|---:|---:|---:|
| Stream packed inputs | +1.0 | -0.2 | -0.5 | +0.2 | -0.4 | -1.1 |
| One warp writes ballot offsets | -3.2 | -2.9 | -4.5 | -3.5 | -2.6 | -4.0 |
| Reuse the scan barriers | +0.7 | +1.1 | -0.8 | +0.6 | +1.1 | +0.2 |

The one-warp scan alone regressed at maximum length in the publication controls and won in the independent 16-step test. The controls used another H100 and a shorter sequence. Removing it in the latter test cost 4.0 µs. Treat these small changes as input- and run-dependent. The wall-time comparison above uses the same device as the recorded vLLM reference.

### When to signal the next grid

These [45 controls](../results/inst-qwen4-timing-h100.json.gz) use the same longest-region parent at every length to isolate the cost of each change. Values are median paired differences in **µs per token**, over nine repeats of eight steps. Each arm matched the parent's logits. Short prompts in this table still run the indexed graph. Deployed short requests skip selection.

| Change | Relative to | 16 | 2,048 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| Signal after independent expert reads | `incumbent` | -1.8 | -2.9 | -1.5 | -2.9 |
| Signal after the expert CTA barrier | `incumbent` | +64.1 | +61.6 | +62.7 | +63.7 |
| Signal after the joint dot product | `incumbent` | +161.9 | +163.8 | +163.6 | +165.2 |
| Signal after the local fold | `incumbent` | +94.8 | +91.4 | +92.7 | +94.4 |
| Signal before reading packed weights | `incumbent` | +0.1 | +0.3 | +2.1 | +2.0 |
| Complete the next reduction on one CTA | `split-1` | +1.3 | +2.2 | +0.6 | +1.7 |
| Continue on the last of two CTAs | `split-2` | +13.1 | +13.5 | +12.6 | +12.8 |
| Continue on the last of four CTAs | `split-4` | +37.1 | +36.5 | +40.0 | +38.3 |
| Read four CTAs through distributed shared memory | `split-4` | +79.7 | +80.4 | +81.0 | +80.1 |
| Issue independent reads before producing the tile | `cluster-4` | -12.3 | -10.8 | -12.0 | -12.5 |
| Read eight CTAs through distributed shared memory | `split-8` | +61.3 | +61.9 | +62.2 | +61.4 |
| Double the ordered segment to 128 terms | `incumbent` | +6.1 | -5.1 | -4.0 | -2.6 |
| Pass the accumulator with block atomics | `carry-long` | +7.7 | +34.7 | +33.8 | +33.8 |
| Keep packed query fragments across rows | `incumbent` | +2.4 | +1.4 | +2.5 | +12.9 |
| Hold the query and stream the keys | `incumbent` | +1.0 | -0.3 | +2.1 | -1.1 |
| Remove the PDL connection | `combined` | +31.6 | +27.9 | +31.2 | +29.5 |
| Publish rank with atomic arrival | `combined` | +106.3 | +106.7 | +107.4 | +105.5 |
| Limit to 264 cyclic workers | `combined` | +74.9 | +74.8 | +75.3 | +75.7 |
| Give remaining jobs to eight queues | `link-static-264` | +8.6 | +7.5 | +9.2 | +9.0 |
| Limit to 512 cyclic workers | `combined` | +108.5 | +107.2 | +107.8 | +108.1 |
| Give the last job to one queue | `link-static-512` | -37.3 | -37.4 | -36.5 | -38.9 |

* **PDL.** The [interval traces](../results/inst-qwen4-timing-signals-h100.json.gz) at maximum length show 39.0 µs less summed overlap after moving the expert trigger past the first independent reads. This saved 2.9 µs per token. Waiting until after the CTA barrier cost 63.7 µs. Moving the trigger in the joint projection past its dot product cost 165.2 µs. Keep early triggers available wherever a consumer can use spare bandwidth.
* **Local work versus arrivals.** The compiler moved a third operation into the same grid as a replicated input calculation and a state update. Each split control gives the same 128-row tile to the stated number of 16-warp CTAs, followed by a separate grid. The four-CTA cluster increased measured overlap by 115.0 µs and cost 80.1 µs per token. Early independent reads recovered 12.5 µs on four CTAs but cost 92.5 µs on eight. The last-arrival option pays for global publication and the tail on the final CTA. For the ordered fold, changing only the local handoff from named barriers to block atomics cost 33.8 µs.
* **Runtime assignment.** `combined` moves the expert trigger, doubles segment length and holds the query with streaming reads. Its routed grid has 512 column tiles and one probability job. After a static wave at 512 workers, a queue reduced the tail cost by 38.9 µs. The cap alone cost 108.1 µs. A direct paired comparison with uncapped assignment showed a 69.4 µs penalty for the queued grid. At 264 workers, eight queues added 9.0 µs over cyclic assignment. Measure the terminal claims and worker count along with the queue.

### Can a slower edit be useful in a combined placement?

The joint search transferred changes at six groups of sites to the longest region. The [factorial experiment](../results/inst-qwen4-joint-costs-h100.json.gz) measured all 63 nonempty subsets and the original parent on a separate H100. Each arm matched all logits over eight steps at each prefix. The first three columns compare an edit alone to the original parent. The last three compare all six changes with the same plan minus that edit. Values are paired medians in µs per token. Negative values are faster.

| Change | Alone 524K | Alone 786K | Alone 1,048,511 | Added last 524K | Added last 786K | Added last 1,048,511 |
|---|---:|---:|---:|---:|---:|---:|
| Register ceiling on a four-input fold | +0.84 | -0.07 | -0.38 | -1.23 | -2.72 | -0.03 |
| Packed weight reads | +6.35 | +6.54 | +4.77 | -3.60 | -3.73 | -1.39 |
| Order of independent jobs | +0.60 | +0.61 | -0.62 | -1.80 | -2.37 | -0.80 |
| First expert weight reads | -3.27 | -3.30 | -5.02 | -13.85 | -14.40 | -12.24 |
| Register ceiling on retained values | +0.95 | +1.12 | +0.13 | -1.00 | -1.16 | +2.28 |
| Register limits on vector work | +1.08 | +1.38 | +0.50 | -3.55 | -4.04 | -2.01 |

At 524,288 tokens, the packed weight read change cost 6.35 µs in isolation and saved 3.6 µs when added last. Changing the first expert reads saved 3.3 µs alone and 13.8 µs when added last. The complete transfer saved 7.7, 7.6 and 7.1 µs at the three lengths. No smaller subset passed the search's confirmation rule against the full transfer. Dropping the retained-value edit saved 2.3 µs at the limit but lost about 1 µs at each of the two other lengths. Keep whole combinations in contention even when the isolated edit lost.

### Where to accumulate counts and when to use a queue

The [96 controls](../results/inst-qwen4-waves-h100.json.gz) hold the previous longest-region assignment fixed except for the stated edits. They use the same causal prefix at each length. Positive numbers are **extra µs per token**, measured as the median of nine paired differences over eight steps. The 16-token sample here uses a long-context graph to control for all other edits. The deployed short-context graph omits these launches.

| Change | Relative to | 16 | 2,048 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| Raise the ceiling to 64 at the group containing instruction 48 | `incumbent` | -14.9 | -13.3 | -13.7 | -13.1 |
| Spend the available registers at instruction 3 | `incumbent` | +59.2 | +59.4 | +61.8 | +59.3 |
| Apply every estimated register adjustment | `incumbent` | +42.7 | +51.3 | +53.5 | +49.7 |
| Accumulate counts inside each of 4,224 score CTAs | `incumbent` | -9.4 | -7.1 | +1.3 | +25.8 |
| 396 CTAs × 256 threads with a separate counter grid | `incumbent` | -21.6 | -15.7 | -10.1 | +9.0 |
| Same 396 CTAs directly increment global bins | `split` | -10.7 | -10.4 | +85.3 | +810.8 |
| 396 CTAs × 256 threads with private bins | `incumbent` | -33.6 | -24.3 | -15.8 | -9.2 |
| 528 CTAs × 256 threads with private bins | `incumbent` | -32.1 | -22.2 | -17.9 | -9.5 |
| One warp scans both stripes, four tiles per CTA | `incumbent` | -1.9 | +0.6 | -0.0 | -2.5 |
| One warp scans both stripes, eight tiles per CTA | `pairs-b8` | -0.4 | +1.3 | +0.1 | +0.6 |
| Remove the programmatic handoff | `joined` | +23.7 | +22.7 | +23.3 | +23.4 |
| Publish rank with atomic arrival | `joined` | +103.7 | +103.6 | +103.3 | +102.0 |
| Limit to 264 cyclic workers | `joined` | +82.5 | +82.1 | +81.6 | +83.4 |
| Add eight queues after one static wave | `static-264` | +6.5 | +7.8 | +6.5 | +7.9 |
| Limit to 512 cyclic workers | `joined` | +108.6 | +108.9 | +109.8 | +109.1 |
| Add one queue after one static wave | `static-512` | -45.4 | -47.9 | -45.6 | -45.5 |

* **Register pressure.** The 40 launches starting with instruction 48 use 256 blocks of 512 threads. At 32 registers per thread, four blocks can reside on each SM. At a requested ceiling of 64 the compiler used 38 and three blocks could reside. Two would have sufficed to fit 256 blocks on 132 SMs in one wave. This allowed more live operands without a predicted extra wave. The blanket change regressed. At instruction 3 the same wave estimate allowed the number of resident blocks to drop from two to one. Full-graph timing caught the additional cost.
* **Communication.** For 396 CTAs of the same width at maximum length, local accumulation saved about 18 µs compared with the separate grid. Direct global atomics cost over 800 µs more than the separate grid. At 4,224 CTAs, paying for each local histogram and its publication was slower than the original separate grid.
* **Scheduling.** `joined` uses private counts on 396 CTAs, all proposed register changes and an eight-tile scan. On this same parent removing the programmatic handoff cost 23.4 µs at the limit. The [interval traces](../results/inst-qwen4-waves-signals-h100.json.gz) show that publishing ranks increased summed overlap by 147.5 µs while **adding** 102.0 µs to decode. The 512-worker cap alone added 109.1 µs. With one static wave, a queue helped distribute the one remaining job and saved 45.5 µs relative to that cap. Directly pairing the queue with the uncapped grid showed the queue still cost 61.7 µs more. At 264 workers, eight queues added 7.9 µs over cyclic assignment. The queue comparison includes the changed loop, register pressure and terminal claims.

### When an earlier read helps

The [47 read controls](../results/inst-qwen4-reads-h100.json.gz) start from the last region before the first search's restart. Timing uses the same procedure. The joint parent requests no new L1 allocation on eligible weights and streams current keys.

| Change | Relative to | 16 | 2,048 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| Stream packed weights in two-warp CTAs | `incumbent` | -6.7 | -5.1 | -7.0 | -6.2 |
| Stream packed weights in 16-warp CTAs | `incumbent` | +4.1 | +5.8 | +4.3 | +4.1 |
| Stream the earlier expert weights | `incumbent` | -4.5 | -2.8 | -5.5 | -6.1 |
| Stream the later expert weights | `incumbent` | -1.4 | -2.7 | -2.5 | -1.8 |
| Stream all eligible weight reads | `incumbent` | -5.3 | -1.3 | -2.9 | -3.3 |
| Request no new L1 allocation for those weights | `incumbent` | -4.7 | -2.4 | +0.1 | -1.8 |
| Stream current keys | `incumbent` | -0.4 | +1.0 | -0.4 | -11.1 |
| Hint the first key of the next iteration | `incumbent` | -1.1 | +1.3 | +0.9 | +14.7 |
| Stream current keys and issue the hint | `incumbent` | -0.8 | +2.7 | +3.6 | +6.4 |
| Stream keys with 192 threads | `t192-b528` | +0.4 | -0.3 | -0.5 | -5.9 |
| Remove the handoff after changing reads | `joint-no_allocate` | +32.1 | +33.9 | +32.6 | +34.0 |
| Publish ranks after changing reads | `joint-no_allocate` | +99.5 | +102.2 | +99.9 | +100.3 |
| Limit the changed plan to 512 workers | `joint-no_allocate` | +109.3 | +110.7 | +110.2 | +109.4 |
| Use a queue for the remaining job | `link-static-512` | -42.0 | -41.1 | -45.3 | -44.6 |

Streaming a large, single-use input can help other warps retain their data. In the maximum-length measurement, streaming keys saved 11.1 µs but adding the earlier L2 request erased the gain. The same choice on different packed weight streams had opposite effects. A weight policy should be selected at the read port. The [second trace set](../results/inst-qwen4-reads-signals-h100.json.gz) again shows why reducing queue tail time is insufficient on its own. Compared directly with the uncapped assignment, the 512-worker queue still added 65.9 µs. All comparisons use the original samples because the medians of intermediate differences need not add up.

### When to move data and change ownership

The [42 controlled changes](../results/inst-qwen4-movement-h100.json.gz) use the preceding longest-region policy at all four lengths. Each trial replays eight decode positions. Each number is a median of nine paired differences in µs per token against the named control. All logits matched. The benchmarks use the same H100 for each paired comparison. The optimizer retests promising combinations under each region's actual schedule.

| Change | Relative to | 16 | 2,048 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| Hint the packed weights before a shared barrier | `incumbent` | -24.4 | -24.8 | -22.6 | -25.8 |
| Move the same requests to entry | `before-sync` | +23.3 | +24.9 | +24.8 | +23.4 |
| Move them just after dependency acquire | `before-sync` | +26.9 | +27.6 | +28.0 | +26.0 |
| Move them to exit | `before-sync` | +29.7 | +31.2 | +28.4 | +29.9 |
| Increase coverage from 4 to 12 MiB | `before-sync` | +69.3 | +71.6 | +71.3 | +71.7 |
| One issuing warp per CTA | `before-sync` | +5.2 | +7.5 | +7.2 | +8.5 |
| Hint the original BF16 allocation | `before-sync` | +29.5 | +29.5 | +28.5 | +29.9 |
| Four channel writers across both contributors | `incumbent` | -0.3 | +0.0 | +0.1 | -0.7 |
| Adjacent lanes update the four channels of one row | `writers` | -10.3 | -13.1 | -10.2 | -11.2 |
| Add the four writers to prefetch | `before-sync` | +3.5 | +3.5 | +1.7 | +4.3 |
| Eight lanes per key, two keys per subgroup | `incumbent` | +2.7 | +0.0 | +4.5 | -6.1 |
| Compact four tiles per CTA | `incumbent` | -0.6 | -95.2 | -43.1 | -26.6 |
| Add both index changes | `joint` | -0.2 | -97.3 | -42.2 | -34.2 |
| Remove the programmable handoff | `combined` | +27.9 | +29.5 | +26.9 | +31.1 |
| Publish rank by atomic arrival | `combined` | +137.5 | +139.9 | +138.3 | +139.1 |
| Limit to 264 cyclic workers | `combined` | +193.2 | +197.6 | +195.2 | +197.4 |
| One dynamic queue | `cyclic` | +159.4 | +159.5 | +158.3 | +156.5 |
| Eight queues after one static wave | `cyclic` | +16.8 | +14.1 | +14.3 | +13.5 |

The first change places 8 KiB requests immediately before a shared barrier in 30 recurrent updates. The requests target the following consumer's physical packet. The grid also has a choice of warp range and issue time. Giving each output channel its own writer only helped consistently after changing the mapping to adjacent lanes. The index changes have little work at the short point. A 2,048-token prompt crosses into sparse selection during the timed steps.

The final five comparisons cover 40 routed projections. Compare the cyclic grid against full dispatch before adding the ticket cost. The last row changes both queue count and the static prefix. None of these dynamic choices recovered the cost of limiting this regular grid. In the [interval traces](../results/inst-qwen4-movement-signals-h100.json.gz) at the longest point, the earlier prefetch gave -89 µs of overlap and -25.8 µs per token. Removing the programmable handoff gave -299 µs of overlap and +31.1 µs per token. The direction of the overlap change alone would not predict both outcomes.

### Register budget at fixed geometry

The [98 register trials](../results/inst-qwen4-registers-h100.json.gz) use the longest-region winner from the first plateau of the movement search. Rows give the first instruction address and requested ceiling, the number of affected launches, the compiled resources per thread and the maximum resident CTAs per SM. Latencies are paired changes in µs per token against that placement without the new limit. A ceiling can change register allocation in either direction.

| Arm | Sites | Registers | Local bytes | CTAs per SM | 16 | 1,048,511 |
|---|---:|---:|---:|---:|---:|---:|
| `pc18-r40` | 30 | 52 → 40 | 0 → 64 | 18 → 24 | +241.4 | +240.4 |
| `pc18-r64` | 30 | 52 → 63 | 0 → 0 | 18 → 16 | -13.0 | -12.6 |
| `pc34-r72` | 40 | 60 → 72 | 0 → 0 | 2 → 1 | +79.2 | +72.8 |
| `pc54-r72` | 40 | 52 → 72 | 0 → 0 | 2 → 1 | -25.5 | -26.0 |
| `pc54-r96` | 40 | 52 → 89 | 0 → 0 | 2 → 1 | -29.0 | -28.6 |
| `pc64-r64` | 40 | 36 → 49 | 0 → 0 | 3 → 2 | -18.0 | -16.4 |
| `pc3496-r72` | 1 | 54 → 72 | 0 → 0 | 4 → 3 | +4.1 | +1.7 |

At the same two-to-one residency change, the output projection at PC 34 slowed down and the rank projection at PC 54 sped up. PC 64 shares a placement with PC 54 and has its own limit. The [register traces](../results/inst-qwen4-registers-signals-h100.json.gz) also show why the optimizer retimes whole graphs. At the longest prefix applying the low ceilings in `group-6` gave +1074 µs of overlap and +742.5 µs per token.

### How much does the queue itself cost?

The [follow-up experiment](../results/inst-qwen4-queue-costs-h100.json.gz) fixes the launch budgets from the longest region before the second restart. Each of the 40 participating sites has 512 output tiles and one probability job. The table reports median paired changes in µs per decode token at 1,048,511 prompt tokens. All 42 changes produced identical logits on eight positions at all four lengths.

The cap column compares cyclic workers with full dispatch. The next three columns compare a runtime loop with the cyclic grid at the same worker count. The first takes tickets immediately. The second assigns one job per worker ahead of time. The third assigns all jobs offline and retains the terminal claim. The last column directly pairs the one-wave plan with full dispatch. Differences include changes to generated instructions and resource use.

| Workers | Queues | Cap | All dynamic | One offline wave | All offline plus terminal claim | One offline wave vs full dispatch |
|---:|---:|---:|---:|---:|---:|---:|
| 132 | 1 | +296.4 | +70.1 | -7.6 | +24.7 | +289.8 |
| 132 | 8 | +296.4 | +83.4 | -6.0 | +27.7 | +289.9 |
| 132 | 32 | +296.4 | +80.8 | +0.1 | +28.8 | +296.4 |
| 264 | 1 | +88.3 | +53.0 | +4.3 | +28.4 | +93.2 |
| 264 | 8 | +88.3 | +48.4 | -1.0 | +29.0 | +88.2 |
| 264 | 32 | +88.3 | +48.6 | +5.3 | +28.3 | +94.5 |
| 396 | 1 | +100.0 | +77.9 | -6.7 | +42.6 | +92.8 |
| 396 | 8 | +100.0 | +76.6 | -14.3 | +45.8 | +85.2 |
| 396 | 32 | +100.0 | +73.9 | -15.2 | +46.4 | +84.5 |
| 512 | 1 | +119.9 | +72.1 | -47.3 | +52.3 | +72.5 |
| 512 | 8 | +119.9 | +72.4 | -45.0 | +56.8 | +72.8 |
| 512 | 32 | +119.9 | +72.9 | -42.9 | +58.9 | +77.5 |

At 264 workers and eight queues, assigning the first wave offline saved 48.9 µs. With that wave fixed, moving from one queue to eight saved 5.3 µs. The fastest queued alternative across all four samples left only the probability job dynamic. It still cost 72.5 µs more than the direct grid here. Removing PDL cost 25.1 µs and atomic rank publication cost 103.1 µs. See the [separate traces](../results/inst-qwen4-queue-costs-signals-h100.json.gz).

### Local edges, rank publication and queue costs

The [42 controls](../results/inst-qwen4-tiles-h100.json.gz) compare eight decode steps over nine paired samples. Entries give **median change in µs per token**. Negative values are faster. Each row names its control. All arms matched every logit. For these experiments the indexed schedule for the longest region runs at every length. Its short-context time differs from the individually tuned schedule.

| Change | Relative to | 16 | 2,048 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| Local reduction and two named handoffs (`joint`) | `incumbent` | -30.2 | -32.6 | -30.6 | -30.4 |
| Both barriers span the CTA | `joint` | +10.9 | +12.2 | +10.1 | +8.8 |
| Only the reduction uses a named barrier | `joint` | +5.3 | +6.1 | +4.0 | +4.6 |
| Only the operand handoff uses one | `joint` | +13.0 | +13.9 | +14.6 | +13.0 |
| Per-lane activation, rank keys, hint and PDL (`columns`) | `incumbent` | -32.1 | -31.5 | -31.2 | -29.1 |
| Add the local reduction (`combined`) | `columns` | +0.6 | +1.0 | +0.2 | -1.9 |
| Remove the side weight hint | `columns` | +5.5 | +10.1 | +7.0 | +4.9 |
| Remove PDL at the key handoff | `columns` | +25.4 | +26.6 | +26.0 | +21.2 |
| Publish selected IDs via global last arrival | `columns` | +111.6 | +112.3 | +112.8 | +112.8 |
| Recompute rank on every warp | `columns` | +12.9 | +13.2 | +12.4 | +13.0 |
| Rebuild sortable keys from BF16 | `columns` | +14.9 | +15.1 | +14.1 | +12.9 |
| Replicate all activation words | `columns` | +9.9 | +9.0 | +7.6 | +8.3 |
| Two independent MMA tiles (`two`) | `columns` | +48.2 | +50.9 | +49.1 | +45.4 |
| Apply the gate before publication | `two` | -9.2 | -10.0 | -9.9 | -8.0 |
| Cap at 264 cyclic workers (`cyclic`) | `columns` | +187.1 | +191.6 | +189.9 | +186.9 |
| One queue | `cyclic` | +167.0 | +161.7 | +166.1 | +165.6 |
| Eight queues | `cyclic` | +94.7 | +92.7 | +92.3 | +91.9 |
| Eight queues after one static wave | `cyclic` | +24.1 | +21.2 | +22.6 | +22.9 |
| Warp prefix and one mask column | `incumbent` | +0.8 | -91.7 | -17.7 | -23.3 |
| Warp prefix and four mask columns | `incumbent` | -1.2 | -72.2 | -40.0 | -24.1 |
| Warp prefix and sixteen mask columns | `incumbent` | -5.0 | -7.7 | -17.4 | -22.5 |
| Also change the scan to four mask columns | `combined` | +0.5 | -73.3 | -39.7 | -24.2 |

Local reduction and the new rank layout each saved about 30 µs in isolation. Their combination barely improved on the rank layout alone. Capping the worker pool was already costly before adding any tickets. One static wave reduced the additional queue cost. The atomic control publishes IDs and probabilities globally, while the local version can recover rank independently of the probability writer. The difference includes both work placement and synchronization.

The one-column layout concentrates the active ballots into fewer words per reader at short lengths. All three layouts use the full width at the context limit. Every warp reads only the totals of preceding warps. At 16 tokens selection is inactive, so those small differences indicate timing scatter.

### Prefetching across the reduction boundary

The [30 follow-up controls](../results/inst-qwen4-issuers-h100.json.gz) start at the first tile plateau. They use the same sample counts on a second H100. Each request is 16 KiB unless noted. The physical route uses the executing SM ID to select a stripe. Odd and even routes gate the issuing CTA by SM parity. They can leave stripes unfetched. These are performance hints and every mandatory load remains.

| Change | Relative to | 16 | 2,048 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| Halve the CTA to 16 warps (`half-grid`) | `incumbent` | -8.5 | -7.8 | -9.3 | -9.4 |
| One barrier per pair of warps (`pair-sync`) | `half-grid` | +4.9 | +3.6 | +5.0 | +3.7 |
| Transpose the two row axes (`lane-order`) | `pair-sync` | +1.0 | +2.4 | +1.5 | +1.9 |
| Odd-numbered SMs (`odd`) | `lane-order` | -15.0 | -14.2 | -12.1 | -15.1 |
| Even-numbered SMs | `lane-order` | -13.7 | -10.8 | -12.4 | -13.0 |
| Index requests by physical SM | `lane-order` | -12.6 | -12.6 | -12.0 | -12.4 |
| One request per CTA (`cta`) | `lane-order` | +17.9 | +18.2 | +18.1 | +18.9 |
| Reduce each request to 8 KiB | `cta` | -19.8 | -22.0 | -21.5 | -21.5 |
| Issue in increasing stripe order | `odd` | +2.1 | +2.1 | +1.7 | +2.4 |
| Hint the original weight backing a packed consumer | `odd` | +10.9 | +10.7 | +10.7 | +10.8 |
| Synchronize the full CTA | `odd` | -0.9 | -2.9 | -5.5 | -3.3 |
| Synchronize four warps | `odd` | -1.8 | -3.4 | -3.8 | -2.0 |
| Double the number of warps and reduce the grid | `odd` | +16.8 | +20.1 | +19.0 | +18.8 |

Fetching a stripe from every CTA increased latency. Restricting issuers or decreasing the transfer size helped. The unpacked control quantifies the cost of targeting a logical weight whose active consumer uses a different physical representation. The final search prices these edits again on each region's schedule.

### Separate the short-context restart

The first promotion after the issuer restart changed the layout for 40 of 81 four-way mixes and changed two projection widths. The [15 combinations](../results/inst-qwen4-site-costs-h100.json.gz) each ran 16 decode steps for 13 paired samples. Median changes are in µs per token. The index stages are absent at these lengths, so their row estimates scatter within an unchanged program.

| Change from the pre-restart policy | 16 | 256 | 1,024 |
|---|---:|---:|---:|
| Mixed placements only | -6.9 | -5.7 | -4.9 |
| Input width only | -1.9 | -1.1 | -1.0 |
| Vocabulary width only | -1.8 | -0.1 | +0.3 |
| Inactive index options only | -2.4 | -1.8 | -0.6 |
| Complete promotion | -6.3 | -6.9 | -6.5 |

The mixed layout accounts for most of this gain. Changes from either width in isolation are comparable to the inactive control. This table describes the first restart promotion. It excludes later changes to the rank layout.

### Interpreting overlap

The [tile traces](../results/inst-qwen4-tiles-signals-h100.json.gz) and [issuer traces](../results/inst-qwen4-issuers-signals-h100.json.gz) measure changes in summed kernel durations minus the union of their intervals. Units are µs. Latency comes from separate uninstrumented trials against the same control.

| Arm | 16 overlap | 16 latency | 1,048,511 overlap | 1,048,511 latency |
|---|---:|---:|---:|---:|
| `tiles/joint` | -463.9 | -30.2 | -474.4 | -30.4 |
| `tiles/columns` | +121.1 | -32.1 | +123.3 | -29.1 |
| `tiles/combined` | -199.7 | +0.6 | -217.6 | -1.9 |
| `tiles/stream` | -142.6 | +25.4 | -155.8 | +21.2 |
| `tiles/published` | +0.2 | +111.6 | +3.6 | +112.8 |
| `tiles/queue-8-1` | -35.1 | +24.1 | -35.2 | +22.9 |
| `issuers/odd` | -73.0 | -15.0 | -96.4 | -15.1 |
| `issuers/sm` | -59.4 | -12.6 | -71.6 | -12.4 |
| `issuers/cta` | -58.6 | +17.9 | -78.5 | +18.9 |
| `issuers/unpacked` | +11.2 | +10.9 | +47.0 | +10.8 |

The local reduction removes intermediate launches and much of the measured overlap. It still shortens the step. Enabling the key handoff via PDL increases overlap and helps latency. Overlapping intervals include waits. A trace can suggest an experiment, while paired replay decides whether to promote it.

### Factor reductions and move the gate

The [37 controls](../results/inst-qwen4-axes-h100.json.gz) compare the same indexed schedule at all four lengths. All 15 nonempty subsets of the four proposed moves were eligible. Each cell is the median paired latency change in **µs per decode token** over nine shuffled repeats of eight steps. Negative values are faster. Every control matched the parent's entire logit vector at every checked step.

| Change | Control | 16 | 2,048 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| Two warps per independent subtotal | Previous assignment | −29.7 | −33.0 | −30.4 | −31.8 |
| Four warps per subtotal | Two warps | +41.2 | +41.3 | +42.7 | +41.0 |
| Two adjacent elements per lane | Previous assignment | −37.9 | −40.8 | −37.1 | −39.1 |
| Four adjacent elements | Two elements | +6.4 | +9.4 | +9.2 | +8.6 |
| Finish gate in producer CTA | Previous assignment | −20.0 | −21.3 | −21.6 | −22.4 |
| Read branch after acquire | Read branch early | +19.6 | +17.9 | +18.8 | +19.7 |
| Elect final CTA and materialize ranks | Private rank calculation | +63.6 | +66.3 | +66.8 | +69.3 |
| Also load probabilities early | Elected CTA | −14.6 | −14.3 | −14.4 | −15.8 |
| Trigger while value reduction runs | Same packets in stream order | −21.1 | −16.6 | −17.9 | −16.2 |
| Wait before packet restoration | Early packet restoration | +12.9 | +13.1 | +12.9 | +13.2 |
| All four moves | Previous assignment | −87.5 | −80.2 | −84.8 | −82.8 |

The separate changes overlap in what they save. Adding the four gains would overstate their combined effect. The early branch recovered most of the benefit of moving the gate. Electing a final producer changes both the synchronization and the amount of work in the consumer. The row for that comparison includes both effects.

### Recheck after composition

The [47 controls](../results/inst-qwen4-coupled-h100.json.gz) use the indexed placement at the first plateau. The set includes repeated measurements of unchanged configurations to expose run-to-run variation. Units and sample counts match the previous table. The queues use one static wave before taking tickets. Each of 40 grids has 513 jobs. After 264 initial jobs, a 16-job ticket leaves only 16 chunks for the remaining 264 workers.

| Change | Control | 16 | 2,048 | 131,072 | 1,048,511 |
|---|---|---:|---:|---:|---:|
| Narrow producer to eight warps | Evolved placement | +36.6 | +36.2 | +34.6 | +34.2 |
| Stage last reduction | 16-warp producer, direct | +7.1 | +3.7 | +4.5 | +5.4 |
| Stage last reduction | 8-warp producer, direct | −14.3 | −14.5 | −13.8 | −14.8 |
| Halve consumer team | 16-warp producer | +51.7 | +52.6 | +53.5 | +52.4 |
| Halve consumer team | 8-warp producer | +14.0 | +13.6 | +15.2 | +13.3 |
| Calculate rank in every warp | Once per producer CTA | +10.6 | +12.0 | +12.2 | +11.3 |
| Elect final CTA and load probabilities early | 16-warp producer | +50.5 | +52.4 | +51.5 | +52.3 |
| Remove the new trigger | Evolved placement | +22.8 | +16.3 | +14.4 | +11.5 |
| Use atomic handoff | Stream order, shared handoff | +6.4 | +66.4 | +65.0 | +68.6 |
| Use atomic handoff | PDL, shared handoff | +8.1 | +68.9 | +68.2 | +69.4 |
| 264 cyclic workers | Evolved placement | +30.8 | +31.9 | +32.1 | +30.1 |
| Eight queues, one job per ticket | 264 cyclic workers | +195.5 | +198.2 | +198.2 | +200.0 |
| Eight queues, four jobs per ticket | 264 cyclic workers | +313.7 | +316.2 | +317.4 | +314.7 |
| Eight queues, 16 jobs per ticket | 264 cyclic workers | +1593.0 | +1596.0 | +1602.1 | +1602.4 |

Staging changes sign when the producer shrinks from 16 warps to eight. The eight-warp producer is still slower overall. Neither a long producer nor extra overlap alone justifies adding a queue. Compare the work left per worker and the tail of the distribution against the cost of taking and draining tickets. With many more workers than remaining chunks, the queue can serialize the last wave.

### Separate the last crossover

The last region was the only one to improve after the restart. It reduced the mask batch from 16 to eight, assigned the final gather to consecutive threads and kept each summing warp's local terms in registers. The [independent check](../results/inst-qwen4-isolate-h100.json.gz) retimed every subset on a second H100. The table shows median paired changes in µs per token over 13 shuffled repeats of 16 steps each.

| Change | Control | 524,288 | 786,432 | 1,048,511 |
|---|---|---:|---:|---:|
| Eight masks per CTA | First plateau | −1.9 | −0.9 | −2.4 |
| Gather with consecutive threads | First plateau | −0.3 | +1.1 | +0.0 |
| Keep local terms in registers | First plateau | +4.9 | +4.1 | +3.7 |
| Both reduction changes | First plateau | −2.3 | −1.4 | −2.1 |
| All three changes | First plateau | −4.0 | −3.2 | −3.6 |

The direction of the combined change held on the second device. The effect was small, below the optimizer's 0.15% promotion margin on that retest. Keeping partials in registers alone lost at all three lengths.

### Check the overlap signal

The [first traces](../results/inst-qwen4-axes-signals-h100.json.gz) and [follow-up traces](../results/inst-qwen4-coupled-signals-h100.json.gz) measure overlapping kernel intervals separately from shuffled timings. Each trace uses five positions per length. Overlap includes waits, so an increase can accompany either faster or slower execution. The table shows changes in µs per decode step relative to each arm's paired control.

| Change | 16 overlap | 16 latency | 1,048,511 overlap | 1,048,511 latency |
|---|---:|---:|---:|---:|
| Vectorized normalization | −111.7 | −37.9 | −111.7 | −39.1 |
| Two-way split | +65.8 | −29.7 | +89.0 | −31.8 |
| Gate in producer CTA | −9.8 | −20.0 | +1.3 | −22.4 |
| PDL to output | +24.6 | −21.1 | +101.5 | −16.2 |
| Final CTA publishes ranks | −47.0 | +63.6 | −40.3 | +69.3 |
| Eight queues after one wave | +70.3 | +197.0 | +77.7 | +197.7 |
| All four moves | −42.2 | −87.5 | +68.5 | −82.8 |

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

In the final CUPTI traces at 16 and 1,048,511 tokens, median time outside all kernels was 6.9 and 9.2 µs. Summing concurrent durations counts 1544 and 1623 µs more than once. The traces contain 472 and 492 logical calls with 430 and 430 PDL consumers. One logical call can emit multiple launches.

The [kernel interval archive](../results/inst-qwen4-exposure-h100.json.gz) compares the final search with its parent. Each busy interval is credited once to the earliest issued active launch. Labels describe the launch owner. The figures in µs per token include stalls. The [previous archive](../results/inst-qwen4-binding-exposure-h100.json.gz) covers the preceding search.

| Launch group | 16 initial | 16 selected | 1,048,511 initial | 1,048,511 selected |
|---|---:|---:|---:|---:|
| FP8 expert grids | 507.8 | 491.7 | 510.1 | 495.2 |
| Input projection | 357.3 | 356.2 | 361.5 | 358.2 |
| Vocabulary projection | 240.4 | 240.7 | 240.6 | 240.9 |
| Four-way mix | 189.1 | 191.1 | 189.6 | 189.5 |
| Normalization with projection | 264.1 | 263.2 | 269.1 | 268.7 |
| Rank and gate formation | 71.4 | 71.1 | 71.7 | 72.0 |
| Output projection | 133.7 | 134.2 | 131.6 | 131.1 |
| Index scores | 0.0 | 0.0 | 266.7 | 259.1 |
| Selection | 0.0 | 0.0 | 62.7 | 62.7 |

At the longest prompt, the combined time attributed to scoring and selecting index rows is 322 µs. The gap to the target is 184 µs. The FP8 grids and input projection together account for 853 µs. Recovering launch gaps alone has limited potential here.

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

The [layout search](../results/inst-qwen4-layout-h100.json.gz) measured 361 candidates over 17 rounds. It skipped 12 infeasible placements. It varies how many positions share an immutable packet, how warps map to projection rows and which position supplies each slot of the convolution history. True recurrent dependencies stay ordered.

The compiler checks register and shared memory residency after compilation. The table uses effective widths after any adjustment to fit a complete CTA. Times in ms cover a verification graph before drafting and committing tokens. Columns show the incumbent and selected layouts measured on the same causal prefix.

| Positions | Output warps | Mix warps | Vocabulary warps | Split sharing | 16 tokens | 131,072 tokens | 1,048,511 tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 16 | 20 | 1 | 4.222 → 4.069 | 4.646 → 4.497 | 5.087 → 4.948 |
| 3 | 4 | 16 | 4 | 1 | 4.966 → 4.622 | 5.441 → 5.101 | 6.077 → 5.735 |
| 4 | 4 | 16 | 4 | 2 | 5.859 → 5.236 | 6.401 → 5.770 | 7.230 → 6.613 |
| 6 | 4 | 16 | 4 | 2 | 7.651 → 6.692 | 8.322 → 7.368 | 9.574 → 8.620 |
| 8 | 4 | 16 | 4 | 2 | 9.383 → 8.097 | 10.387 → 9.092 | 11.961 → 10.672 |

See the [reproduction commands](README.md#reproduce-the-warp-team-search) and the [matched engine benchmark](README.md#matched-full-window-and-ordinary-text-runs).
