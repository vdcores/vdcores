# WarpFactory on Hopper

## Stateful Llama generation

The text app captures once at the first request and keeps the decoder, graph executables and KV allocation alive in `TextGenerator`. The default 131,072-position window takes 4 GiB of BF16 KV for Llama 3.2 1B and 16 GiB for Llama 3.1 8B. Output limits update a device stop position. Omitting the limit uses EOS or the final KV position. An exact-length call uses an eight-step replay block and a single-step tail. The EOS-aware path uses a conditional graph with one cursor readback per request. [Text app](../../app/python/warp_factory/generate.py) · [Session](../../experiments/warp_factory/inst_generation.py)

Transformers prefill writes directly into the KV allocation in chunks of up to 2,048 tokens. The greedy reduction records the output ID, advances the device cursor and preloads the next rotary row. The app counts the first sampled token as part of prefill. It divides decode GPU time by subsequent output tokens actually produced and ends the timer before host readback. [Replay implementation](../../experiments/warp_factory/inst_replay.cuh) · [CUDA conditional graph nodes](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#conditional-graph-nodes)

### Comparison with vLLM and mixed connections

Batch one, greedy BF16, same local weights and integer prompt IDs on a single H100 80 GB. Each row gives median elapsed milliseconds per subsequent token over seven requests after one warmup. The first output and all prefill are excluded. There are 64 timed steps, no HTTP and no text decoding. vLLM 0.35.0 used Torch 2.14.0, FlashAttention 3, async scheduling, prefix caching and full CUDA graph capture for decode. Its engine-core timestamps span outputs 1 through 65. WarpFactory used Torch 2.14.1, its EOS-aware graph with a reserved stop ID, and wall time from a synchronized first output through retrieval of the other 64 IDs. These measurements include different engine overheads and do not isolate kernel efficiency. [Benchmark](../../tests/script/warp_generation_vllm.py) · [H100 samples and IDs](../../experiments/warp_factory/results/inst-generation-vllm-h100.json.gz) · [Reproduction](../workflows/warp-inst-validation.md#comparing-batch-one-decode-with-vllm-and-testing-mixed-connections)

The long-context study reran all three 1B configurations on the same GPU. Times are ms/token. The 8B columns retain the earlier comparison. [Long-context samples, traces, and reference checks](../../experiments/warp_factory/results/inst-long-study-h100.json.gz) · [Selected policy, holdout and connection samples](../../experiments/warp_factory/results/inst-long-1b-h100.json.gz)

| Prompt tokens | 1B previous | 1B selected | 1B vLLM | 8B WarpFactory | 8B vLLM |
|---:|---:|---:|---:|---:|---:|
| 224 | 0.8357 | 0.8245 | 1.4479 | 4.414 | 6.397 |
| 1,024 | 0.8573 | 0.8519 | 1.4623 | 4.471 | 6.431 |
| 4,096 | 0.9230 | 0.8939 | 1.4972 | 4.633 | 6.582 |
| 8,192 | 0.9948 | 0.9479 | 1.5456 | 4.833 | 6.765 |
| 16,384 | 1.1544 | 1.0413 | 1.6471 | 5.214 | 7.138 |
| 32,768 | 1.4662 | 1.2186 | 1.7714 | 6.056 | 7.896 |
| 65,536 | 2.0827 | 1.5965 | 2.1460 | 7.623 | 9.156 |
| 130,944 | 3.3000 | 2.3227 | 2.8978 | 10.797 | 12.047 |

All eight recorded final 65-token sequences matched between the selected 1B decoder and vLLM. At 32,768 vLLM's warmup differed from its final sequence, and the previous decoder followed a different continuation. Separate Transformers checks agreed on 15/16 top choices at 24,576, 32,768, 65,536 and 131,069. The second choice at 32,768 differed. The short suite retained one mismatch at 512. Each engine generates greedily from its own outputs.

### When CUDA ordering beats PDL

A CUDA edge requires the previous grid to complete before the consumer executes. PDL permits earlier dispatch and requires an acquire before dependent reads. The compiler can choose separately for QKV → KV scan, scan → merge and merge → output projection. The first edge allows prior KV loads. The middle edge can hide dispatch latency with an immediate acquire. The third allows weight loads. The sampler still uses last-arrival gathering on 1B. Each of its four deployed bodies has 99 launches and 97 PDL edges.

On the optimized 1B schedule at 130,944, regular CUDA ordering on all three attention edges measured 2.3611 ms/token. PDL on both outer edges measured 2.3314. Adding PDL on the split-to-merge edge gave 2.3267. The last change reduced mean relative latency by 0.32% over nine lengths. The larger gain came from staging KV. The median sum of split-kernel durations over 16 layers fell from 2,769 to 1,812 µs on instrumented replays. Overlapping kernel intervals include waiting and cannot be added to obtain token time.

On 8B at 8,192 with 16,384 capacity, CUDA around attention gave 4.7418 ms/token. PDL on only QKV → scan cost 4.9337, while PDL on only merge → output took 4.7152. Separate CUPTI traces measured 132 µs of QKV/scan overlap, yet the summed kernel durations increased by about 295 µs. Optimize elapsed time even when the trace shows successful overlap. The precise source of the extra work or stalls remains unmeasured. That study kept the full-window 8B policy unchanged. See `outer8` and `trace8-*` in the study.

The experimental `queue` connection combines the split and merge instructions into one macro per layer. Workers claim active KV splits. The last publisher for each KV group releases one successor per query head into four global ready FIFOs. Other workers can steal the merges. The kernel reads the cursor on each replay, masks the appended row, and resets counters when the last worker retires. On 1B the output projection can still preload through PDL, and the sampler still gathers through last arrival. [Compiler](../../experiments/warp_factory/inst_generation.py) · [Ready queue](../../experiments/warp_factory/inst_ready_attention.cuh)

The earlier synchronous-layout baseline used the following connection timings. On the staged 1B layout at 130,944 the four-bank queue reached 4.2331 ms/token versus 2.3253 for PDL on the two outer edges, with identical tokens, final logits and appended KV.

| 8,192 prompt tokens | CUDA around attention | PDL around attention | Sharded queue |
|---|---:|---:|---:|
| 1B ms/token | 1.025 | 0.981 | 1.580 |
| 8B ms/token | 4.749 | 4.915 | 5.903 |

This separate connection test uses CUDA events, 16,384 KV capacity, 32 steps, two warmups and nine shuffled rounds. The queue reduced launches to 83 and 227 respectively. PDL won on 1B and CUDA on 8B at all eight measured prefixes. IDs, final logits and appended KV matched bit for bit within each model across all three connections. The queue remains an explicit option. [Connection benchmark](../../tests/script/warp_generation_attention.py)

### Transforming warp reductions

[Reduction](../../experiments/warp_factory/inst_reduction.py) specifies the independent scan states, tile depth, split count, number of independent gathers, tree fan-in and FP32 fold. Changing four gathers to eight creates four more instructions. Their operands and costs are rebuilt before allocating physical warps. [Graph search](../../experiments/warp_factory/inst_reduction_search.py) transfers placement choices between graphs, then refines ownership with the ordinary population search on matching graphs. It mixes estimates of occupancy waves and steady-state work with novel geometries and measured winners. The current vector binding retains the head lane layout and two grids. Equal stripe lengths and uniform fan-in within each level are required.

[Layer and length selection](../../experiments/warp_factory/inst_reduction_policy.py) can preserve an early layer prefix, narrow a failing rewrite and move expensive switches to existing boundaries. Each layer group gets partial buffers sized for its own split count. Exposure to FP32 rounding grows across layers and decode steps. Test the same input IDs before comparing free-running continuations. A standalone FP64 check cannot establish decoder equivalence.

The H100 [1B](../../experiments/warp_factory/results/inst-reduction-1b-h100.json.gz) and [8B](../../experiments/warp_factory/results/inst-reduction-8b-h100.json.gz) archives contain 56 and 40 measured placements respectively across 46 and 32 reduction specifications. Both tested 4, 8, 16 and 32 independent gathers and intermediate fan-ins of 2, 4 and 8. Controls are the deployed full-window policies below. Gains are reductions in full decoder ms/token, excluding prefill. Each grid mean weights 23 lengths equally. Four-step holdouts include transitions and intermediate lengths. The separate 32-step tests use a different length grid and fresh prompts.

| Candidate | Four-step grid mean | 16,384 cached | 65,536 cached | 131,068 cached | Worst relative logit MAE over 32-step tests |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1B, all layers above 11,263 cached | 0.60% | 1.78% | 1.22% | 1.11% | 2.85% |
| 1B, last six layers from 12,288 cached | 0.17% | 0.59% | 0.51% | 0.41% | 2.31% |
| 1B, last eight layers for 14,336–40,959 cached, six elsewhere from 12,288 | 0.26% | 0.80% | 0.54% | 0.42% | 2.91% |
| 8B, final length-dependent layer selection | 0.31% | 0.28% | 0.33% | 0.34% | 3.55% |

The fastest 1B dispatch used 80 splits instead of 160, with 16 independent gathers and a common maximum. The 8B proposals used 48 or 64 splits and 16 gathers. Both retained PDL between the grids. Alternatives passed isolated BF16 versus FP64 checks on the tested states. The six-layer 1B proposal passed both accuracy checks and missed the 0.20% mean speed threshold. Its four-step runs matched 424 of 426 teacher-forced choices and 420 free-running tokens. The last 1B proposal matched all 544 free-running tokens in its long replay while exceeding the logit bound. The 8B proposal matched 571 of 576 teacher-forced choices and 495 free-running tokens. Both archives retain the prior policy in `selection.policy`.

[Reproduce or extend the search](../workflows/warp-inst-validation.md#rewrite-reductions-and-profile-their-placements). Promotion requires a mean latency ratio below 0.998 and no measured multi-step regression above 1%. For changed arithmetic, first-step attention relative MAE must be below 0.1%, per-step logit relative MAE below 2.5%, per-layer appended K/V relative MAE below 10%, and teacher-forced top-1 agreement at least 99%. The first layer's new K/V rows must match exactly. These are screening criteria for this experiment. They do not establish language quality.

### Full decode schedules and SM assignment

The automatic H100 profiles for a 131,072-position cache now use the [1B](../../experiments/warp_factory/results/inst-cycle-1b-h100.json.gz) and [8B](../../experiments/warp_factory/results/inst-cycle-8b-h100.json.gz) cycle searches. [Cycle lowering](../../experiments/warp_factory/inst_cycle.py) follows the SSA operands of 1,678 and 3,326 instructions. The sampled ID, rotary view and KV aliases have iteration distance one. Only immutable packet reads can move ahead of these dependencies. A placement can target one occurrence or a repeated footprint. Each length region resolves its own issuer, packet port and launch IDs. The search retains the previous attention partitions and dense packing. It can change the sampling cut, projection instruction schedules, eligible launch connections and packet movement across the whole cycle. It does not repartition arbitrary decoder instructions into a common persistent grid.

Each model screened 72 policies on an H100 80 GB. A separate 12-step confirmation compared the previous joint profile with three finalists, using nine shuffled decode-only samples per length. Mean latency ratios fell by 0.660% across 28 lengths on 1B and 0.441% across 25 on 8B. An independent eight-step comparison selected the same schedules. Times below are medians in ms per subsequent token. The final row ends at capacity.

| Cached tokens | 1B joint | 1B cycle | 8B joint | 8B cycle |
|---:|---:|---:|---:|---:|
| 128 | 0.8140 | 0.8068 | 4.2818 | 4.2646 |
| 4,096 | 0.8763 | 0.8697 | 4.5853 | 4.5579 |
| 16,384 | 1.0365 | 1.0285 | 5.1115 | 5.0915 |
| 65,536 | 1.5839 | 1.5814 | 7.2671 | 7.2455 |
| 131,060 | 2.3060 | 2.3055 | 10.1447 | 10.1126 |

1B issues a 1 MiB L2 request for the next projection from the fold, compacts its reduction scratch and uses 512-logit sampling shards. 8B issues the request from the scan, uses bulk CTA prefetch on the 28,672×4,096 projection and PDL into the 4,096×14,336 projection. Both keep the previous token handoff. Independent 64-step comparisons matched token IDs, first-step attention, initial and final logits and appended KV exactly. Seven of eight 1B and all five 8B lengths improved. At 65,536, 1B took 1.5767 versus 1.5754 ms.

[SM placement](../../experiments/warp_factory/inst_sm.py) assigns tiles to arrived workers. CUDA chooses the SM for a CTA. [PTX SM IDs](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#special-registers-smid) can be sparse or change on rescheduling. Sorting by sampled ID and CTA index gives a permutation. An alternative uses per-epoch atomic claims with bounded collision handling. Optional requests may use the SM directly. Neither a missed hint nor a duplicate hint supplies required data. [Green contexts](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html) partition SM pools and were considered for isolation. They were not benchmarked.

For the last projection and the next token's first projection, ranked workers matched all 132 stripe owners on three observed transitions per model. With prefetch, that schedule increased latency by 4.07% on 1B and 2.46% on 8B. Exclusive residency, worker loops and ranking all contribute. The CTA-index controls with identical prefetch cost 3.56% and 2.36%. The claim approach without a grid barrier cost 11.91% and 0.55% respectively. These are four-length screening averages. The untimed observations identify sampled owners. They give no cache-hit counts. Prefer ordinary placement here. [Tradeoffs and control pairs](../../experiments/warp_factory/inst-cycle-approaches.json) · [Reproduction](../workflows/warp-inst-validation.md#full-decode-and-cross-token-placement)

### Joint warp, CTA and launch placement

[Joint placement](../../experiments/warp_factory/inst_joint.py) schedules a typed dependency graph before any macro cover. Each instruction has a launch, a CTA rank within a logical tile, and an aligned range of warps. CUDA assigns the physical SMs. [Edge lowering](../../experiments/warp_factory/inst_mapping.py) uses registers or warp ordering for one owner, shared memory or a CTA barrier for different owners in the same CTA, DSM or cluster synchronization for different cluster ranks, and global scratch or grid synchronization for cooperative ranks. Across launches it uses CUDA or PDL with spills for values. Whole-grid completion allows a change of index space. Direct lane values require compatible widths and tile extents.

[Distributed CUDA](../../experiments/warp_factory/inst_distributed.py) checks cluster capacity, caps cooperative grids by occupancy, and keeps inactive lanes participating in the final barrier wave. [Lane bindings](../../experiments/warp_factory/inst_donors/fragments.py) support independent movement of the scan, online and PV recurrences, fold, normalization and publication. The vectorized fast path can assign independent output planes to separate warps, exchange memory for one fewer rendezvous, and partition independent columns across CTAs. These choices cover the per-layer attention graph and the dense BF16 vector binding. Other decoder components retain their existing lowering.

The joint-placement controls use [1B](../../experiments/warp_factory/results/inst-joint-1b-h100.json.gz) and [8B](../../experiments/warp_factory/results/inst-joint-8b-h100.json.gz). Five rounds with six fresh placements per geometry tried 90 schedules for 1B and 30 for 8B. Against the previous range profiles, the mean of paired latency ratios fell by 0.255% across 25 targets on 1B and 0.388% across 23 on 8B. Including transition probes and the terminal step, 46 of 53 and 44 of 49 measured lengths improved. The slower points were 32, 382, 512, 766, 768, 2,560 and 3,584 on 1B (worst +0.60% at 768) and 1, 32, 64, 5,632 and 7,680 on 8B (worst +0.075% at 7,680). The [edge tests](../../experiments/warp_factory/results/inst-joint-edges-h100.json.gz) cover ragged teams, 128-thread collectives, ordering-only dependencies and split recurrences. The 32-token checks below use seven shuffled decode-only samples per length on H100 with BF16 batch one. Prefill and first sampling are excluded. Tokens, first-step attention, initial and final logits, and appended KV matched exactly.

| Cached before replay | 1B previous ms/token | 1B joint | 8B previous ms/token | 8B joint |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8162 | 0.8154 | 4.2811 | 4.2824 |
| 512 | 0.8214 | 0.8220 | 4.3371 | 4.2921 |
| 1,024 | 0.8409 | 0.8319 | 4.3633 | 4.3257 |
| 8,192 | 0.9211 | 0.9189 | 4.6875 | 4.6785 |
| 65,536 | 1.5851 | 1.5815 | 7.2098 | 7.1871 |
| 131,040 | 2.3039 | 2.3067 | 10.1172 | 10.0804 |

1B uses a single fold warp below 384 cached positions, retains the earlier layout through 767, and splits the scan's output planes across two warps from 768 through 2,047. From 2,048 onward it uses two column tiles per head, with eight then sixteen fold warps per CTA. 8B uses four column tiles per head and changes traversal at 1,792. The winning mapped scans use PDL to the fold. The extra communication of the tested DSM and cooperative schedules lost here. [Reproduction and continuation](../workflows/warp-inst-validation.md#joint-placement-search).

### Resource search across the full KV window

The previous 131,072-position control uses the [1B](../../experiments/warp_factory/results/inst-range-1b-h100.json.gz) and [8B](../../experiments/warp_factory/results/inst-range-8b-h100.json.gz) reports with automatic attention connections. Smaller capacities and explicit link experiments retain the earlier policies. A conditional decode request that fits one region reuses that body's WHILE graph. A request crossing a switch uses the full graph. Neither path needs a graph for each output length.

[Population search](../../experiments/warp_factory/inst_population.py) works on dependency IDs, physical operands, widths, service times, latencies and estimated resources. The [tuner](../../experiments/warp_factory/inst_range_tune.py) corrects occupancy from compiled footprints, keeps the fastest placements per length and explores new combinations after a plateau. A shortest path over length minimizes measured relative latency with a cost for changing placements. This study keeps each region's original FP32 association, split count and external interfaces. It explores warp ownership, work sharing, slot count, waits and the CUDA or PDL handoff between the two grids. The result is specific to these bindings and the measured GPU.

| Cached positions before the next step | Scan warps | Slots | Merge warps | Registers per scan thread |
| --- | ---: | ---: | ---: | ---: |
| 1B, 0–767 | Earlier parallel layout | | | |
| 1B, 768–2,047 | 17 | 2 | 4 | 64 |
| 1B, 2,048–12,287 | 6 | 3 | 8 | 72 |
| 1B, 12,288–40,959 | 6 | 2 | 16 | 62 |
| 1B, 40,960–131,071 | Earlier wide layout | | | |
| 8B, 0–131,071 | 5 | 2 | 8 | 89 |

The new placements all use PDL to the reduction. On 8B, warp 4 issues all four immutable views. Warps 0–3 each own one arithmetic chain. Warps 0 and 1 also publish the new cache row. Two 16 KiB slots plus completion state need 32,800 bytes. On 1B, requiring each slice to be read by its issuer made warp-local asynchronous waits legal in the two 8-lane geometries. The measured winners used shared transaction completion instead.

The scheduler tried 150 placements across three 1B geometries and 40 on 8B. A restart found the 1B placement for 12,288–40,959 in epoch seven. Two more epochs after initial validation on each model failed to improve the saved winners enough for promotion. In the final reports, `champion` is the selected policy, `incumbent` the historical control, and `candidate` the rejected challenger. The earlier validations are under `previous`. [Continue tuning](../workflows/warp-inst-validation.md#continue-the-search-over-the-full-kv-window)

| Prompt tokens | 1B control | 1B selected | 8B control | 8B selected |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8233 | 0.8227 | 4.2985 | 4.2844 |
| 1,024 | 0.8577 | 0.8437 | 4.3865 | 4.3669 |
| 4,096 | 0.8844 | 0.8807 | 4.6104 | 4.5306 |
| 8,192 | 0.9229 | 0.9243 | 4.8218 | 4.6978 |
| 16,384 | 1.0418 | 1.0397 | 5.2731 | 5.0551 |
| 65,536 | 1.5901 | 1.5898 | 7.9780 | 7.2091 |
| 131,068 | 2.3079 | 2.3078 | 11.5343 | 10.0735 |

Each entry is ms per subsequent token, batch-one BF16 on an H100 80 GB HBM3. The table averages two fresh-seed medians of eleven shuffled four-step runs. CUDA events exclude prompt prefill through the first output. The control uses the prior 1B resource policy extended to full capacity or the 8B long64 policy. The CPU dispatch audit covers all 131,072 cursor positions. GPU checks sample the target grid, unseen midpoints, transitions and the last legal one-step request. Tokens, first-step attention, first and last logits and appended KV matched the controls exactly.

The mean of paired relative reductions across 25 targets was 0.35% on 1B, or 0.72% against the earlier app default. The winner improved 37 of 60 measured lengths against the resource control. The worst loss was 0.95% at 766, crossing the first switch. For 8B the mean reduction across 23 targets was 3.51% with wins at all 46 measured lengths. A third prompt with 32 steps and seven repeats averaged 0.24% lower latency at 16 lengths on 1B and 4.66% lower at 12 lengths on 8B against the same historical controls. The small 1B changes vary between trials.

### Resource scheduling on H100

[The scheduler](../../experiments/warp_factory/inst_resources.py) consumes dependencies and physical contracts. Unit service controls when the next instruction may issue. Result latency controls when readers may start. The beam search tracks register lifetimes, aligned collective widths, formats, shared bytes and memory bandwidth. The vectorized search finds independent chains from register edges and tests different owners for shared values whose readers coincide. The [binding](../../experiments/warp_factory/inst_donors/streams.py) supplies SM90 cost estimates and a vectorized implementation for the 1B four-slice geometry. Arbitrary scalar placements use the existing fragment emitter. The projected occupancy is an upper bound. The tuner corrects register and shared memory estimates from the compiled binary before exploring more placements.

[H100 evidence](../../experiments/warp_factory/results/inst-resources-1b-h100.json.gz) covers 36 placements, three projection changes and ten prompt lengths. The old control is `inst-frontiers-1b-h100.json.gz`. The two winning layouts assign the four independent arithmetic chains to warps 2, 3, 1 and 0 and the two transfer streams to warps 4 and 5. Both use PDL to the eight-warp reduction. Near multiples of 2,048 positions, two buffers and writes on warps 0 and 1 win. Most partial passes favor three buffers and writes on warps 4 and 5 with a shared completion event. They use 80 and 76 registers per thread respectively. The output projection prefetches decoded packets. Both alternate head implementations changed logits and missed the exactness gate.

| Prompt tokens | Historical ms/token | Selected ms/token |
| ---: | ---: | ---: |
| 5,120 | 0.90192 | 0.89414 |
| 6,144 | 0.90517 | 0.90327 |
| 7,168 | 0.92279 | 0.91558 |
| 8,192 | 0.92553 | 0.92346 |

These are medians of three fresh-seed medians, each from 21 shuffled rounds of 16 BF16 batch-one decode steps, excluding prefill through the first output. The mean of the four median paired reductions was 0.53%. The independent replay measured 0.43%. At 8,320 tokens the difference was under 0.01%. Only the 8,448-position capacity was profiled. Reuse that earlier policy explicitly with `--kv-policy`. [Workflow](../workflows/warp-inst-validation.md#schedule-by-hardware-resources-and-retest-decode)

### Mapping instructions without donor boundaries

[The mapper](../../experiments/warp_factory/inst_mapping.py) receives numbered operands, completion edges, bytes per lane, collective widths, external readiness and iteration lifetimes. It can change the topological order, cut anywhere legal, assign each instruction to an aligned range of warps, and select CUDA or PDL for each launch boundary. Equal owners communicate in registers. Different owners in a CTA share a buffer and a counted barrier. A cut materializes live lane fragments in device memory. A whole-grid edge requires separate launches on this backend.

[The emitter](../../experiments/warp_factory/inst_fragments.py) places each warp's stream in one lexical scope to reduce register pressure. First-iteration values survive subsequent iterations. A final-only reader can delay synchronization until the last iteration. Explicit mappings bypass the macro cover for BF16 pointwise graphs. [The 1B binding](../../experiments/warp_factory/inst_donors/fragments.py) follows SSA operands from the projections through rotary, cache append, attention and output normalization. It replaces the covered region across all 16 layers, retaining the surrounding decoder's external interfaces. Dense and sampler schedules still use the calibrated compiler. The FP32 stripe order constrains arithmetic independently of the number of physical warps.

[H100 search](../../experiments/warp_factory/results/inst-mapping-1b-h100.json.gz) measured 32 distinct schedules over 36 instructions per region. Two warps followed by eight with PDL won among the new mappings. Both first-stage warps read cache rows and compute attention. The second stage distributes the eight state gathers over seven warps, combines and normalizes on warp 0 and stores on warp 2. For the same two-to-eight layout at 8,192 tokens, PDL took 1.063 ms and CUDA took 1.079 ms. Independent decode-only medians at 6,144 and 8,192 prompt tokens were 1.017 and 1.071 ms against the deployed 0.903 and 0.928 ms. The default is unchanged. [Validation and replay](../workflows/warp-inst-validation.md#search-directly-over-instruction-placements)

### Placing repeated warp instructions

[Bindings](../../experiments/warp_factory/inst_donors/tiles.py) expose immutable global reads, local writes and arithmetic in a repeated instruction graph. The [placer](../../experiments/warp_factory/inst_composition.py) uses tensor and completion edges to assign owners, preserve register collectives, publish shared values and return each slot after its last reader. The [emitter](../../experiments/warp_factory/inst_tile_lower.py) lowers the resulting schedule on both split attention and large BF16 pointwise graphs. Cooperative copies use CTA synchronization. Dedicated producer warps use SM90 ready/free barriers and either 128-bit asynchronous copies or bulk transfers with transaction counts. A binding declares legal collective widths and prefetch frontiers.

[Schedule evolution](../../experiments/warp_factory/inst_evolve.py) proposes placements when the measured consumer wait region takes at least 5% of the loop and there is reuse or an alternative cut. The region includes some issue, append and synchronization costs. It is a screening signal. When only interval traces are available, 80% exclusive time triggers exploration. Neither threshold promotes a schedule. A timing comparison and independent holdout decide.

On H100, Llama 3.2 1B, the four compute warps shared one dedicated producer at active lengths 4,097–12,288. At a prompt of 8,192 the held-out decode median fell from 0.9395 to 0.9219 ms/token. At 130,944 the synchronous control spent 75.7% in the wait region and cooperative double buffering spent 26.9%. The latter won the independent search from synchronous reads (3.139 to 2.311 ms/token). It also retained the incumbent when challenged by deeper buffers and dedicated warps. At this length two bulk-copy warps measured 2.407 ms/token against 2.310 cooperative in the same screen. The two shorter joint runs agreed on warp ownership and differed on two versus three slots for long scans. The longer holdout governs deployment. The measurements do not isolate the cost of extra threads from barriers or residency. At 8,192 the measured wait fraction increased from 8.6% to 12.6% with a dedicated producer even as full-step time fell. The prologue and copies run on different warps, so compare these fractions with care. [Samples](../../experiments/warp_factory/results/inst-composition-h100.json.gz) · [Previous policy](../../experiments/warp_factory/results/inst-composition-1b-h100.json.gz) · [Workflow](../workflows/warp-inst-validation.md#derive-warp-placement-from-a-trace)

### Joint partition and prefetch search

The [placement domain](../../experiments/warp_factory/inst_composition.py) factors copy ownership, collective width, buffer depth, barrier protocol, issue point and legal cuts. Whole query heads can move between CTAs while the reduction for each head stays intact. Several warps can stripe one read. The H100 reported 1,024 threads and 227 KiB of opt-in shared memory per block. [Launch lowering](../../experiments/warp_factory/inst_donors/lower.py) opts in above 48 KiB before graph capture. Cooperative asynchronous copies have at most eight pending groups. Dedicated producers can use more slots with transaction barriers. Named barriers use a pair of IDs per slot, leaving seven pairs after CTA and append synchronization. The slot ring also needs enough iterations to be useful.

A graph body can place rotary work with the scan or materialize the results in a separate grid through the instruction cover. Only the immutable cache prefix can cross the PDL acquire. The append row is reserved in every copy. After acquire the consumer computes the append locally or reads the row published by the rotary grid. Each body binds its own macro sequence, physical warp layout and token feedback edge. This is implemented for the live split-state decoder. The persistent queue still owns its worker geometry.

On H100, the **preferred warp layout changed with the partition** at 8,192 prompt tokens. These held-out 1B medians use 17 shuffled rounds of 32 decode steps, with identical per-head arithmetic, PDL and two slots. Each cell is ms/token. The split runs a separate rotary grid with two warps per CTA before the scan.

| KV copy ownership | Local rotary, 100 macros | Published rotary, 116 macros |
|---|---:|---:|
| Four consumer warps issue copies | 0.9384 | **0.9453** |
| Four consumers plus one bulk-copy warp | **0.9230** | 0.9481 |
| Four consumers plus one asynchronous copy warp, named barriers | 0.9269 | 0.9606 |
| Same warp layout with transaction barriers | 0.9296 | 0.9607 |

A separate timing experiment kept that last warp layout fixed at 8,192. The local version measured 0.9268 before the predecessor acquire, 0.9462 immediately after it and 0.9568 after query preparation. The corresponding published version measured 0.9615, 0.9656 and 0.9694. These are full-step effects including any resulting code generation and synchronization costs. A previous [RMS → Gate/Up experiment](#fused-and-pdl-split-preloads-at-the-rmsgateup-boundary) also found a case where the winning partition itself flipped between MMA and WGMMA.

The new 1B default uses the bulk-copy warp from active lengths 4,097–12,288, reducing mean relative latency by 0.60% on five fresh holdout prefixes. Other regions keep their placements. At 130,944 the search admitted 20,106 combinations across three issue points. Only a sample was timed. The two-slot cooperative control won the broad screen at 2.306 ms/token. A 26-slot configuration with 13 producer warps took 3.765. [Study](../../experiments/warp_factory/results/inst-frontiers-h100.json.gz) · [Selected policy](../../experiments/warp_factory/results/inst-frontiers-1b-h100.json.gz) · [Replay](../workflows/warp-inst-validation.md#compare-cuts-and-prefetch-timing)

### Live KV length as a compiler input

The [input-variant catalog](../../experiments/warp_factory/inst-length-approaches.json) targets the FlashInfer-derived KV stage, QK, online softmax, PV and state merge instructions. The [compiler](../../experiments/warp_factory/inst_length.py) distinguishes capacity, which fixes the allocation and row stride, from active length, which is the GPU cursor plus one. The selected H100 layouts group four query heads per KV head. CUDA chooses physical SMs. Each CTA owns a split and walks the remaining tiles at a stride of splits times tile length. Several warps can reduce disjoint stripes of the partial states and combine them in shared memory. [Attention lowering](../../experiments/warp_factory/inst_donors/lower.py) · [State merge](../../experiments/warp_factory/inst_donors/attention.cuh)

| Model and active KV positions | Layout | Warps per KV CTA | Tile positions | KV splits | Maximum KV CTAs | Merge warps per head |
|---|---|---:|---:|---:|---:|---:|
| 1B through 2,048 | parallel | 16 | 64 | 16 | 128 | 4 |
| 1B from 2,049 through 4,096 | ring64 | 4 | 32 | 64 | 512 | 8 |
| 1B from 4,097 through 12,288 | vecPipe64 | 4 compute + 1 load | 32 | 64 | 512 | 8 |
| 1B from 12,289 | vecWide160 | 4 | 32 | 160 | 1,280 | 16 |
| 8B all lengths | long64 | 4 | 32 | 64 | 512 | 8 |

These are full-window layouts. Smaller capacities drop unreachable regions and cap splits. Capacities through 256 retain the static reference geometry. At most four or eight live splits can use an unrolled single-warp merge. Inactive slots start with the softmax identity on reset.

The three longer 1B layouts use eight lanes per head with an eight-element BF16 vector per lane. `ring64` uses three shared tiles. `vecPipe64` and `vecWide160` use two. The compiler issues asynchronous copies of future KV tiles while QK, online softmax and PV consume the current tile. The appended position is excluded from these copies and produced locally after the QKV acquire. An explicit placement takes precedence over the historical layout’s `stages` seed. The optional queue retains cooperative copies and its own worker mapping.

The 1B EOS graph chains four conditional loops. The GPU checks the device cursor, request limit and EOS before entering each body and after each token. Calls with a known exact count submit intersections of the requested range with the compiled regions. Steps share KV, recurrent tensors, weight packets and connections. Each body has its own attention partials. This costs extra graph setup once per session. The alternative in-kernel dispatch uses one body and shared scratch across regions, which requires equal lane widths, equal thread counts and a grid sized for the largest region. On a switch to wider tiles, it reads only the live prefix until all reused slots have been overwritten. [Graph construction](../../experiments/warp_factory/inst_replay.cuh) · [Session dispatch](../../experiments/warp_factory/inst_generation.py)

The previous table of uniform versus length-specific baselines is retained below for the original synchronous layouts. The staged search used the previous 1B policy as its incumbent. It reduced mean relative holdout latency by 13.46% across eleven equally weighted prompts from 2,048 through 130,944. All 15 holdout and transition probes agreed on the first decode ID. Maximum relative logit error was 0.0182.

| Prompt tokens | 1B uniform | 1B previous | 8B uniform | 8B selected |
|---:|---:|---:|---:|---:|
| 32 | 0.8191 | 0.8218 | 4.3182 | 4.2799 |
| 224 | 0.8182 | 0.8210 | 4.3120 | 4.2904 |
| 512 | 0.8446 | 0.8244 | 4.3896 | 4.3436 |
| 1,024 | 0.8562 | 0.8487 | 4.4315 | 4.3828 |
| 8,192 | 1.0510 | 0.9803 | 5.0415 | 4.7422 |
| 16,384 | 1.2553 | 1.1437 | 5.7082 | 5.1217 |
| 32,768 | 1.6538 | 1.4600 | 7.0761 | 5.9575 |
| 65,536 | 2.4595 | 2.0728 | 9.6939 | 7.5402 |
| 131,056 | 4.0610 | 3.2785 | 14.9082 | 10.6736 |

Median milliseconds per decode token on one H100 80 GB, BF16, batch one. Timers exclude prefill through the first output. The control uses the original 16 splits, 64-position tiles and one merge warp. The tuner screened 18 layouts on 1B and 16 on 8B. The separate holdout interleaved four schedules over 16 steps and 11 rounds for 1B, eight steps and nine rounds for 8B. All four chose the same next token at 18/18 and 16/16 holdout positions respectively. Six 1B layouts exceeded the 0.025 relative logit error cutoff on the 512-token screening sample and were excluded there.

Across 15 equally weighted prefix lengths, 1B latency ratios to the control averaged 0.95877 for one flexible layout, 0.96028 for in-kernel selection and 0.95108 for graph selection. A 16-step submission crossing 32,768 measured 1.4631 ms/token against 1.6465 for the control. On 8B the flexible and graph scores were 0.93797 and 0.93794. The 0.2% promotion margin kept one flexible layout. Thresholds are empirical choices at the sampled lengths. [1B results](../../experiments/warp_factory/results/inst-length-1b-h100.json.gz) · [8B results](../../experiments/warp_factory/results/inst-length-8b-h100.json.gz) · [Retuning and verification](../workflows/warp-inst-validation.md#tuning-attention-across-live-kv-lengths)

### Connecting one token to the next

WarpFactory moves the replay boundary past the embedding gather. Prefill seeds that gather once. Each replay starts at layer-zero QKV and prepares the next input before the stop decision. The final iteration can prepare one unused embedding. The sampled ID stays on the GPU. The sampler and the next embedding can overlap only on work independent of that ID.

| H100 schedule | Exact length, µs/token vs sequential | EOS checking, µs/token vs sequential | Median sampler/gather overlap, µs |
|---|---:|---:|---:|
| 1B PDL | −1.61 | −0.33 | 5.12 |
| 1B PDL with QKV prefetch | −2.07 | −1.58 | 5.02 |
| 1B last-arrival gather | −2.58 | −2.08 | Fused |
| 8B PDL | +0.27 | +1.59 | 5.41 |
| 8B PDL with QKV prefetch | −1.63 | −2.15 | 5.22 |

Each delta is the median of paired differences for 32 decode steps after 224 prompt tokens. Negative values mean faster generation. The 1B benchmark used 41 shuffled rounds and 8B used 21. Nine separate CUPTI replays measured kernel overlap, including time spent waiting. Every arm matched the baseline token sequence and final logits bit for bit. [Raw samples](../../experiments/warp_factory/results/inst-generation-lengths-h100.json.gz) · [Benchmark](../../tests/script/warp_generation_links.py)

On 1B, `auto` reuses the sampler's device-scope atomic counter. The CTA that acquires the final logit partial broadcasts the winning ID in shared memory and gathers the next embedding after a CTA barrier. This removes one kernel per replay. On 8B, embedding and RMSNorm share a macro. `auto` launches it with PDL, prefetches 512 KiB of immutable first-layer QKV weights into L2, then waits for the ID before accessing its embedding. The graph has 33 programmatic edges. [Sampling and gather](../../experiments/warp_factory/inst_misc.py) · [Recurrent schedule binding](../../experiments/warp_factory/inst_runtime.py)

### Earlier uniform-layout length sweep

The default connections used the same graph handles across all requests for each H100 model. Each cell reports median GPU milliseconds per decode token across five runs after one warmup. The test used a reserved stop ID to reach each requested output length. A 32-token prompt with output limits of 64, 65 and 66 gave 0.8287, 0.8286 and 0.8287 ms/token for 1B and 4.3156, 4.3158 and 4.3160 for 8B. [Length sweep](../../tests/script/warp_generation_lengths.py) · [Raw samples](../../experiments/warp_factory/results/inst-generation-lengths-h100.json.gz)

| Prompt tokens | Output tokens including prefill | 1B ms/token | 8B ms/token |
|---:|---:|---:|---:|
| 32 | 8 | 0.837 | 4.327 |
| 32 | 256 | 0.829 | 4.317 |
| 32 | 1,024 | 0.840 | 4.357 |
| 32 | 33 | 0.829 | 4.320 |
| 1,024 | 33 | 0.862 | 4.431 |
| 4,096 | 33 | 0.960 | 4.702 |
| 8,192 | 33 | 1.071 | 5.048 |
| 16,384 | 33 | 1.262 | 5.721 |
| 32,768 | 33 | 1.666 | 6.998 |
| 65,536 | 33 | 2.455 | 9.569 |
| 131,040 | 33 | 4.051 | 14.742 |

Both sessions reached the last KV position and then reproduced the original short-prompt continuation across three separate calls. The largest 8B prefill triggered a PyTorch allocator retry on the 80 GB H100 and completed. On the six short fixtures HF greedy agreement was 22/23 for 1B and 23/23 for 8B. At the 512-token prompt HF assigned tokens 27 and 319 identical BF16 logits of 7.46875 and chose 27. The advancing decoder produced 7.46875 and 7.5 respectively and chose 319.

### Earlier fixed-capacity measurements

H100 80 GB, BF16, batch one. Values are median GPU milliseconds per decode token across 81 shuffled rounds for 1B and 41 for 8B. The one-step inputs have context 256. A 32-step continuation spans contexts 225–256 and the static control replays context 256 each time.

| Model | Decode steps | Static graph | Exact generation | Stop on EOS |
|---|---:|---:|---:|---:|
| Llama 3.2 1B | 1 | 0.8273 | 0.8393 | 0.8534 |
| Llama 3.2 1B | 32 | 0.8168 | 0.8244 | 0.8296 |
| Llama 3.1 8B | 1 | 4.3715 | 4.3860 | 4.3868 |
| Llama 3.1 8B | 32 | 4.3643 | 4.3698 | 4.3625 |

After an 11-token prompt, 1B generated 1,025 post-prefill tokens at 0.8426 ms/token. After an 8,193-token prompt, 33 steps took 1.4882 ms/token. Both final tokens matched a full-context HF forward. At context 256, the first step's logits, token and appended KV matched the fixed WarpFactory graph bit for bit on both models. Across the six short fixtures HF and WarpFactory chose the same greedy token at 22/23 positions on 1B and 23/23 on 8B. At the differing 1B step both WarpFactory graphs chose token 91. [Raw timings and checks](../../experiments/warp_factory/results/inst-generation-h100.json.gz) · [Reproduction workflow](../workflows/warp-inst-validation.md)

## Progress-aware warp admission on H100

WarpFactory can control which physical warp cohorts enter a named instruction interval and the maximum number of K tiles one cohort can lead. The attention experiments order the FlashInfer-derived QK, online update or PV phase. The dense experiments order an operand decode, a 32-thread MMA issue, or the commit or retirement of a 128-thread WGMMA collective. The starting cohort and number of cohorts are independent of the arithmetic. Hopper still selects the SM and issues eligible warps. Software enforces a partial order inside a CTA. [Warp placement](../../experiments/warp_factory/llama/inst_warp_order.py) · [Approach catalog](../../experiments/warp_factory/inst-warp-order-approaches.json)

For a two-slot weight ring, PAWS supplies a different choice. The compiler follows the full-slot data edge from the CuTe bulk-copy warp to the MMA consumer warps, assigns initial task IDs of 0 and 1 and advances each ID per packet. Return credits protect reuse across iterations. At the contested boundary, producer packet (t+1) and consumer packet (t) have the same task ID. The compiler disassembles the free-running SM90 kernel and sums the remaining instruction delay fields on the ready path. For the 1B vocabulary projection it estimates 33 issue cycles for the loader after declaring the expected bytes and 306 for each consumer warp. The larger remaining delay favors the consumers when their data and warps are ready. These are static issue estimates. Variable memory latency is observed separately through the transaction barrier. PAWS in hardware arbitrates ready warps on every issue. The Hopper lowering samples at packet boundaries and enforces the decision with CTA-local barriers. [PAWS, sections IV–V](https://engineering.purdue.edu/tgrogers/publication/shen-micro-2026/shen-micro-2026.pdf) · [Compiler pass](../../experiments/warp_factory/llama/inst_progress.py) · [CuTe ring lowering](../../experiments/warp_factory/llama/inst_bulk_ring.py)

| Measured signal | Composition to compare | Cost or interaction |
|---|---|---|
| Loader has a reusable slot, consumers have reached the wait, and the packet is full | Give the ready role with the older task or longer remaining delay priority. Compare a strict grant with a one-way loader yield. | A strict grant holds consumers until the loader announces its choice. A one-way yield lets them proceed independently. |
| Consumers request incomplete packets and the early sample misses contention | Move sampling to transaction completion. Pair it with a control that waits for the same completion and always admits the producer first. | Waiting can reduce prefetch distance. The pair isolates the contribution of readiness-based priority. |
| A particular QK, softmax, decode or tensor interval exhibits cohort skew | Try a one-time counted named barrier, then a bounded lead only if skew persists across tiles. | The strict scope carries a live operand through private shared scratch. Serializing balanced cohorts reduces issue parallelism. |
| Skew crosses a CTA or grid | Keep PDL for an independent preload across a grid boundary. Use a ready queue for tiles with variable owners, or a cluster collective for a shared cross-CTA reduction. | CTA grants order local roles. These other mechanisms place or synchronize work at a different scope. |

In the 1B, batch-one, context-256 decode graph, nine instrumented replays counted 505,008 opportunities at each sample point. Both roles were ready at **0** early samples and **425,093 (84.2%)** samples after transfer completion. The vocabulary head retained its incoming PDL acquire. Uninstrumented timings used the same 100 macro kernels and 81 PDL edges. Fixed attention ordering cost up to 3.5 µs in paired medians across two prompts. Ordering Gate/Up cost 57.7–64.4 µs across 16 layers. Ordering the two WGMMA head collectives at commit or retirement gave no repeatable gain. [SASS intervals, readiness histograms and paired H100 replays](../../experiments/warp_factory/results/inst-warp-order-h100.json.gz)

After-completion priority beat the free-running ring by 4.19 and 3.68 µs on two 101-round holdouts. Against the control that waits for the same transfer, its paired gains were −0.13 and +0.13 µs. Two further 181-round comparisons against the selected full decoder gave +0.99 and −0.06 µs. The candidate medians were 0.82854 and 0.82739 ms, with the existing profile at 0.83005 and 0.82701 ms. A separate CUPTI-labelled run passed the full-prompt HF check and measured 0.88605 ms. The measured choice for this workload is the existing profile. The readiness trace identifies where priority can act. Promotion still depends on uninstrumented end-to-end comparisons. [Replay workflow](../workflows/warp-inst-validation.md#profile-progress-aware-warp-admission)

## Warp-specialized projection search on H100

WarpFactory lowers a contraction to independent 32-thread MMA instructions or to one 128-thread `wgmma.m64n8k16.rs` per four contiguous compute warps. Each physical action records its first warp, warp count, and collective width. The compiler assigns a single K instruction stream to one or more compute warpgroups. The packet layout fixes the number of stored K stripes. The separate `compute_groups` setting maps those stripes to physical groups in successive waves. A single group accumulates across all stripes in registers. Multiple groups combine their partials. In the archived two-group head placement, warps 0–3 and 4–7 handle independent K slices and warp 8 issues bulk weight transfers. The compiler builds the mainloop, its barriers, and the epilogue. The CuTe atom, the CuTe barrier and bulk-copy primitives, and the FlashInfer activation copy each have their own pinned source receipt. Lossless weight reconstruction remains project code. [Executable head instructions, assignments, sources and resource counts](../../experiments/warp_factory/results/inst-warpgroup-head-h100.json) · [Component sources](../../experiments/warp_factory/inst_component_sources.py)

The producer can start from an empty ring after activation readiness or prefill one or two slots of immutable weights before the incoming PDL acquire. A compute warp can also issue a single bounded bulk copy or preload decoded fragments into registers. Each ready slot waits for its transaction byte count. An empty slot is returned after its last warp register read. The compiler can share a normalized row across multiple MMA row groups, keep the rounded B operands in warp registers, split K across a cluster, or issue a successor's immutable weight hint from an earlier projection. Outgoing PDL release can move independently of incoming acquire. The search compares these costs on each workload. [CUTLASS producer and consumer body](https://github.com/NVIDIA/cutlass/blob/098de2a652cf8f00fd70b2df54051c7eccbb855a/include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized.hpp) · [Warp specialization and multistage copy](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/) · [VDCores load issue](../../include/dae/pipeline/ldwarp.cuh) · [Search families](../../experiments/warp_factory/inst-warpgroup-approaches.json)

On Llama 3.2 1B, B1, context 256, 16 randomized screens tested 91 distinct alternative schedules. Every timed candidate matched the Hugging Face greedy token and passed the logits, normalized hidden state, KV and replay checks. The fastest gate/up WGMMA in the five-way gate screen took 0.85750 ms for the full decoder, against 0.84515 ms for the incumbent. A dedicated B load warp with a K-major WGMMA head reached 0.83325 ms against 0.83197 ms in its own screen. The H100 primitive checks compared every live output column exactly at B1, B3, and B8. The compiled binary contains HMMA, HGMMA, LDGSTS and UBLKCP instructions. [Raw randomized samples, SASS counts, CUPTI and HF checks](../../experiments/warp_factory/results/inst-warpgroup-h100.json.gz)

The final three-way comparison ran both fixtures sequentially on one H100 allocation with 81 randomized replays per fixture. Each cell is full-decoder median latency in milliseconds.

| 1B held-out fixture | Incumbent MMA | Later gate/up PDL release | WGMMA head with one load warp |
|---|---:|---:|---:|
| 2003203 | 0.82861 | 0.82995 | 0.83078 |
| 2003204 | 0.82797 | 0.82928 | 0.83018 |

The automatic observe/optimize run confirmed the later release in its second search round and qualified it on one of its two held-out fixtures. The installed profile retains the incumbent. A separate current-compiler 8B check measured 4.3107 ms with full-reference verification. [Rerun instructions](../workflows/warp-inst-validation.md) · [Measured studies and qualification](../../experiments/warp_factory/results/inst-warpgroup-h100.json.gz)

### Fused and PDL-split preloads at the RMS→Gate/Up boundary

On H100, Llama 3.2 1B with one active token and context 256, the fused macro performs RMS normalization in each output CTA. The split launches a separate RMS grid and lets Gate/Up preload immutable weights before it acquires the row. The fused macro also has an incoming PDL edge from Out. A third fused placement issues after that acquire and before local RMS. Moving the same per-lane L2 hint from just after RMS to just before RMS saved 5.38 and 5.41 µs per decoder replay on two prompts. This measures the local opportunity across 16 layers. Moving the hint all the way to kernel entry saved 18.66 and 16.29 µs against the same late control. The corresponding early-vs-late gains for the split were 8.13 and 9.09 µs.

| Gate weight delivery | Fused, early (ms) | Fused, row ready (ms) | PDL split, early (ms) | PDL split, row ready (ms) |
|---|---:|---:|---:|---:|
| MMA, per-lane L2 hint | 0.82630 | 0.84336 | 0.84042 | 0.84906 |
| MMA, 1,536-byte bulk copy per CTA | 0.86896 | 0.87376 | 0.87939 | 0.88765 |
| Two WGMMA groups, 12,288-byte first ring slot per CTA | 0.92637 | 0.93600 | 0.89101 | 0.90291 |

Cells are full-decoder medians over 81 interleaved replays of fixture 2003204. Fixture 2003203 gave the same partition preference in each row. The fused graph had 100 nodes and the split had 116. Both direct loads and shared-memory preload were slower than the incumbent fused L2 hint on the MMA path. SASS places the early copy or hint before `ACQBULK` and the fused late one after the RMS reciprocal square root. CUPTI recorded overlap at all 16 norm→gate PDL edges in the traced split graphs. The fixed two-stripe WGMMA ring used the same typed instruction sequence for one and two compute groups. With an early PDL-split preload the one-group placement took 0.99293 ms and two groups took 0.89101 ms. The archive includes paired samples, numerical checks, compiled placements, binary markers and full traces. [Measurement archive](../../experiments/warp_factory/results/inst-preload-cut-h100.json.gz) · [Replay procedure](../workflows/warp-inst-validation.md)

The earlier producer-side experiment issued hints for its successor's weights from an upstream projection. On the 100-node 1B schedule, the control emitted zero upstream hints at Gate/Up. Adding 1, 4, or 8 MiB increased decoder time from 0.83491 ms to 0.83613, 0.85066, or 0.86512 ms. The consumer's own small first-packet hint remained enabled throughout. In an earlier 8B, B8 rotary→attention→Out schedule, the producer-side hint covered 20% of the Out weights and saved 13.44 µs on the paired holdout. [1B producer-prefetch study](../../experiments/warp_factory/results/inst-warpgroup-h100.json.gz) · [8B rotary prefetch](../../experiments/warp_factory/results/rotary-prefetch-h100.json)

## Profile-guided single-token schedule

The H100 profile for Llama 3.2 1B, batch 1 and context 256 compiles 1,678 logical warp instructions into 100 macro launches. The partitioner follows the normalized SSA row to its consumers and checks external users and exported values before eliding its global publication. It combines the four normalization instructions with 16 QKV and 16 gate/up projections. Each CTA normalizes into shared memory, each consuming warp reduces the warp sums into a register, and four lanes share each QKV output-column reduction. The final normalized hidden state remains available to the caller. Down projections retain the two-CTA DSM split-K reduction.

| H100 decode comparison | Control, ms | Selected, ms | Latency reduction |
|---|---:|---:|---:|
| 1B, held-out seed 1003203, previous 131-launch schedule | 0.85629 | 0.83197 | 2.84% |
| 1B, held-out seed 1003204, previous 131-launch schedule | 0.85386 | 0.83213 | 2.54% |
| 1B, seed 791, native VDCores | 1.3347 | 0.8304 | 37.78% |
| 8B, seed 791, native VDCores | 5.7480 | 4.3200 | 24.84% |

The held-out medians use 81 uninstrumented CUDA graph replays per schedule and prompt after seven warmups, randomized within each round. The paired median gains were 24.26 and 21.54 µs, with one-sided bootstrap lower bounds of 23.42 and 19.87 µs. Both held-out prompts passed cached and full-prompt HF comparisons for greedy token, all logits, normalized hidden state and appended K/V. On an additional seed, 1001689, full-prompt HF tied tokens 83 and 198 and returned 83. Cached HF, the previous schedule and the selected schedule returned 198. The strict full-prompt greedy check failed for both schedules on that seed. [Search receipts](../../experiments/warp_factory/results/inst-evolution-h100.json.gz) · [Additional experiments and paired native receipts](../../experiments/warp_factory/results/inst-evolution-checks-h100.json.gz)

The release search tested 28 proposals across four observation rounds. A trace of the selected graph showed overlapping intervals on 80 of 81 PDL edges. In a matched round against 0.84118 ms, a 16-CTA DSM attention merge took 0.85814 ms, a four-bank global ready queue took 0.97952 ms, and using ordinary CUDA ordering for the gate/up consumer took 0.86899 ms. The cluster merge and queue both lowered the graph to 84 launches. A separate regression exercised 2-, 4-, 8- and 16-CTA reductions and broadcasts between ordinary kernels, with fresh input on each replay. [Per-trial profile, approach and tradeoff](../../experiments/warp_factory/results/inst-evolution-h100.md) · [Reproduction and proposer contract](../workflows/warp-inst-validation.md)

## Previous 131-launch 1B schedule on H100

The previous schedule for Llama 3.2 1B, batch 1 and context 256 runs in **0.8573 and 0.8562 ms** on two prompt seeds. The previous frozen warp-instruction plan took **0.9259 and 0.9260 ms** in the same randomized comparisons. Each median covers 61 timed graph replays per candidate after ten warmups. Timing includes embedding, 16 decoder layers and their KV appends, all logits and on-device greedy selection. The 255-token prefix, checkpoint packing, compilation and graph capture precede timing. The two held-out medians are 6–7 µs above 0.850 ms. [Measured schedules and holdouts](../../experiments/warp_factory/results/inst-single-h100.json.gz)

| Checkpoint and prompt seed | Recompiled graph, ms | Native VDCores, ms | Latency reduction |
|---|---:|---:|---:|
| 1B, 791 | 0.8635 | 1.3359 | 35.4% |
| 8B, 791 | 4.3102 | 5.7417 | 24.9% |

These separate runs used the normal model entry point and the same H100 and physical KV prefix within each pair. The 1B compiler also measured 0.8541 ms on seed 1699 through that entry point. Both 1B prompts and the 8B prompt matched the cached and full-prompt HF greedy outputs, with full logits, normalized hidden state and every layer's newly written K/V checked. This tuning pass targeted 1B. The 8B run exercised the same compiler with its existing 8B calibration. [Qualification records](../../experiments/warp_factory/results/inst-single-h100.json.gz)

The compiler selected 131 launches for 1,678 logical 1B instructions. It maps the attention CTA onto 16 lanes across each head, two heads and 16 position groups, with two positions per group. Eight compute warps issue 16 K steps per gate tile. Sixty-four additional CTAs in the upstream normalization launch prefetch 1 MiB of immutable gate packets into L2. The down projection reduces two K partitions through distributed shared memory inside a CTA cluster, saving one global collector launch per layer. CUDA chooses physical SM IDs. The compiler chooses CTA geometry, worker count, tile order, cluster geometry and queue assignments. Erasing provenance, renaming operands and moving 1,665 instructions through a different legal topological order preserved the selected partition. [Compiler profile](../../experiments/warp_factory/results/inst-schedule-h100.json) · [Partition regression](../../experiments/warp_factory/inst_partition_check.py)

The same instruction IR lowers to offline register schedules, a two-slot shared-memory packet pipeline with a dedicated loader warp, and persistent worker grids with one or more global ready FIFOs. Queue producers release completed tiles and workers claim or steal successor tiles. A worker can choose its home FIFO from its CTA rank or its physical SM ID. A configurable subset of SMs can prefer source tiles and switch to ready successors when the source runs dry. The compiler supports chunk-to-merge and score-to-PV-to-merge attention cuts, plus arbitrary connected same-tile DAGs of supported BF16 lane operations, including fork, join and explicit completion operands. Each worker returns to the scheduler after publishing. A single resident worker can drain the graph. Timestamped tests changed inputs and poisoned outputs on every replay, checked every dependency and compared all outputs bit for bit against offline execution. On the two-request, 247-position attention test, a median 29.5 of 32 merge tasks overlapped unrelated producer work on other SMs. [Queue implementation](../../experiments/warp_factory/inst_ready.cuh) · [Tile audit](../../experiments/warp_factory/inst_ready_check.py) · [ThunderKittens worker scheduling](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main) · [DeepGEMM dynamic task dispatch](https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_moe.cuh)

| Matched 1B scheduling experiment | Control, ms | Alternative, ms |
|---|---:|---:|
| Offline attention cut vs. device queue (132 workers, eight SM-selected FIFOs, six of eight SM groups favor producers) | 0.8679 | 1.0259 |
| Direct register packet delivery vs. gate shared-memory pipeline (four compute warps plus loader) | 0.8773 | 0.9136 |
| Offline tile grid vs. 132 persistent CTAs for gate and head | 0.8726 | 1.3609 |
| Selected schedule with PDL vs. the same cuts, placement and prefetch under ordinary CUDA ordering | 0.8570 | 0.9403 |

The last comparison holds the other scheduling decisions fixed. The selected graph had 113 programmatic dependencies. A separate CUPTI replay recorded intersecting producer/consumer intervals on 112 of them and a kernel span of 845.981 µs. The CUDA-event holdouts above measure full graph replay latency. The tuner searches ordered axes of schedule changes and selects from candidates that pass numerical checks. The source DAG, including explicit completion operands, constrains every lowering. [Search space](../../experiments/warp_factory/results/inst-search-1b.json) · [Optimizer](../../experiments/warp_factory/inst_tune.py) · [Replay workflow](../workflows/warp-inst-validation.md)

## Earlier paired sweep across batch sizes

Both Llama models ran through the warp-instruction compiler while its instruction selection, partitioner and CUDA emitters were being developed. The model frontend emits one flat SSA graph per decode step. The compiler chooses executable groups of instructions, layouts and synchronization. The runtime binds their arguments to the checkpoint, generates CUDA, and captures the selected launches. Each timed result identifies its input program, frozen plan, CUDA libraries and graph edges. [Frontend](../../experiments/warp_factory/inst_ir.py) · [Compiler](../../experiments/warp_factory/inst_compiler.py) · [Runtime](../../experiments/warp_factory/inst_runtime.py) · [Replay workflow](../workflows/warp-inst-validation.md)

### Matched H100 timings

These are median milliseconds for one BF16 decode step at context 256, from embedding through every layer's KV append, final normalization, all 128,256 logits and greedy selection. Each native VDCores / compiled pair used the same physical H100, checkpoint, token IDs and byte-identical prefix. The timed workload starts with 255 tokens already cached. The harness performs packing, compilation, prefill and capture before timing. Each median covers 21 replays after four warmups. [Paired results](../../experiments/warp_factory/results/inst-paired-h100.json) · [Native samples](../../experiments/warp_factory/results/inst-native-h100.json.gz) · [Compiled samples and binary hashes](../../experiments/warp_factory/results/inst-generated-h100.json.gz)

| Batch | 1B native ms | 1B compiled ms | 1B reduction | 8B native ms | 8B compiled ms | 8B reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.3362 | 0.9149 | 31.53% | 5.7204 | 4.3140 | 24.59% |
| 2 | 1.3348 | 1.0149 | 23.96% | 5.7878 | 4.4114 | 23.78% |
| 3 | 1.3327 | 0.9943 | 25.40% | 5.7532 | 4.5046 | 21.70% |
| 4 | 1.3378 | 1.0303 | 22.98% | 5.7555 | 4.5355 | 21.20% |
| 5 | 1.3452 | 1.0298 | 23.45% | 5.7988 | 4.5263 | 21.94% |
| 6 | 1.3364 | 1.0188 | 23.77% | 5.7506 | 4.5247 | 21.32% |
| 7 | 1.3330 | 1.0161 | 23.78% | 5.7505 | 4.5252 | 21.31% |
| 8 | 1.3367 | 0.9923 | 25.77% | 5.8450 | 4.5172 | 22.72% |

Llama 3.2 1B used a physical tile equal to the active batch. Llama 3.1 8B used physical tiles of 1, 2, 3, 8, 8, 8, 8 and 8 for active batches 1–8. The default model entry point selects the physical width by matching screened workload geometry and recompiles the warp instructions at that width. The inactive rows in a larger tile execute the graph and are included in its latency. The selected 1B plans contain 131–147 launches and 16 captured PDL edges. The selected 8B plans contain 259–291 launches and 32 captured PDL edges. [Placement trials](../../experiments/warp_factory/results/inst-placement-h100.json.gz) · [All 16 executable frozen plans](../../experiments/warp_factory/results/inst-plans-h100.tar.gz)

All 400 compiled replays passed the token and numerical checks. The native baselines passed all checks on 200/200 1B and 159/200 8B replays. Restricting native medians to their fully qualified timed samples gives 21.29–24.59% lower 8B latency. On a second prompt seed, the frozen plans produced the same greedy IDs as both cached and full-prompt Hugging Face inference on all 96 replays. A separate rebuild compiled all 16 instruction graphs again at the selected tile sizes. Every partition and implementation choice matched the measured plans, and all 160 rebuild replays passed. The rebuild used updated emitter code and a separately allocated H100. [Second prompt](../../experiments/warp_factory/results/inst-seed1699-h100.json.gz) · [Rebuilt runs](../../experiments/warp_factory/results/inst-rebuilt-h100.json.gz)

### What determines a partition

The Llama 1B and 8B IRs contain 1,678 and 3,326 static warp instructions, respectively. Tile and K-loop extents determine their dynamic work. The compiler matches instruction opcodes, operands, tile shapes and observable outputs. It searches over connected instruction sets, including noncontiguous sets. Each search state records covered instructions, live physical layouts and the previous producer's early-release capability. Candidate costs combine measured dense implementations with estimates for unmeasured implementations and boundaries. The optimum is relative to that finite set of executable lowerings and costs. The checkpoint binding and donor labels carry no partition constraints. [Operand graph](../../experiments/warp_factory/inst_graph.py) · [Partition search](../../experiments/warp_factory/inst_partition.py) · [Calibration](../../experiments/warp_factory/inst_costs.py)

For example, the search can join an embedding gather with RMSNorm while preserving both outputs, split attention after online softmax or PV, keep BF16 rounding and residual addition with the MMA or put them in a separate launch, feed the split-K collector into normalization, and emit argmax pairs directly from retiring projection registers. It can also fuse a connected elementwise DAG with multiple exported results or divide it between producer and consumer warps. Deliberately erasing donor metadata, renaming every value and randomly reordering independent instructions moved 1,665 instructions in 1B and 3,311 in 8B. The test compares group membership in the original instruction identities, placement choices and estimated total cost. [Partition regression](../../experiments/warp_factory/inst_partition_check.py) · [Results](../../experiments/warp_factory/results/inst-partition-h100.json.gz)

Dependencies name values and map producer tiles to consumer tiles. A pure execution dependency names a completion token. Same-tile completion can use a CTA-local word and warp synchronization or a bounded producer/consumer queue. A whole-grid completion can become an ordinary ordered CUDA launch. Other implementations use global partials and an atomic last-arriver counter, or permit programmatic dependent launch with independent preloads. The live work queue distributes tiles with a global cursor. A separate acquire/release handoff publishes reduction results. Explicit tokens survive even when a producer exports no numerical value. Device binary checks cover producer arithmetic, local publication and consumption. CUDA graph inspection verifies ordinary and programmatic edges. [IR example](../../experiments/warp_factory/examples/order-token.json) · [Dependency lowering](../../experiments/warp_factory/inst_dependencies.py) · [Captured PDL check](../../experiments/warp_factory/results/inst-dense-pdl-h100.json)

### Recomposition from production kernels

FlashInfer supplies the RMSNorm and attention math, vLLM supplies the SiLU expression, and ATen supplies gather and argmax semantics. A selectable sampler calls the installed ATen reduction body directly. Each implementation declares its inputs, outputs, precision and legal storage at a cut. The pinned source provenance distinguishes original device calls from shape-specialized adaptations. [Donor provenance and component inventory](../../experiments/warp_factory/inst_donors/README.md) · [ATen device reduction](../../experiments/warp_factory/inst_aten.cuh)

A fresh compile of four normalization instructions ran **1.148–1.173×** faster than the original FlashInfer RMSNorm kernel and dispatcher. Adding the gather instruction produced one macro that kept both gathered and normalized rows live and ran **2.062–3.645×** faster than ATen gather followed by FlashInfer RMSNorm. Both ranges cover batches 1 and 8 at widths 2,048 and 4,096. Every BF16 output word matched across 12 changing inputs per shape. The timings measure warmed CUDA graph execution. [Rerunnable comparison](../../experiments/warp_factory/inst_recompose_check.py) · [Measurements, chosen partitions and hashes](../../experiments/warp_factory/results/inst-recompose-h100.json)

The vLLM-style SiLU and BF16 multiply compose at 1.66–1.70× the speed of the two ATen kernels. At 128,256 classes, the sampler using ATen's original lane comparator took 4.67 µs at B1 and 5.99 µs at B8, versus 27.30 and 27.55 µs for the full ATen dispatcher. At width nine the dispatcher was faster. cuDNN also won the isolated B8 attention comparison. These are shape-specific measurements. [Donor timings](../../experiments/warp_factory/results/inst-donors-h100.json) · [ATen argmax timings](../../experiments/warp_factory/results/inst-aten-h100.json)

## Earlier kernel-centric experiment

WarpFactory starts with tile jobs and binds their compute, storage and dependency implementation before launch or on the GPU. This branch tests BF16 Llama 3.1 8B decode at context 256, including the current token, on one 132-SM H100 80GB HBM3. A step starts at embedding lookup and ends after KV publication, logits and greedy token selection. Each active request supplies its own 255-token prefix and current ID. The target is a 15% latency reduction at each batch size from one through eight.

### Earlier matched full-step result

WarpFactory cleared the 15% latency-reduction target at every batch size. The graph makes 32 programmatic Gate/Up dependencies, selects an attention shape by batch, and delivers every dense weight losslessly in the MMA register order. The comparison below is a fresh, reverse-batch-order run of a frozen policy. Each median covers 21 timed replays after three warmups. A separately rebuilt native workload used the same checkpoint, physical H100, input IDs and byte-identical prefilled KV tensors. The direct-logit comparison spans all 128,256 output classes for every active row.

| Batch | Native VDCores ms | WarpFactory ms | 15% target ms | Latency reduction | Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.7347 | 4.4821 | 4.8745 | 21.84% | 1.279× |
| 2 | 5.7502 | 4.6387 | 4.8877 | 19.33% | 1.240× |
| 3 | 5.7739 | 4.6867 | 4.9078 | 18.83% | 1.232× |
| 4 | 5.7344 | 4.7312 | 4.8742 | 17.49% | 1.212× |
| 5 | 5.7636 | 4.7916 | 4.8990 | 16.86% | 1.203× |
| 6 | 5.7579 | 4.7741 | 4.8942 | 17.08% | 1.206× |
| 7 | 5.7520 | 4.7999 | 4.8892 | 16.55% | 1.198× |
| 8 | 5.7233 | 4.8155 | 4.8648 | 15.86% | 1.189× |

All 192 held-out steps returned every active Hugging Face greedy ID. A separate 192-step run also checked that the full logits, final normalized hidden state and all 32 appended KV entries reproduced bit for bit across replays. On this fixture the worst per-request relative mean absolute errors across both runs were 0.46% for logits and 1.09% for the normalized state. Native VDCores agreed with its own logits on every held-out step and with every active HF token on 180/192 steps. [Complete plan](../../experiments/warp_factory/results/selected-policy-h100.json) · [Native holdout](../../experiments/warp_factory/results/native-holdout-h100.json.gz) · [Candidate holdout](../../experiments/warp_factory/results/selected-holdout-h100.json.gz) · [Numerical and replay witnesses](../../experiments/warp_factory/results/selected-audit-h100.json.gz) · [Comparison](../../experiments/warp_factory/results/comparison-h100.json)

A second prompt set exposed a rounding-sensitive decision. The staged VDCores BF16 normalization selected token 261 for request zero at B1, B4 and B8. Hugging Face selected 198, including an exact tie at B1 and B4. Native VDCores alternated between the two tokens. The upstream FlashInfer FP32 normalization resolved the disagreement. A 256-thread implementation of that arithmetic, with one final BF16 rounding after applying the affine weight, retained the speed target. On the second fixture the selected graph matched every active HF token on all 192 warmup and timed steps and repeated its full logits, final normalized state and 32 KV writes bit for bit. Its worst per-request relative errors were 0.65% for logits and 2.01% for the normalized state. A separate 32-case primitive check compared both output layouts across zero, small, normal and large inputs. [Precision checks, both prompt sets and native replay samples](../../experiments/warp_factory/results/precision-h100.json.gz) · [Earlier BF16 policy](../../experiments/warp_factory/results/staged-bf16-policy-h100.json)

### How the selected step assigns work

- A 256-thread CTA normalizes each 4,096-element hidden row. Each thread loads 16 BF16 activations and affine weights, accumulates in FP32 and rounds once at the output. The geometry can write either a contiguous row or the next MMA instruction’s B operand layout directly. A grouped QKV matrix action runs next. A 16-row MMA tile traverses K with eight warps. The Out and Down projections use one or two K partitions according to batch. Split plans publish FP32 partials and sum them in a fixed order before rounding and adding the BF16 residual.
- The FlashInfer action family consumes the packed QKV projection, applies RoPE, appends current K/V, computes local online-softmax states, and merges them. The selected shapes divide a head over 16 lanes and use four groups along the KV-position dimension. B1–4 assign eight positions per group and B5–8 assign 16. The group that owns the current position publishes K/V. This permits the other groups to consume the immutable prefix concurrently.
- A separate post-attention RMS producer triggers the dependent Gate/Up grid. Its four-warp CTAs (eight at B1) preload immutable weights before acquiring normalized activations. Gate and Up fragments for the same channel retire in the same lane. The lane applies SiLU and multiply. For B2–8 it writes directly in the next Down warp’s MMA operand order. At B6–8 the norm likewise produces Gate’s operand order. The fixed 4096-wide K dimension permits eight fragments of lookahead. Gate geometry was screened against all 32 real layer matrices. [Gate calibration](../../experiments/warp_factory/results/gate-layer-calibration-h100.json.gz) · [Qualification](../../experiments/warp_factory/results/gate-layer-qualification-h100.json.gz)
- Every weight packet covers four successive K actions. Common data uses three coalesced 128-bit loads per lane. A rare eight-word lane reads its exact original BF16 data from a sparse side buffer. All prepared roles together use 11,278,718,976 bytes versus 15,009,316,864 dense bytes. The independent checker decoded every one of the checkpoint’s 7,504,658,432 projection words directly against its source row and column. It additionally verified the second Gate warp geometry, giving 11,262,754,816 comparisons over 161 grouped formations with zero mismatched lane fragments. [GPU proof](../../experiments/warp_factory/results/weights-verified-h100.json.gz) · [Corpus census](../../experiments/warp_factory/results/packed-repair-census.json)
- The head computes the entire vocabulary. A 1,024-entry tiled reduction publishes a value/index pair and a second reduction emits the first greedy index. At B8 the 1,024-entry implementation measured 5.60 µs versus 27.42 µs for installed torch.argmax on the actual vocabulary width. Checks include ties across tiles, signed zeros, all negative infinity, NaNs and an unaligned tail. [Reduction checks](../../experiments/warp_factory/results/parallel-argmax-h100.json.gz)

Two full-step ablations retained identical logits, normalized state and every appended KV word. Replacing lane fallback with a whole-tile fallback measured 4.736/5.048 ms at B1/B8. Replacing the 32 PDL edges with ordinary graph ordering yielded 4.507/4.856 ms. The full-model gain combines action implementation, weight delivery and scheduling. [Ablations](../../experiments/warp_factory/results/selected-ablations-h100.json.gz)

The native specializer accepts the original per-SM compute lists. The experimental graph compiler currently spells out the Llama dependency graph and searches supported implementations and transports. Its measurements establish the best qualified plans among the configurations tested on this H100. Placement and cost estimates for other architectures, cache lengths and workloads require their own measurements. Weight preparation, prefill, compilation and graph capture are offline costs in this decode measurement.

## Earlier baseline qualification

The main-branch demo checks request zero and fixes the GEMV tile width at eight. The research harness supplies independent embeddings and prefixes, clears live split-K partial rows each layer and launches attention for active requests. Both attention tensor-map builders now cover the physical range of the collapsed request/head coordinate. Previously that coordinate exceeded its declared extent after request zero. On the initial B8 run, later requests had 19–40% relative logit error against Hugging Face. The corrected B8 smoke run measured at most 1.22% over four replays. The BF16 checkpoint revision is `a2856192dd7c25b842431f39c179a6c2c2f627d1`.

CUDA events enclose the complete kernel. The app's compute timer is also saved. Each batch has three warmups and eleven timed replays. Full-vocabulary relative mean absolute error divides the mean absolute difference by the mean absolute reference logits for each request. An exact replay matches all active reference token IDs.

| Batch | VDCores median ms | Target ms | Exact timed replays | Worst row logit error, all replays |
|---:|---:|---:|---:|---:|
| 1 | 5.7471 | 4.8850 | 11/11 | 0.59% |
| 2 | 5.7321 | 4.8723 | 11/11 | 0.77% |
| 3 | 5.7360 | 4.8756 | 11/11 | 1.04% |
| 4 | 5.7666 | 4.9016 | 10/11 | 0.74% |
| 5 | 5.8065 | 4.9355 | 10/11 | 1.16% |
| 6 | 5.7261 | 4.8672 | 11/11 | 2.25% |
| 7 | 5.7812 | 4.9140 | 9/11 | 1.31% |
| 8 | 5.8176 | 4.9450 | 8/11 | 2.38% |

Three of the 112 warmup and timed launches returned a different greedy index from PyTorch argmax on their own logits. The raw baseline includes every replay. [Baseline measurements](../../experiments/warp_factory/results/vdcores-h100.json)

## Model execution and dispatch

The compute specializer consumes the placed VDCores instruction list for each CTA. It deduplicates CTA programs and emits direct calls with constant operands into the same warp handlers. The memory interpreter, dynamic shared slots, ready queues, TMA issuing warps, and per-layer global barriers still run. This is a mixed static/dynamic megakernel. Its outlined calls lost time at all eight batch sizes. The pure graph executor independently groups Q/K/V and Gate/Up jobs, chooses a K partition count and warp count per projection, and can keep the residual in the tile epilogue. The cooperative-grid executor reuses its projection, RoPE, normalization, gate and attention actions across all 32 layers in a single launch. [Compute specialization](../../experiments/warp_factory/specialize.py) · [Model compiler](../../experiments/warp_factory/llama/executor.py)

A second VDCores baseline orders each layer's split-K buffer clears and gives reductions a consistent first-index tie rule and scratch lifetime. Before the change, a native stress test exposed stale partials when a reader warp was delayed. The following VDCores and outlined results use those repairs. All 224 native/outlined calls agreed with the argmax of their own logits. Comparisons use a 255-token seed and one decode step; the original candidate graphs use HF's dynamic prefill cache and these native trials use the static prefill cache. Later matched trials also fingerprint the physical prefix data after undoing VDCores' key permutation.

| Batch | VDCores ms | Outlined compute ms | Graph with cuBLAS ms | Graph with warp MMA ms | Lossless packed graph ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.754 | 6.556 | 6.548 | 6.339 | 5.746 |
| 2 | 5.740 | 6.755 | 6.582 | 6.704 | 5.790 |
| 3 | 5.780 | 6.650 | 6.617 | 6.737 | 5.845 |
| 4 | 5.777 | 6.697 | 6.635 | 6.786 | 5.904 |
| 5 | 5.703 | 6.619 | 6.700 | 6.835 | 5.960 |
| 6 | 5.727 | 6.705 | 6.726 | 6.869 | 6.029 |
| 7 | 5.782 | 6.522 | 6.745 | 6.925 | 6.087 |
| 8 | 5.711 | 6.690 | 6.784 | 6.731 | 6.157 |

The three graph columns use the same chunked FlashInfer actions. All of their measured requests produced the reference tokens. The cooperative kernel with local attention measured 7.048/7.093 ms at B1/B8, compared to 7.069/7.323 ms for the equivalent separate graph at those endpoints. [Dispatch replays](../../experiments/warp_factory/results/dispatch-h100.json) · [Graph and megakernel measurements](../../experiments/warp_factory/llama/measurements.json)

## Production kernel decomposition

Source snapshot on 2026-12-10. Release pins are vLLM 0.35.0, PyTorch 2.15.0, FlashInfer 0.7.6.post1 and CUTLASS 4.9.0. vLLM builds its own FlashAttention fork at `1b32c5c`. DeepGEMM scheduling below uses upstream commit `09e7d8e` (2026-11-26). These source traces establish which variants are eligible and how they work. Identifying the kernel in a particular serving run requires its launch trace. [vLLM FlashAttention build pin](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/cmake/external_projects/vllm_flash_attn.cmake#L24-L46)

An action is one tile operation with explicit operands, output, participating lanes, and resource lifetime. A warp may issue an action alone, or several warps may have to execute it together. A reusable implementation also specifies lane-to-element map, vector alignment, accumulator type, storage layout, addressing/strides, completion event and when each input becomes reusable. An action that leaves live register fragments pins the next consumer to their owners. A `__syncthreads()` in an unchanged body requires participation from the entire CTA. The composer can place that body in its own CTA or select a variant with narrower barriers. It must account for `threadIdx`, `blockDim`, named barrier IDs and expected arrivals when embedding a body. This excludes directly inlining arbitrary whole CUDA kernels.

### What runs in a Llama serving stack

- vLLM's Llama model calls packed QKV projection, splits Q/K/V, applies RoPE, calls attention, then applies the output projection. Its MLP calls a packed gate/up projection, SiLU-and-multiply and the down projection. Fused residual-add/RMSNorm produces both the updated residual and normalized hidden state. These boundaries identify all operands a composition must preserve. [Attention and MLP](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/llama.py#L95-L122) · [QKV through output projection](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/llama.py#L225-L235) · [Decoder and residual](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/llama.py#L308-L332)
- On Hopper, for ordinary CUDA BF16 unquantized linear with automatic backend selection, vLLM's skinny plan table has no SM90 entry. Dispatch falls through to `F.linear`. PyTorch's bias-free linear calls matmul with transposed weight. Its 2D CUDA matrix multiply uses the BLAS dispatch, with BF16 cuBLAS or cuBLASLt implementations depending on backend and eligibility. The open PyTorch source stops at the library call. A WarpFactory dense action implemented with CUTLASS or the repo's own math is a named alternative implementation; its warp shape cannot be attributed to the vendor binary selected by PyTorch. [vLLM dispatch](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/utils.py#L637-L708) · [Hardware plans](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py#L481-L502) · [ATen linear](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/aten/src/ATen/native/Linear.cpp#L107-L140) · [CUDA mm](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/aten/src/ATen/native/cuda/Blas.cpp#L856-L871) · [BF16 BLAS dispatch](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/aten/src/ATen/cuda/CUDABlas.cpp#L1374-L1387)
- For ordinary causal text attention on SM90, vLLM tries FlashAttention first and selects FA3 if supported. On SM100, FlashInfer leads the causal priority list. Selecting FlashInfer on Hopper enables XQA for eligible GQA when available/enabled and head size is a supported multiple of 16 through 256. DCP excludes XQA. Native FlashInfer paged decode and the XQA API are separate paths. Head ratio 32:8 and head size 128 satisfy these shape checks for Llama. [Platform priority](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/platforms/cuda.py#L155-L180) · [FA version](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/fa_utils.py#L70-L132) · [FlashInfer eligibility](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/flashinfer.py#L1154-L1204) · [Actual native and XQA calls](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/flashinfer.py#L3051-L3166)

### Source-backed tile actions

| Kernel and tile | Participants and action chain | Constraint on composition |
|---|---|---|
| CUTLASS SM90 BF16-capable cooperative GEMM, one output tile through K | A producer warp acquires an empty stage. One elected lane issues TMA A and B into layout-specific shared tiles. A four-warp GMMA group waits for ready, issues MMA, commits and drains outstanding groups. The cooperative schedule can assign two math groups. Epilogue converts/stores register fragments. | A ready barrier carries the expected byte count. The producer may overwrite a ring stage only after the final asynchronous matrix read has retired. A K slice in flight pins shared operands and the accumulator. [Collective](https://github.com/NVIDIA/cutlass/blob/0383f97e16189dd5872503395e2f9be7dcf26c3f/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp#L367-L398) · [GMMA retirement](https://github.com/NVIDIA/cutlass/blob/0383f97e16189dd5872503395e2f9be7dcf26c3f/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp#L529-L575) · [Role geometry](https://github.com/NVIDIA/cutlass/blob/0383f97e16189dd5872503395e2f9be7dcf26c3f/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp#L115-L137) |
| vLLM CuTe skinny BF16 linear, tile of output channels and tokens | Each lane loads vectors of BF16 weights and activations. It reuses weights across rows and accumulates FP32 dot products. Warp reduction, one FP32 partial per warp per output, CTA barrier, final reduction and BF16 output follow. Tuned shapes depend on architecture, K alignment, row stride and batch. | With the prefetch variant, constant weights can load before the PDL wait. Activation loads must follow the wait. Static K, block size, vector width and outputs per CTA form one implementation contract. SM100 has an explicit packed QKV-sized `(6144,4096)` plan for B1/B2. [Kernel](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/kernels/linear/cute_dsl/_skinny_gemm.py#L138-L251) · [Shape plans](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py#L199-L224) |
| CUDA PyTorch SiLU / vLLM and FlashInfer SwiGLU, channel vector | ATen's SiLU applies a scalar activation through TensorIterator. In the production gate kernel vLLM or FlashInfer loads corresponding gate/up vectors, computes SiLU and multiply, writes a vector. A warp's channel tile is independent when both halves are ready. | Preserve BF16 conversion points and vector-tail handling. Pair the right gate and up tile even when the producer used packed channels. A consumer in another CTA needs a global value and publication; a local epilogue can use a layout-compatible register/shared tile. [PyTorch](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/aten/src/ATen/native/cuda/ActivationSiluKernel.cu#L23-L36) · [vLLM activation](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/csrc/activation_kernels.cu#L105-L158) · [FlashInfer activation](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/activation.cuh#L37-L64) |
| FlashInfer RMSNorm, one hidden row | Lanes form FP32 sum-of-squares, warp shuffles reduce, lane 0 of each warp stores a partial. A CTA barrier hands partials to warp 0. A second barrier publishes the scalar for all warps to scale input by reciprocal RMS and gamma. vLLM's CUDA fused residual variant additionally writes the updated residual before normalization. | Residual output dtype and the value used for the FP32 sum are separate parts of the math contract. A shard-local reduction can fuse upstream. Scaling must wait for all channel shards of that row. FlashInfer also has one-warp-per-head Q/K RMSNorm, a distinct useful granularity. [FlashInfer row](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/norm.cuh#L65-L144) · [Per-head variant](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/norm.cuh#L303-L371) · [vLLM fused residual](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/csrc/layernorm_kernels.cu#L110-L173) |
| RoPE and paged KV publication, one head slice at one position | FlashInfer loads a rotation pair and cached sin/cos, rotates Q or K and stores. vLLM's cache kernel maps a valid token slot to physical page/offset, vector-copies K and V, and skips padded slots. The head-contiguous and strided paths differ. | Pairing is adjacent or half-split depending on layout. The repo permutes projection weights to interleaved RoPE. Feeding the wrong rotation pairing changes model outputs. Readiness for KV must distinguish page, head, token, and decode iteration. [FlashInfer pair layouts](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/pos_enc.cuh#L298-L345) · [vLLM KV update call](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/flash_attn.py#L1524-L1562) · [Page write](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/csrc/cache_kernels.cu#L336-L408) |
| vLLM's pinned FA3 forward, Q-head tile across K/V pages | Producer fills Q/K/V stages. Consumer warp groups issue QK, apply mask and online softmax, rescale the output accumulator, issue PV and retire each K/V stage. Running maximum, sum and numerator survive across K blocks. | Moving an individual page is legal if running state stays with its consumer. Independent KV splits instead export a partial attention result plus normalization information, then perform a stable merge. An unweighted sum of partial output vectors changes softmax. [Pinned Hopper mainloop](https://github.com/vllm-project/flash-attention/blob/1b32c5caf71f5183248bdeda0855d4669b1d8744/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L1260-L1348) · [Native split merge call](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/attention/decode.cuh#L793-L853) |
| FlashInfer XQA BF16, context tile | Generic XQA uses eight warps arranged (4,1,2). Four warps load Q/K, compute QK and softmax, and publish probability fragments and row statistics in shared memory. Four warps load V, consume those tiles, and accumulate PV. At head size 128 the four PV warps form two groups of two. A CTA sequence tile is 256 positions. | The row max/sum and probability buffer have forward and reuse handshakes. For FP8 E4M3 KV on Hopper with supported head size, a separate 12-warp specialization uses two four-warp GMMA groups and four IO warps. BF16 exercises the eight-warp variant. [Dispatch guard](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/flashinfer/xqa.py#L382-L432) · [C++ dispatch](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/csrc/xqa/xqa_wrapper.cu#L102-L135) · [Geometry](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/csrc/xqa/mha.cu#L76-L106) · [Probability handoff](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/csrc/xqa/mha.cu#L2121-L2167) |
| FlashInfer native paged decode, one request/KV-head/group/chunk | Participating lanes asynchronously copy KV into shared stages, reduce QK across the head dimension, update local softmax state and output, and merge z-slice states using scratch. The dispatched split variant writes partial output and LSE and launches a variable-length merge. | Reuse of the staged K/V storage as float merge scratch requires drain and CTA ordering. Indirect page traversal and chunk lengths are independent sources of imbalance. [Load/compute overlap](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/attention/decode.cuh#L543-L613) · [Shared state merge](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/attention/decode.cuh#L134-L185) |
| PyTorch/vLLM greedy argmax, one vocabulary shard | PyTorch BF16 argmax reduces FP32 value and integer index. Geometry selects warp/block reductions and, when output spans CTAs, global partials with a last-arriver counter. vLLM's Triton sampling path, at temperature zero, reduces 1,024-logit tiles into value/index pairs; a second kernel picks a winner per token. | Bind tie and NaN behavior as part of the operator. The combine stage documents first NaN, otherwise first maximum; padded vocabulary must be masked. A completed logit tile can feed local argmax before unrelated tiles complete. [PyTorch entry](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/aten/src/ATen/native/cuda/ReduceArgMaxKernel.cu#L19-L40) · [PyTorch reduction](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/aten/src/ATen/native/cuda/Reduce.cuh#L785-L887) · [vLLM greedy/sampling tile](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu/sample/gumbel.py#L172-L212) · [Tile merge](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu/sample/gumbel.py#L363-L390) |

On Blackwell SM100, the CUTLASS GEMM issues tensor operations from a designated MMA warp and keeps accumulators in tensor memory. Mainloop load, MMA, scheduler and epilogue warps have distinct roles. One-/two-SM MMA variants differ in their CTA/cluster contract. Epilogue threads wait for tensor memory allocation and accumulator readiness, and deallocation waits for consumers. A logical GEMM tile thus needs implementation-specific ownership for its accumulator and barriers. [Role dimensions](https://github.com/NVIDIA/cutlass/blob/0383f97e16189dd5872503395e2f9be7dcf26c3f/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp#L124-L150) · [TMEM lifetime](https://github.com/NVIDIA/cutlass/blob/0383f97e16189dd5872503395e2f9be7dcf26c3f/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp#L722-L805)

### Scheduling and dependency choices established by source

- DeepGEMM's Hopper BF16 GEMM iterates globally numbered tiles as `(++iter) * numSMs + blockIdx.x`. Producer and consumers independently derive the same tile, avoiding an atomic queue claim. This static persistent mapping supports locality but a slow CTA retains its successive tiles. DeepGEMM's Blackwell MegaMoE instead has an elected lane claim work from locality-domain counters, with conditional stealing across domains. FlashAttention also implements a genuine dynamic persistent tile scheduler with an atomic claim followed by a CTA handoff. A centralized worker warp is optional in all three designs. [Dense mapping](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/gemm.cuh#L187-L195) · [BF16 producer and consumers](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L147-L226) · [Local atomic claims and stealing](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh#L371-L398) · [FA3 atomic scheduler](https://github.com/vllm-project/flash-attention/blob/1b32c5caf71f5183248bdeda0855d4669b1d8744/hopper/tile_scheduler.hpp#L322-L351)
- On compute capability 9.0+, a PDL successor may start after every producer CTA triggers or exits and resources permit. The successor can prefetch independent weights before `cudaGridDependencySynchronize()`, then read published activations. Across kernels, CTA shared memory and registers end at the launch boundary. A programmatic graph edge uses the programmatic or launch-completion output port. Overlap is opportunistic, so a schedule must also complete under serial execution. For a plain graph edge or event wait, the full predecessor completes before the successor. FlashInfer RMSNorm's own device wait precedes its input loads, and its trigger follows its stores. Earlier overlap needs an action with a real independent prologue. [CUDA PDL and graph edges](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html) · [FlashInfer device ordering](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/norm.cuh#L80-L144)
- A global queue redistributes independent ready tiles. It needs a separate release/acquire protocol for producer writes and successor eligibility; claiming a unique tile ID alone says nothing about those writes. Whole-tile work stealing fits a KV chunk or output projection tile whose operands are global and published. Moving a live accumulator or shared tile across CTA boundaries additionally requires an explicit materialization and merge. A VDCores `m2c` slot mask describes an allocation inside one CTA and cannot cross that boundary.

### Executable FlashInfer donor

The BF16 attention experiment calls FlashInfer 0.7.6.post1's original `compute_qk`, `update_local_state`, `state_t::merge` and `normalize` directly. Four warps share a KV tile and each owns one query head. QK/PV can use separate graph nodes with global intermediates, run together for each 16-position chunk before a separate merge, or stay together across the entire row. The scratch, placement and launches are ours. The pinned headers and FlashInfer's CCCL submodule are fetched into the build directory on first compile. [Production compute bodies](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/attention/decode.cuh#L62-L147) · [Production merge/normalize](https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/attention/state.cuh#L54-L91)

All 33 captured placement/shape combinations passed FP64 reference checks, including masked tile tails. QK probabilities, local max/sum and PV partials were independently verified for the separate-kernel plan. The H100 medians at S=256 including the current token follow. Each entry is microseconds for one attention layer, median of five samples of 25 CUDA graph replays with persistent buffers. See `experiments/warp_factory/results/flashinfer-attention-h100.json` for raw samples, source hashes and resource usage.

| Placement | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Separate QK, PV and merge | 8.39 | 8.91 | 9.42 | 9.79 | 10.33 | 10.71 | 11.42 | 11.86 |
| Fused QK/PV per chunk, then merge | 6.67 | 7.48 | 7.76 | 8.05 | 8.64 | 8.90 | 9.52 | 10.03 |
| Fused full row | 27.73 | 27.94 | 28.15 | 28.57 | 28.50 | 28.24 | 28.45 | 28.45 |

At B1/S256 the full-row plan has eight CTAs with serial chunk traversal. The chunk plan exposes 128 CTAs, keeps probabilities in registers and pays for a final global merge. It lowers attention latency by 15–20% versus separate QK/PV across B1–8. At B1/S1, full-row fusion wins at 3.35 µs, versus 4.76 µs for chunk plus merge. These tests isolate placement of production action bodies; the supplied contiguous KV adapter omits vLLM page lookup and the FlashInfer serving wrapper.

## Controlled H100 composition experiments

The standalone `experiments/warp_factory/composition.cu` executes the same FP32 warp routines under ten lowerings. It models a GEMV with bias as an intra-operator boundary, GEMV followed by SiLU×up and RMSNorm followed by RoPE as cross-operator boundaries, and a 32-position QK→softmax/PV attention tile. All are lane-register interfaces. Two fixed shared-memory schedules send the same intermediate between producer and consumer warps. The split schedules use 128 threads for the producer, 64 for the consumer, and global memory for the edge. The queue fetches independent whole tiles with an atomic counter. The benchmark measures the cost of these mechanisms on synthetic tiles. Full model and Tensor Core operator speedups require their own measurements.

On a 132-SM H100 80GB HBM3 (driver 595.71.05, nvcc 13.0.88), all ten schedules passed a double-precision CPU check for every output on all four tile counts. CUDA reported a programmatic edge with a programmatic source port in each PDL graph. Ordinary event/stream graph edges and PDL allow the dependent kernel to choose its own warp shape. PDL permits the independent consumer prologue before the dependent read. Timings alone cannot establish whether SM execution overlapped. [CUDA PDL programming guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)

| Actions and size | Fixed 132-CTA register fusion | Full-grid register fusion | Double-buffered shared | Offline balanced persistent | Queue of one | Split graph | PDL graph |
|---|---:|---:|---:|---:|---:|---:|---:|
| GEMV+bias, 509 uniform tiles | 4.92 | 5.07 | 8.20 | 5.26 | 6.81 | 5.77 | 5.28 |
| GEMV+bias, 4,099 skewed tiles | 24.97 | 5.63 | 31.82 | 10.19 | 13.80 | 8.17 | 7.57 |
| GEMV+bias, 4,099 shuffled tiles | 14.89 | 5.54 | 33.92 | 10.08 | 14.17 | 7.71 | 7.16 |
| Attention, 4,099 uniform tiles | 58.58 | 21.60 | 112.13 | 68.86 | 63.72 | 24.49 | 23.57 |
| GEMV+bias, 32,771 uniform tiles | 399.53 | 98.18 | 818.51 | 417.56 | 348.55 | 108.31 | 108.09 |
| GEMV+SiLU×up, 32,771 uniform tiles | 402.92 | 98.56 | 826.15 | 421.72 | 351.36 | 108.95 | 108.30 |
| RMSNorm+RoPE, 32,771 tiles | 25.69 | 7.73 | 42.76 | 29.89 | 43.44 | 18.85 | 23.08 |

Values are median microseconds per graph replay over seven shuffled-order rounds, using 30 replays at 509/4,099 tiles and 12 at 32,771. Five warmups per schedule. The single-GPU runs were sequential. Every dynamic queue reset was captured. Buffer allocation, graph instantiation and static bin packing were amortized. The largest uniform dense weight array is 256 MiB. All 2,100 round means, compiler register and shared memory usage, source/binary digests, and the reproduction protocol are in `experiments/warp_factory/results/composition-h100.json`.

- Independent tiles exposed a grid-size effect. At 32,771 dense-bias tiles, increasing only the grid size in the identical fused CUDA function improved 399.53 to 98.18 µs, overtaking the split graph. A fixed small resident warp set made the global intermediate look beneficial in isolation.
- Given exact job lengths and a constrained persistent grid, assigning heavy tiles to the least-loaded warp offline yielded 10.19 µs for 4,099 skewed dense-bias tiles. One-at-a-time claims took 13.80 µs, eight-at-a-time claims 27.01 µs, and strided ownership 24.97 µs. Eight-tile batches exposed too little parallelism in the small workloads. The shuffled control redistributes the same amount of arithmetic. Cost estimates become important when placement must be persistent.
- Double buffering depends on the consumer's work. At 32,771 uniform attention tiles it shortened the fixed shared handoff from 1,058.34 to 840.74 µs. In dense+bias it increased 714.37 to 818.51 µs. Splitting producer/consumer work into two warp pairs leaves fewer active dots, and repeatedly synchronizes. A cheap epilogue can stay in its producing registers.
- On 509 uniform GEMV+SiLU×up tiles the two-kernel interval fell from 6.21 to 5.41 µs with PDL. At 32,771 it moved from 108.95 to 108.30 µs. For the large RMSNorm+RoPE example, it increased from 18.85 to 23.08 µs. Full-grid fusion achieved 7.73 µs there. The graph edge should be selected together with tile ownership and working-set size.

Build and run: `nvcc -O3 -std=c++17 -arch=sm_90 -Xptxas=-v experiments/warp_factory/composition.cu -o composition`; invoke `na run ./composition 7 1 1`, then `509 7 30`, `4099 7 30`, and `32771 7 12` sequentially. Golden H100 artifacts are recorded as CUDA events and CPU-reference results. Temporary raw CSV files reside in `.agentlog/warp-factory-composition-final-*.csv`. This controlled comparison is independent of the model benchmark and its BF16 kernels.

## Full-model placement and overlap

The mixed compiler can bind weight delivery, K partition, and warp count per projection. It searches grouped and individual Q/K/V and Gate/Up projections against real weights, including any concatenation. For B1/B8, the best grouped packed QKV took 19.43/20.49 µs versus 31.09/33.37 µs with individual packed calls. Grouped packed Gate/Up took 67.85/70.32 µs versus 76.01/79.05 µs individually. The search rotates through enough real layers to exceed three times L2 and checks the output against FP32. These timings precede register fusion. [Search and candidate space](../../experiments/warp_factory/llama/select_plan.py) · [Round samples](../../experiments/warp_factory/results/plan-search-h100.json.gz)

Interleaving Gate and Up weight rows offline places both rounded BF16 results in the same lane. The lane applies SiLU and multiply directly. PDL lets the Gate/Up CTA start a weight prologue while post-attention RMSNorm is running. In a controlled CUPTI experiment the ordinary, fused, and fused-with-PDL graphs measured 5.585/5.534/5.522 ms at B1 and 5.969/5.892/5.887 ms at B8. Register fusion removed 32 nodes from the 420-node graph. All 32 programmatic edges overlapped in the trace, with 238/234 µs of summed producer-consumer overlap. The untraced end-to-end benefit over the matching fused graph was 12/5 µs. Both controls had zero interval overlap on those same edges. A consumer can spend its overlapping interval waiting for its input. [Timing and per-edge analysis](../../experiments/warp_factory/results/phase-profile-h100.json) · [2,392 kernel intervals](../../experiments/warp_factory/results/phase-profile-h100.tsv.gz)

The traced PDL graph had only 19/19 µs of uncovered gaps inside first-kernel-start to last-kernel-end at B1/B8. Gate/Up plus Down accounted for 60%/59% of ordinary active time. The 65 normalization kernels took 527/513 µs, and chunked attention took 225/348 µs. The measured read-only reference over 512 MiB was 2.964 TB/s. Kernel intervals include waits and retirement. Traffic estimates based on tensor size omit repeated reads and split-reduction scratch. The findings led to experiments with norm placement, attention parallelism, and weight delivery.

Two additional full-model controls isolate dispatch. The cooperative-grid megakernel with direct dense fragments measured 7.048/7.093 ms at B1/B8. Lossless packed weights extended that to 9.224/9.841 ms with the same fixed cooperative grid. The VDCores merged specializer keeps the original memory runtime and merges common compute paths across CTAs. It measured 5.763/5.744 ms at B1/B8 with 186 registers and zero spill loads/stores. Its greedy results matched HF in 14/14 and 12/14 replays. Simple removal of compute dispatch recovered the large outlined-call regression, with little advantage over native interpretation. [Merged dispatch runs](../../experiments/warp_factory/results/native-merged-h100.json) · [Full-model variants](../../experiments/warp_factory/llama/measurements.json)

Fusing rotary embedding and KV append into a FlashInfer chunk requires a publication rule. Each CTA computes rotated query locally. The chunk containing the current position reads the rotated new K and new V directly, and one designated CTA stores the new cache entry. All other chunks read the immutable prefix. This removes the producer-to-grid barrier for current K/V. Standalone checks compared all written cache words, attention output, and a high-precision oracle on B1–8 and tail shapes. B8 fell from 11.60 to 10.41 µs per layer. The full graph with tuned delivery, register-fused Gate/Up, 32 PDL edges and fused rotary measured 5.408/5.779 ms at the endpoints, with exact greedy output on every measured and warmup replay. [Attention checks](../../experiments/warp_factory/results/flashinfer-rope-h100.json) · [Batch policy](../../experiments/warp_factory/results/llama-layout-policy-h100.json)

The normalization sweep separates arithmetic from placement. The original FlashInfer RMSNorm kernel, compiled from the pinned definition with its native 512-thread geometry, shortened standalone B1/B8 from 5.303/5.417 to 2.810/2.892 µs; its FP32 accumulation more closely matched the FP64 reference. In the full graph this saved 0.366/0.370 ms against the earlier RMS implementation. A 128-thread specialization that stages the two BF16 vectors let the original VDCores RMS body compete with this production kernel, preserving its original arithmetic. On the same real inputs, the installed PyTorch Flash and cuDNN SDPA kernels exposed different parallelism. The first used split-KV and a combine kernel. The installed cuDNN path at B8 improved from 5.327 to 5.221 ms against a matched fused FlashInfer graph using the 512-thread norm. A separate probe at B7 and B8 observed identical outputs for 64 replays per backend and input on each of three fixed Q/K/V inputs. Full-model replay checks independently cover the interacting operations across 32 layers. [Fixed-input attention hashes](../../experiments/warp_factory/results/attention-determinism-h100.json) [FlashInfer normalization](../../experiments/warp_factory/results/flashinfer-norm-h100.json) · [Production attention](../../experiments/warp_factory/results/production-attention-h100.json)

The full cooperative-grid megakernel can assign selected QKV, Out, Gate/Up, Down or head jobs by a global atomic cursor. Each of the 129 projection phases has a separate cursor, reset inside the measured replay. Static striding and dynamic one-tile claims across all dense phases took 6.679/6.938 and 6.712/6.963 ms at B1/B8 with identical fixed K partitions. Four-tile claims took 8.260/9.334 ms and eight-tile claims 11.426/13.625 ms. Dynamic one-tile claims for Gate/Up only took 6.682/6.939 ms. The smaller phases have too few jobs to keep the resident grid busy when claimed in large batches. Every tested replay produced the expected independent output IDs. [Full-model queue results](../../experiments/warp_factory/results/cooperative-queue-h100.json.gz)

## Compressed weight delivery into MMA registers

The 225 dense matrices in the checkpoint contain 15,009,316,864 BF16 bytes. Prior task7 packed SIMD and native WGMMA experiments reconstructed exact weights but paid for bit unpacking in an ordered scalar dot or shared-memory staging. WarpFactory instead stores each 16×16 weight tile in the register order required by the warp's BF16 m16n8k16 MMA. A common tile covers exponent values 108–123. Each lane decodes its eight original BF16 words from eight untouched low bytes and four bytes of sign/exponent nibbles. Integer masks, bytewise addition and four PRMT instructions make four BF162 registers. Outlier tiles load their original 512 bytes from a verbatim side buffer. The fixed-stride compact planes support direct address computation. The original first trial stored a four-byte exception index per tile.

The full checkpoint census found 3.5454% exceptional tiles and an allocation of 11,906,387,968 bytes, down 20.67%. This counts both the primary slots reserved for exceptions and the side buffer. H100 tests compared every decoded word with its original in layer 0 Gate, Down, and the LM head, plus an independent fixture covering all 65,536 BF16 bit patterns. For each matrix and B1/B8 the two deliveries were bitwise equal for 2 warp shapes × 4 K partitions × 2 preload depths, including the residual and BF16 epilogue. On these pairs the minimum median latencies across each delivery's configurations were:

| Actual FP32-accumulating BF16 MMA | B1 dense / packed µs | B8 dense / packed µs |
|---|---:|---:|
| Gate 14336×4096 | 42.27 / 36.89 | 43.45 / 39.04 |
| Down 4096×14336 | 42.83 / 39.64 | 44.97 / 42.34 |
| LM head 128256×4096 | 337.54 / 278.51 | 344.23 / 285.78 |

Each matrix exceeds L2 in either representation. The paired graph run includes the split reduction and uses five shuffled-order rounds of eight replays. Exact binary digests, all 96 paired results, and per-matrix storage census are in `experiments/warp_factory/results/packed-dense-h100.json`. The original direct kernels are `experiments/warp_factory/llama/packed.cu`, `packed.cuh`, and `packed.py`; `packed_bench.py` repeats the real-matrix comparison. The full decoder requires its own qualification.

The direct layout sweep tested planar metadata, an in-band exception sentinel and interleaved compact planes, tile and striped addressing, and CTA-cluster shared reduction. A second sweep assigned one, two or four M tiles per warp with shared activation registers. At B8 the best multi-tile Gate/Up times were 72.79/76.10/69.93 µs, comparable to 69.78 µs for an earlier tuned single-tile layout. The three measured variants read 184.13 MB each in Nsight Compute. Register count rose from 32 to 52 and active warp occupancy fell from 84% to 42%. Reusing activations reduced neither the checkpoint traffic nor the arithmetic of weight reconstruction. [Layout sweep](../../experiments/warp_factory/results/packed-layout-h100.json) · [Multi-tile timings and counters](../../experiments/warp_factory/results/packed-multi-h100.json)

A two-stage Hopper bulk-copy lowering issues separate byte-counted transfers of compressed low bytes and codes. It uses the same decoded MMA fragment and BF16 epilogue as direct register delivery. On real Gate, Down and LM head weights at B1/B8, the tested TMA outputs were bitwise equal to matched direct results. Gate measured 35.99/37.77 µs, Down 38.04/40.72 µs, and head 274.21/286.44 µs. Switching just Down and head in the full tuned fused-rotary graph yielded 5.403/5.780 ms. The direct fused-rotary graph measured 5.408/5.779 ms, illustrating how an isolated faster feed may have little effect on a tuned composition. [Bulk kernels](../../experiments/warp_factory/llama/bulk.cu) · [Matched samples](../../experiments/warp_factory/results/bulk-h100.json.gz)

A dedicated loader warp could issue the next two bulk stages while the compute warps executed the MMA body. This changed B8 Down from 40.54 to 51.69 µs and the head from 285.81 to 293.57 µs. A separate full-model test placed the first two QKV TMA stages before the grid dependency wait. It validated 64 programmatic edges (32 QKV and 32 Gate/Up) and all active HF IDs. Ordinary and early QKV runs took 5.070/5.078 ms at B1 and 5.516/5.527 ms at B8. Resource reservation and the input dependency limited the value of these placements. [TMA placement samples](../../experiments/warp_factory/results/bulk-scheduling-h100.json.gz)

The per-tile last-arrival experiment allowed completed split-K CTAs to leave. The last CTA acquired the other partials through a device-scope atomic and wrote the output. Its best B8 QKV/Out/Down medians were 20.64/15.45/41.79 µs versus 18.73/14.21/40.09 µs with a separate reduction. Matched geometry produced identical BF16 output and all counters returned to zero under repeated graph replay. [Split-K retirement](../../experiments/warp_factory/results/split-retirement-h100.json.gz)

Packing adjacent K actions together made a larger difference than packing additional M tiles. On B8, four-K packets reduced Gate/Down/head from 72.73/42.48/285.37 to 69.22/38.93/279.82 µs in one matched sweep. Sparse-lane repair then improved these roles and reduced physical allocation to about 12.02 bits per word. An 11-bit common code needed sparse corrections on over 99% of all MMA tiles. B8 Gate/Down/head took 137.50/71.19/599.93 µs with that exact decoder versus 67.54/39.70/269.30 µs with lane repair. The 11-bit common-only experiment used separately remapped weights. [Four-K packet sweep](../../experiments/warp_factory/results/packed-packet-h100.json) · [Lane repair](../../experiments/warp_factory/results/packed-lane-h100.json) · [11-bit experiment](../../experiments/warp_factory/results/packed-sparse-h100.json)

The source-backed shape sweep tested 18 alternative FlashInfer thread geometries. A B1 split geometry reduced the integrated rotary/attention interval across 32 layers from 239.8 to 194.8 µs. At B8 the best measured split geometry reduced it from 349.6 to 325.2 µs. A zero-scratch full-row variant traded parallelism for fewer global partials. A later optional merge that writes the Out warp’s operand layout directly passed six fixtures and reduced the B8 attention-plus-Out pair from 20.420 to 18.225 µs. The selected full-step policy uses the independently qualified ordinary attention output layout. [Geometry qualification](../../experiments/warp_factory/results/attention-shapes-h100.json) · [Per-node traces](../../experiments/warp_factory/results/attention-shapes-h100.tsv.gz) · [Direct layout proof](../../experiments/warp_factory/results/attention-layout-h100.json)

Another placement prefetched immutable Out weights from retiring rotary CTAs before cuDNN attention. On a B8 screening graph, 20% coverage reduced the 32 Out intervals from 473.8 to 439.1 µs and increased rotary from 50.1 to 66.2 µs. Paired validation gave a 13.44 µs net saving. At full coverage, the increased producer cost exceeded the consumer saving. The selected deterministic plan uses the fused FlashInfer path. [Prefetch traces and holdout](../../experiments/warp_factory/results/rotary-prefetch-h100.json)

## Hopper inline compression

The driver granted generic compression on a virtual memory allocation containing the 117,440,512-byte BF16 Gate weight. A matched streaming read took 43.34 µs with ordinary allocation and 42.89 µs with inline compression. Transposing the bits and reconstructing them in the read kernel took 157.52 and 157.61 µs respectively. This screening result motivated direct packed fragments for the model experiments. [Hopper tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/) · [Paired timings](../../experiments/warp_factory/results/inline-compression-h100.json)

See the [reproduction workflow](../workflows/warp-factory.md) for the build and launch commands.

## Qwen4 FP8 on SM90a

[Qwen4 backend and commands](../../experiments/warp_factory/qwen4/README.md) · [Source map](../../experiments/warp_factory/qwen4/donors.py) · [Measured H100 policy](../../experiments/warp_factory/results/inst-qwen4-fp8-h100.json.gz)

The Qwen4-35B-A3B-FP8 text backend uses 3394 actions per step, or 3504 when maintaining the sparse index. `program.tile_dataflow` exposes early reads of immutable projections, selected FP8 packets and value-major FP32 recurrent state. CUDA retains physical SM placement. SM-ID hints are optional. Grouped sparse attention pools four keys and excludes incomplete groups from the 512-group budget. The last one to three tokens remain visible. Skipping the index requires a capacity of at most 2051.

The H100 report has 246 timed schedules in 41 epochs. The selected graph uses 703 calls for small capacities, 743 with the index, and 312 incoming PDL edges in either case. It groups eight warps per 8192-column reduction and packs eight selected value rows alongside score computation. Separate CTA widths per projection shape and first-layer hints across the token boundary did not justify their costs. The CUDA graph includes device token publication. The top-k and argmax calls can each contain several CUDA kernels.

Median decode ms/token on one H100 80 GB, batch one, seed 81967, nine shuffled rounds of 16 steps. Both paths use the same weights and replay from identical snapshots. The control is the split WarpFactory implementation. The long control uses a serial per-channel gather, so the measured ratios are specific to this implementation.

| Cached positions at start | Split | Selected |
|---:|---:|---:|
| 16 | 5.234 | 3.373 |
| 256 | 5.542 | 3.436 |
| 1024 | 6.513 | 3.647 |
| 2024 | 7.771 | 3.946 |
| 2048 | 12.927 | 4.217 |
| 4096 | 14.073 | 4.255 |
| 8192 | 14.094 | 4.267 |

All ten cases matched every split-graph logit and greedy ID in the untimed 160-step check. The faster experimental reduction matched 74 IDs. The independent PyTorch equations matched 13 of 16 teacher-forced top choices with minimum logit cosine 0.961. These checks cover different error sources. Wider numerical and task-quality validation remains open.

### Converged policy and vLLM comparison

The [new default](../../experiments/warp_factory/results/inst-qwen4-converged-h100.json.gz) retains the original parent and adds 109 measured dense and 107 indexed placements in 24 rounds. Each regime promoted three schedules, stopped after four misses, reopened for untried neighbors and stopped again after four misses. Cross-token CTA and SM prefetch hints failed the 0.4% promotion threshold. The last pass used the same winners as the first.

Both winners load 128 packed values and BF16 probabilities at a time, keep a serial FP32 accumulator and overlap gate loads with recurrent updates. The dense schedule also uses PDL for PV and normalization weights. The indexed schedule uses a single-CTA radix selector through 8192 groups. At 8192 positions the CUPTI time attributed to PV fell from 527 to 192 µs and selection from 194 to 71 µs. Individual kernel times can overlap.

In the final nine-round CUDA-event comparison against the previous winner, seed 20470, the geometric mean latency dropped 5.4% on small allocations and 11.8% at 2048, 4096 and 8192 positions on the 8448 allocation. The 13 checks include three shorter prefixes on that allocation. Every checked logit and greedy ID matched the parent over 208 steps.

[Matched wall timings and continuations](../../experiments/warp_factory/results/inst-qwen4-vllm-h100.json.gz) use a single H100, batch one, 8448 positions and 64 timed greedy decode steps per request after the first output. These are seven-run medians in ms/token. The [procedure](../../experiments/warp_factory/qwen4/README.md#matched-vllm-run) describes timestamp boundaries and software versions.

| Prompt tokens | WarpFactory | vLLM GPU n-gram | vLLM CPU n-gram |
|---:|---:|---:|---:|
| 16 | 3.244 | 3.552 | 3.775 |
| 256 | 3.277 | 3.786 | 3.777 |
| 1024 | 3.371 | 3.787 | 3.788 |
| 2048 | 3.565 | 3.835 | 3.825 |
| 4096 | 3.568 | 3.846 | 3.832 |
| 8192 | 3.565 | 3.849 | 3.834 |

Geometric mean latency was 9.2% lower than GPU-resident vLLM and 9.9% lower than CPU-offloaded vLLM. The GPU-resident runs shared 0–8 initial generated IDs across engines. No complete continuations matched. Repeated vLLM outputs varied at 4096 and 8192. These timings compare independent greedy runs with different possible expert routes. Quality parity remains unverified.

### Qwen4 full-window scheduling

`qwen4/ready.py` lowers supported tiles to warp ranges. Splits follow intersecting read and write intervals. Jobs can move between earliest and latest legal launches and share a CTA. `flow.py` supplies static register issue, asynchronous shared staging, named barriers, cooperative phases and striped work queues. `tiles.py` gives the sets of producers that publish to each continuation. Before advancing a PDL load, check every outstanding writer in the chain. A trigger two launches earlier can still precede the write.

The Qwen4 `span.py` adapters recognize SSA ranges and live ports. `explore.rebind` exposes the same operands from a split import and invalidates assignments whose instruction footprint changes. `span.cuh` factors ordered folds across K groups, contributors and output tiles. Two warps per expert and all eight experts in one CTA remove the global intermediate while preserving both BF16 rounding points. For independent BF16 and FP8 work, placement, publication scope and tile order are separate decisions. The convolution path waits for the projection before forwarding its PDL trigger to protect a later bypass read.

`qwen4/stripe.py` can place a strict subset of a projection’s output rows in the next launch. The final owner publishes the SSA result. Only the earlier subset makes a global round trip. The deferred work runs on the same warps as the next reduction, with either side of its weight loads and PDL wait available. Changing the work distributor does not change the logical tile ranks. The queue counters occupy slots 0–31 and tile arrivals start at 32. A queue win against a capped cyclic control can still lose to full-grid issue.

`mask_tiles` selects the number of 512-row mask tiles per CTA. Positive choices also use a CTA scan of warp ballots below `direct_groups`. Above the cutoff `index.cuh` preserves the mask layout and changes the count of arrivals. Both paths maintain physical order among winners and ties. The dense replay filter and the profiler use the same `runtime.index_stage` test.

The [paired scope trials](../../experiments/warp_factory/results/inst-qwen4-spans-h100.json.gz) compare tile publication, full-grid rendezvous, queue stripes, warp ownership and operand lifetimes. Eight queues can help within a cooperative phase even when that entire placement loses to direct tile release. Compare against both the immediate control and the incumbent.

`index.cuh` scores only completed groups and refines a histogram bin to obtain the exact threshold. Keep the strictly greater group IDs in physical order, followed by boundary ties. `window.py` schedules independent position tiles together and serializes writes to the same recurrent tile. Each candidate position has its own functional state. Rejection commits only the verified prefix. Scalar graphs alias row zero. Only the ten index headers need copying at a transition. See [the full-window procedure](../../experiments/warp_factory/qwen4/README.md#full-window-scheduling).

In `qwen4/replica.py`, replicate only pure expressions. Check external uses and distinguish old history slots from the elected writer of the new slot. Contracting a warp reduction keeps every pair in the original tree. The `ranks` placement in `stripe.py` recomputes the expert index from the ordered scores in each CTA or warp. Each output warp can rebuild its own FP8 input with the same BF16 rounding and scale. Probability, cache and recurrent stores retain one owner.

`qwen4/evidence.py` proposes combinations from paired replays. It identifies changes by instruction coverage and fields. Close the affected ranges on all three assignments (measured before and after, plus destination), including noncontiguous operands. Do not transfer across changed ports. On restart, profile-guided edits can break repeated placements apart. The signed comparisons rank proposals only. Full replay with a separate confirmation decides promotion.

On the [two controlled runs](../../experiments/warp_factory/qwen4/RESULTS.md#does-more-overlap-help), rebuilding a private FP8 input reduced aggregate overlap and saved about 100 µs/token. Dropping PDL on that path reduced overlap and cost about 95 µs. Treat overlapping intervals as a signal to investigate. In particular, compare a persistent worker cap to the full grid before attributing the difference to ticket acquisition. Separate a block-scoped polling handoff from the atomic maximum of an independent reduction.

The [H100 measurements](../../experiments/warp_factory/qwen4/RESULTS.md) separate ordinary, speculative and mixed comparisons. With all logits materialized, the geometric mean reduction across 14 lengths was 39.1% against the earlier same-device vLLM samples. The median cleared 40% at 7 lengths. At 16 and 1,048,511 prompt tokens the reductions were 43.4% and 35.4%. The engines matched complete ordinary continuations on 2 of 42 trials. The search retained nonblocking last arrivals, register preloads, disjoint shared staging and selected PDL edges. Whole-grid atomic waits and ticket queues were generally expensive on the regular work tested here. The result depends on occupancy and fan-in. A cost for a whole plan cannot be assigned to the atomic instruction alone.

In `qwen4/exchange.py`, walk overlapping ownership in both schedules until a common cut is reached. Transfer all those assignments together, including noncontiguous writes. Match exposed action interfaces, then rerun legality and paired confirmation. The independent ready-set search varies the number of warps per level. `carry.cuh` allows operand issue and conversion to run ahead of an ordered scalar fold. Only the running FP32 value crosses the warp boundary. Its block-scoped atomic alternative is separate from a grid rendezvous.

The [connection controls](../../experiments/warp_factory/results/inst-qwen4-connections-h100.json.gz) distinguish changing the number of resident workers from the cost of dynamic tickets. On the 12,352-row projections, restricting the grid to 264 workers cost 171–174 µs/token. One queue added 5–10 µs to that grid. For eight queues, issuing four waves offline before distributing the rest cut the incremental cost to 2–6 µs. The ordered fold preferred named barriers over block atomics by about 50 µs at indexed lengths.

The cross-position layout table is keyed by verification width and emitter hash. The verifier can share four-stream projection weights and split output packets by independent factors. `window.fit_projection` rechecks compiled residency before graph capture. A 21-warp vocabulary grid had zero resident CTAs with four-way sharing at 111 registers per thread. Resize the whole grid and retain complete row teams when a compiled function cannot run at the inherited width. The history gather computes the latest writer for each convolution slot from the input positions. True recurrent updates still use a serial path. The full-projection [policy](../../experiments/warp_factory/results/inst-qwen4-flow-h100.json.gz) has four ordinary decode regions. Speculative verification is opt-in.

### Qwen4 reduction placement and cache representation

`qwen4/axes.py` and `axes.cuh` preserve ordered reductions while distributing their independent inputs across lanes or warps. `stripe.rank_partition` can move a gate into paired projection rows when the discarded rows have no other readers. The shared activation is then independent of the later FP8 projection. Recheck every early read against the remaining writers. The last arriving CTA can publish IDs globally, or a warp can recompute a rank while one separate warp publishes probabilities.

In the indexed program `Decoder.reverse_index` selects a cache-wide physical layout. The permutation reverses the five low column bits of completed pooled keys and queries after RoPE. It leaves the raw ring and KV unchanged. The permutation is its own inverse and keeps the reduction tree intact while replacing most shuffles with local adds. Prefix banks always use canonical order. `prefix.restore` converts the completed segment once, outside decode timing. The pool writer, both scoring paths and the multi-position verifier must agree on that layout.

The [earlier traces](../../experiments/warp_factory/results/inst-qwen4-fuse-exposure-h100.json.gz) use `qwen4.observe.exposed` to assign each busy interval to the earliest issued active logical launch. This handles nested kernels, gaps and launch reordering. These numbers reconcile the timeline. Use shuffled paired tests for causal effects. At the last sample, the FP8 expert grids accounted for 604 µs, input projections for 370 µs and index scoring plus selection for 416 µs. Gaps outside all kernels were about 12 µs.

### Qwen4 local ownership and physical inputs

`qwen4/tiling.py` derives subgroup membership from the ports touched by each warp. A replicated normalization in `axes.cuh` makes its intermediate private to each projection CTA while CTA zero retains the externally visible copy. The reduction and the shared operand handoff can use separate named barriers. A named handoff requires the entire consumer footprint to stay inside the writer group.

The FP8 cross-cut program in `stripe.py` can overlap rank recovery with an activation word per lane and run multiple independent output tiles. Only a complete complementary pair can move the gate to the producer. The first 256 rank scores can become ordered integer keys in dead output space. The separate scalar and the probability writer remain live. Handoff from the key producer requires an acquire before forwarding the trigger to the next grid.

`flow.encoded` shares a packed allocation between an earlier weight hint and its consumer. `inst_sm.prefetch` can select the executing SM's parity or use the SM ID as a stripe number. This controls optional traffic. CUDA still chooses CTA residency. `index.cuh` transposes ballots for the final gather and selects a full-width layout when a narrower one cannot cover all live rows.

On the [preceding H100 decoder traces](../../experiments/warp_factory/results/inst-qwen4-prefetch-exposure-h100.json.gz), the final 1,048,511-token sample attributed 554 µs to the FP8 grids, 363 µs to input projection, and 410 µs to scoring and selecting index rows. The trace showed about 8 µs outside all kernels. The 429 µs gap to the ordinary latency target exceeds the time attributed to sparse indexing. At short lengths, splitting otherwise identical issuers by subsequent load shape let 40 of 81 sites use a narrower team. See the [factorial trials](../../experiments/warp_factory/results/inst-qwen4-site-costs-h100.json.gz) and `qwen4/evidence.py:focus_loads`.

### Qwen4 issue time, last writers and register budgets

* `qwen4/movement.py` identifies future reads by operand identity in the lowered call stream. Hints can wrap the token boundary. They must reference the physical packed allocation the consumer will load. A replicated update exposes three internal issue sites in addition to entry and tail. Only complete two-warp folds can share a final writer group.
* In `qwen4/index.cuh`, scoring can reuse a query across rows independently of lane width. The sparse path can compact selected records inside each 512-row tile, publish the counts and use their inclusive prefixes to locate each output. Each tile has space for every row even if all hits concentrate there. Validate ordered ties as well as membership.
* `qwen4/registers.py` groups emitted launches by code, width and grid size. Bind a ceiling at the emitted instruction address inside its owner. Two such addresses can belong to one placement. `evidence.coordinates` preserves independent edits. On the [H100 controls](../../experiments/warp_factory/results/inst-qwen4-registers-h100.json.gz), raising the ceiling to 72 halved theoretical CTA residency at both PC 34 and PC 54. At the longest prefix it cost 73 µs at the former and saved 26 µs at the latter. Use the actual emitted register count and confirm a change on the full graph.

The [queue controls](../../experiments/warp_factory/results/inst-qwen4-queue-costs-h100.json.gz) separate the worker cap from dynamic tickets on the same grid. At the longest prompt, one offline wave at 264 workers and eight queues saved 49 µs over fully dynamic tickets. With that wave fixed, using eight queues instead of one saved 5 µs. The cap alone cost 88 µs. The cheapest queued plan used 512 workers and left only the last job dynamic. It still cost 72.5 µs over full dispatch. Reprice both costs after changing residency.

### Qwen4 occupancy and load placement

* `registers.wave_budget` estimates how many blocks must remain resident per SM to preserve grid wave count. Check emitted occupancy and remeasure. In the [matched controls](../../experiments/warp_factory/results/inst-qwen4-waves-h100.json.gz), group 48 used 32 → 38 registers and four → three resident CTAs. The 256-block grid still fit in one wave on 132 SMs and saved 13–15 µs per token. Applying every increase regressed.
* `cuda.index_entries` emits the combinations of subgroup width, independent rows, private count storage and key reads from `index.cuh`. Positive `hist_tiles` rereads scores. Zero updates global counters directly. `"cta"` adds two CTA barriers and publishes nonempty bins. All lanes join, even on a partial tile. `cuda.index_actions` supplies both standalone and virtual CTA entries. `mask_vote` scans two packed counts in a warp while retaining the original tie order.
* `traffic.py` varies read policy independently of the packet's consumers. The [read controls](../../experiments/warp_factory/results/inst-qwen4-reads-h100.json.gz) at 1,048,511 positions saved 11.1 µs with streaming key reads. Hinting the next iteration alone cost 14.7 µs. Incremental ticket costs depend on how many jobs remain after static assignment. Price the cap against direct dispatch as well as the queue against the same cap.

`explore.memory_moves` splits read choices at the granularity of emitted grids and adjusts one launch's register ceiling. The [joint search](../../experiments/warp_factory/results/inst-qwen4-memory-h100.json.gz) measured 16 such proposals directly. None won. Exchanging several assignments between lengths did win. In the [63-subset replay](../../experiments/warp_factory/results/inst-qwen4-joint-costs-h100.json.gz), the packed read edit slowed the original 524,288-token plan by 6.35 µs but saved 3.6 µs when added to the other five changes. Preserve interactions when transferring evidence.

### Qwen4 scheduling across a dependency

* `qwen4/retime.py` prices a PDL trigger separately from the wait for data. The outgoing edge belongs to the last emitted grid of a placement. Group by both endpoint geometries and preserve all acquires. On the [matched H100 trials](../../experiments/warp_factory/qwen4/RESULTS.md#when-to-signal-the-next-grid), moving the trigger past independent expert reads saved 2.9 µs/token at maximum length. Waiting for the CTA barrier cost 63.7 µs.
* `replica.continuation` checks exclusive use and disjoint storage before moving the next reduction into a three-operation placement. Its owner can read CTA shared memory, reuse the last arriving CTA after device publication, or gather distributed shared memory in cluster rank zero. Keep both cluster barriers so no source exits before the remote reads complete.
* Price the same tile against split launches with the same row ownership. Four clustered CTAs added 115 µs of aggregate overlap and 80 µs of latency. A static wave followed by one dynamic ticket saved 39 µs against the capped worker grid but lost to uncapped dispatch. Overlap and queue savings alone cannot select a partition.

### Qwen4 threshold selection

* `index.cuh::rank_digits` can retain rank in registers across passes for either a local tile or the last CTA. An interior coarse bin fixes the top 14 bits. Handle zero and clamped cutoffs separately. The last CTA must preserve score order and publish all 512 winners even when every score ties.
* `evidence.py` distinguishes the active local, short ballot and publication paths during transfer. A launch can cross the threshold within a replay. The [promotion replays](../../experiments/warp_factory/qwen4/RESULTS.md#recheck-the-promoted-combinations) show why testing a read policy in isolation can discard a winning combination. Confirm against the prior binary as well as its schedule recompiled on the new emitter.

### Qwen4 static and runtime dispatch

* `flow.constants` folds selected packet scalars after placement and PDL repair. Values come from the actual calls. Pointers, mutable storage, CTA rank and counters stay live. `flow.index_header` exposes the physical CTA implementations to the generator. Virtual CTA width must stay out of their flag bits. `Call.sparse` preserves the identity-selection filter after code generation.
* `explore.binding_groups` groups by packet shape and geometry. A generated launch can be expensive even with identical work. On the [paired H100 trials](../../experiments/warp_factory/qwen4/RESULTS.md#static-and-runtime-dispatch) replacing the 30 launches grouped at PC 32 cost 22–26 µs. Binding the last-region limit on PC 308 reduced registers per thread from 72 to 40. Binding just the flags left register use unchanged and saved a similar amount. Check full replay alongside occupancy.
* Keep read-only cache loads confined to immutable data. In an exact-logit pilot on this PDL chain, replacing ordinary reads of the changing hidden state with `__ldg` failed during qualification.

### Qwen4 local publication and read lifetime

* `qwen4/teams.py` assigns each contiguous group of readers a warp to publish disjoint rank IDs. A reader can compute an independent row before the team barrier. `span.cuh` uses named barriers 1–8 for the teams and 9 for an optional final reduction. Moving the probability reads earlier still requires the incoming PDL acquire.
* In the [matched controls](../../experiments/warp_factory/qwen4/RESULTS.md#sharing-rank-work-and-overlapping-the-final-reduction), a queue can improve a capped grid yet lose to full dispatch. Price both comparisons. Local publication and an early read can also be useful together even when each loses in isolation.
* `explore.trip_grids` couples live query storage to grid width. Compare rows per pass with the live key count before attributing a timing change to reuse. At 65,536 tokens even the smaller grid covers all 16,384 rows in a single pass.

### Qwen4 private reductions and variable work

* [greedy.py](../../experiments/warp_factory/qwen4/greedy.py) refines a private BF16 projection feeding stable greedy selection. The prefix keeps its physical layout and can prefetch the replacement storage. The paired ID and history update are the only outputs. Use the ordinary decoder for logprobs, full-vector inspection and verification windows.
* The screen covers every row. Its error depends on the actual encoded residual and the FP32 accumulation path. Exact seed values give a reachable threshold. The upper bound, score ordering and tie rule determine whether a row can be skipped. Keep the uncapped fallback and rederive the [error allowance](../../experiments/warp_factory/qwen4/README.md#why-the-screen-can-skip-a-row) for another accumulator or shape.
* [Controlled measurements](../../experiments/warp_factory/qwen4/RESULTS.md#greedy-queue-controls) separate warp intervals, CTA masks, global compaction and dynamic claims. Only 31 of 896 steps needed tickets after the first static wave. The compacted plan won even when no claims were needed. Count active entries and issued tickets separately before attributing a gain to load balancing.
* [repair.py](../../experiments/warp_factory/qwen4/repair.py) changes the order and cache policy of independent BF16 restores and the register ceiling per reduction shape. Preserve the consumer's FP32 accumulation order. Retest the output bound on different endings at fixed long prefixes. At 1,048,511 plus 28 prompt tokens the median number of rescored rows fell from 174,738.5 to 3,712.5 with four bits, saving 264.5 µs per step. Prefix length alone poorly predicts this work.
* A [long-context index experiment](../../experiments/warp_factory/qwen4/RESULTS.md#why-the-decoder-kept-direct-index-scoring) reproduced the cutoff inside each warp using four histogram counts per lane. This saved about 11 µs over publishing it separately on nine fixed queries. All four finalists lost against direct scoring during live decode. Recheck new key writes, variable candidate counts and selection together.

### Warp issue phases and runtime work in Qwen4

* `qwen4/pipeline.py` exposes issue points inside a warp stream, including individual trips of the ordered carry. Lookahead counts immutable inputs and binds the actual encoded allocation. The optional SM parity filter can omit hints. A real consumer still loads its own data after the original dependencies.
* When moving a residual reader, rotate its named-barrier group with it. Changing only the final warp can silently read unready partials in the short-context schedules. The direct long-context fold has no such intermediate group.
* `qwen4/adaptive.py` independently controls the FP32 query lifetime, next-trip BF16 key registers, three-bit row bounds and the original four-bit fallback. An activation norm is a cost signal. Only a certified upper bound compared with a scored row can eliminate work. Both paths feed the same exact queue and token commit.
