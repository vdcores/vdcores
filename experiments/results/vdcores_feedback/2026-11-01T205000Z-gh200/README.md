# Conventional actual-VDCores attention feedback

Run: 2026-11-01T20:46:54.309316+00:00

Actual original VDCores split attention passed repeated changing-query validation on one idle GH200. This records a conventional serial feedback baseline; there is no custom bridge comparator in this run.

| Trial | Median (ms) | p95 (ms) | Final normalized mean error |
| --- | ---: | ---: | ---: |
| 1 | 2.883183 | 3.015268 | 0.00206327 |
| 2 | 2.882430 | 3.012613 | 0.00206327 |
| 3 | 2.883167 | 3.014980 | 0.00206327 |

Each trial used 10 warmup and 100 measured iterations. The base query and controller state restart for each trial; the same allocated GPU buffers and Launcher are reused. Each iteration derives a CPU query from the prior output-dependent control, updates the query in place, clears output, launches the original VM attention, reads the full output to CPU, and computes RMS plus the next control value.

Timing uses the Python host clock around that whole iteration. It includes query preparation/copy, output clear, per-call Launcher instruction/descriptor setup and synchronization, GPU attention, conversion/readback and CPU control. It excludes initial app construction, base-query capture, and the reference checks. It is neither isolated GPU kernel timing nor a custom handoff speedup.

Workload: BF16, one request, 32 query heads / 8 KV heads, head dimension 128, KV sequence length 32,768, two splits, 16 SM blocks, 202 KiB requested dynamic shared memory. The readback converts all 4,096 output elements to float32 before copying to CPU.

## Correctness coverage

Three changing-query frames were checked against the existing app’s `gqa_ref()` before timing. Their normalized mean absolute errors were:
- Frame 0: 0.00200238 (0.2002%).
- Frame 1: 0.00195938 (0.1959%).
- Frame 2: 0.00196148 (0.1961%).

The final output of each of the three timed trials was also checked against that reference (0.2063% normalized mean error). The original 5% normalized mean error budget was unchanged. All 333 executed frames produced finite RMS values; the 300 timed frames were not individually compared against the reference. This validates this fixed app/schedule and these changing queries, not arbitrary attention configurations. The retained CPU wiring tests also passed: 3 tests.

## Environment and provenance

Ubuntu aarch64, NVIDIA GH200 480GB, driver 580.105.08, system CUDA 12.8 and PyTorch 2.7.0/CUDA 12.8, GCC 11.4.0. GPU utilization immediately before measurement was 0% with 6 MiB used. Chain, components and attention ran sequentially. No CPU affinity or GPU clocks were pinned. Host details after the run are in `host-details-after.txt`.

Only missing PyBind11 3.1.0, pytest 9.2.0 and CUTLASS/CuTe headers were added. CUTLASS v3.9.2 did not provide `cute/algorithm/tensor_reduce.hpp`; the failed build log is retained. CUTLASS v4.0.0 at `b995f933179c22d3fe0d871c3a53d11e4681950f` supplied that existing dependency and built successfully without runtime/source or CUDA toolkit changes.

`results.json` records raw frame latencies/control/RMS, reference errors, versions, extension hash and 104 source hashes. `measured-source.tar.gz` contains every hashed file, generated operator includes, the retained CPU test, and the package initializer/build metadata needed to reconstruct this uncommitted working snapshot. Every archived file was checked against the corresponding recorded hash after retrieval. The CUTLASS dependency is identified by its upstream commit rather than duplicated in the archive. Build logs and the app-emitted operator selection are retained.

## Reproduction

From the extracted measured-source archive on a matching prepared GH200 host:

```bash
git clone --depth 1 --branch v4.0.0 https://github.com/NVIDIA/cutlass.git "$HOME/vdcores-deps/cutlass-v4.0.0"
export CPATH="$HOME/vdcores-deps/cutlass-v4.0.0/include:$(python3 -c 'import pybind11; print(pybind11.get_include())')${CPATH:+:$CPATH}"
export TORCH_CUDA_ARCH_LIST=9.0
export MAX_JOBS=2
export DAE_COMPUTE_OPS=OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim_split,OP_ATTN_SPLIT_POST_REDUCE,OP_TERMINATEC
make PYTHON=python3 pyext
PYTHONPATH=python python3 app/python/attention_split_kv.py -w build/attention-compute-ops.vdcore.build
python3 -m pytest -q experiments/tests
timeout 180s python3 experiments/scripts/run_vdcores_feedback.py --iterations 100 --warmup 10 --trials 3 --output /tmp/new-feedback.json
```

The exact build used the explicit operator list before emitting it from the app; the emitted list matched all three selected operators. This result directory name is a run label; the exact start timestamp is recorded in `results.json`.
