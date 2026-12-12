# VDCores

[![CUDA](https://img.shields.io/badge/CUDA-13.0-green?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20Extension-ee4c2c?logo=pytorch)](https://pytorch.org/)

VDCores is a research runtime and programming interface for modern asynchronous GPUs. It decouples GPU kernels into async executing memory and compute virtual cores and reconnects them through explicit dependencies.

Decoupling brings three key benefits:

**Asynchrony with Simplicity.** Kernel writers can focus on the computation logic while the runtime handles dynamic memory allocation, data movement, and dependency tracking under the hood. See a compact example in [`GEMV on VDCores`](include/task/gemv.cuh).

**Overlapping for free.** The VDCores runtime automatically exploits prefetching, overlap, and scheduling opportunities. Say goodbye to manually fusing stages or hand-engineering overlap for every single workload.

**Compose to adapt, on the fly.** Recompose VDCores memory, compute, and control blocks to explore schedules and swap execution plans. Adapt to changing resources or input batches by changing how VDCores instructions are connected.

Learn more about VDCores in our [paper](https://arxiv.org/abs/2605.03190) and
[blog post](https://mlsys.wuklab.io/posts/vdcores/).

## Llama 3.1-8B-Instruct Decoding Demo

The repository includes a decoding demo for `meta-llama/Llama-3.1-8B` in [`app/python/llama3/sched.py`](app/python/llama3/sched.py).

![VDCores Performance on LLama3.1](assets/llama3_8b_decoding_performance_bf16_handdraw_flat.png)




VDCores currently supports Hopper GPUs with 132SMs (eg, GH200, H100 NVL) . For the cleanest setup, we recommend starting from a fresh environment with CUDA 13.0, following [`setup.sh`](setup.sh) as the reference setup path.

Typical setup:

```bash
# 1) Build the runtime object and Python extension
make pyext

# 2) Provide a Hugging Face token for gated model access
export HF_TOKEN=...

# 3) Optimize runtime and run demo
python app/python/llama3/sched.py -w
make pyext
python app/python/llama3/sched.py -N 256 "Write a hello world in Python."
```

Notes:

- A clean environment with CUDA 13.0 is recommended. If you are setting up from scratch, use [`setup.sh`](setup.sh) as the reference.
- The build is currently configured for `sm_90a` in [`Makefile`](Makefile) and [`setup.py`](setup.py), so only Hopper-class GPUs are currently supported.
- The Python extension is packaged as `dae` and links [`src/torch_runtime.cu`](src/torch_runtime.cu) with [`src/runtime.cu`](src/runtime.cu) via `runtime.o`.

## WarpFactory text generation

Run batch-one greedy inference on Hopper with a BF16 Llama 3.2 1B or Llama 3.1 8B checkpoint. The demo accepts a prompt argument or reads it from stdin. By default it generates until EOS or the end of the context window. Set an optional output limit with `-N` and add `--ignore-eos` for an exact output length. The count includes the first token and any EOS. [Build and validation workflow](agents/workflows/warp-inst-validation.md)

```sh
python app/python/warp_factory/generate.py --model "$SNAPSHOT" --chat --timings \
    "What is the capital of France?"
python app/python/warp_factory/generate.py --model "$SNAPSHOT" --timings --ignore-eos -N 256 - < prompt.txt
```

To reuse the captured decoder for different prompts and output lengths, keep one generator in the Python process. It loads the model and captures on the first nonempty generation request. The default 131,072-position KV cache takes 4 GiB for 1B or 16 GiB for 8B. To reserve a smaller cache, pass `--max-context 16384` on the command line or `max_context=16384` to the constructor.

```python
from app.python.warp_factory.generate import TextGenerator

generator = TextGenerator("unsloth/Llama-3.2-1B-Instruct")
print(generator.generate("What is the capital of France?", chat=True))
print(generator.generate("Describe the Eiffel Tower.", chat=True, max_new_tokens=97))
```

The default `--token-link auto` selects how sampling prepares the next input. On 1B the last sampling block gathers the next embedding. On 8B a programmatic dependent launch (PDL) can prefetch the next layer-zero QKV weights during sampling. Use `--token-link cuda` for ordinary sequential replay. [H100 connection and length measurements](agents/knowledge/warp-factory.md)

With the full 131,072-position cache, automatic KV scheduling uses the H100 search results for both models. The 1B decoder switches among five regions as the cache grows. The 8B decoder uses one placement throughout. Smaller cache allocations and explicit attention links retain their existing schedules. Pass a completed search report with `--kv-policy` to replay it. [Continue the profile and optimization loop](agents/workflows/warp-inst-validation.md#continue-the-search-over-the-full-kv-window)

The [reduction search](agents/workflows/warp-inst-validation.md#rewrite-reductions-and-profile-their-placements) can also change the split count, merge tree, arithmetic and layers that use a layout. These profiles are opt-in because reassociating FP32 operations can change the generated tokens.

The decode timer starts after the full prompt has produced its first output token. The demo reports setup and prefill separately. The per-token number divides decode GPU time by the actual number of subsequent output tokens, including a decoded EOS. A request with zero decode steps has no per-token sample. Text goes to stdout and timing goes to stderr.

## Getting Started

The codebase is organized around three layers:

- `include/dae/` and `src/`: the core runtime, virtual core abstractions, queues, allocators, launcher plumbing, and CUDA backend. Good entry points are [`include/dae/runtime.cuh`](include/dae/runtime.cuh), [`include/dae/virtualcore.cuh`](include/dae/virtualcore.cuh), [`src/runtime.cu`](src/runtime.cu), and [`src/torch_runtime.cu`](src/torch_runtime.cu).
- `include/task/`: kernel task building blocks such as attention, GEMV, RMSNorm, RoPE, SiLU, WGMMA, and argmax. Start with [`include/task/attention.cuh`](include/task/attention.cuh), [`include/task/gemv.cuh`](include/task/gemv.cuh), and [`include/task/rms_norm.cuh`](include/task/rms_norm.cuh).
- `python/dae/` and `app/python/`: Python-side model building and schedule composition. Start with [`python/dae/launcher.py`](python/dae/launcher.py), [`python/dae/schedule.py`](python/dae/schedule.py), and [`python/dae/model.py`](python/dae/model.py). End-to-end examples live in [`app/python/llama3/`](app/python/llama3) and [`app/python/qwen3/`](app/python/qwen3).

If you are new to the repository (as a model programmer want to play with schedules), a practical path is:

1. Build the extension with `make pyext`.
2. Read a small application example in [`app/python/`](app/python/) or jump directly to full LLM inference example [`app/python/llama3/sched.py`](app/python/llama3/sched.py).
3. Follow how Python schedules map to task primitives and runtime instructions through `launcher.py`, `schedule.py`, and the task headers.

## Contact and Reference

Contacts:

- Zhiyuan Guo, zhiyuang@cornell.edu
- Zijian He, zih015@ucsd.edu

Reference:

- Zijian He, Adrian Sampson, Yiying Zhang, Zhiyuan Guo, "VDCores: Resource Decoupled Programming and Execution for Asynchronous GPU", arXiv 2026, https://arxiv.org/abs/2605.03190
- Zhiyuan Guo, Zijian He, Adrian Sampson, and Yiying Zhang, “VDCores: A Runtime for Modern Async GPUs.” https://mlsys.wuklab.io/posts/vdcores/
