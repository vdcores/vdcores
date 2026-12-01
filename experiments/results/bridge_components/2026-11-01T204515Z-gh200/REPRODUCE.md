# Reproduction and provenance

These November 1 measurements used the uncommitted working source, copied to
`ubuntu@192.222.50.29:~/vdcores-bench` without `.git`, caches, prior results or
compiled objects/extensions. The measured sources in `measured-source.tar.gz`
match every entry in `source-sha256.json` and `results.json`. The extension's
SHA-256 is in `results.json`; no committed revision is claimed for this snapshot.

Hardware: one NVIDIA GH200 480GB, driver 580.105.08, Ubuntu aarch64, CUDA 12.8,
PyTorch 2.7.0 built with CUDA 12.8, GCC 11.4.0. The JSON records GPU utilization
and memory before measurement; `host-details-after.txt` records a subsequent
host inspection. No other GPU benchmark ran concurrently. CPU affinity and
GPU clocks were not pinned. The counter capability checks passed.

Only missing pybind11 3.1.0 was installed before these bridge runs. Build and run
from the archive root on that prepared host:

```bash
export CPATH="$(python3 -c 'import pybind11; print(pybind11.get_include())')${CPATH:+:$CPATH}"
export TORCH_CUDA_ARCH_LIST=9.0
export MAX_JOBS=2
python3 setup_handoff.py build_ext --inplace --build-temp build/handoff
python3 experiments/scripts/benchmark_bridge_components.py --iterations 1000 --warmup 100 --trials 3 --output-dir /tmp/new-bridge-result
```

The local copy/build wrapper was invoked as:

```bash
bash experiments/scripts/run_chain_on_host.sh ubuntu@192.222.50.29 /path/to/key.pem components
```

The wrapper rebuilt the extension for the chain, then checked that build before
running components. The retained `handoff-build.log` is the later incremental
build check, since the wrapper reuses its build log path. Exact compilation flags
are specified in the archived `setup_handoff.py`; the initial verbose build log
was overwritten by that incremental check. Source and extension hashes match
between the chain and components for their shared measured files.
