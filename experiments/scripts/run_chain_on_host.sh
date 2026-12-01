#!/usr/bin/env bash
# Copy, build, run a small benchmark, and retrieve its results.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash experiments/scripts/run_chain_on_host.sh USER@HOST /path/to/key.pem [chain|components|micro]" >&2
  exit 2
fi
target=$1
key=$2
experiment=${3:-chain}
case "$experiment" in
  chain) runner=benchmark_cpu_gpu_chain.py; result_group=cpu_gpu_chain ;;
  components) runner=benchmark_bridge_components.py; result_group=bridge_components ;;
  micro) runner=benchmark_bridge_components.py; result_group=bridge_micro ;;
  *) echo "Choose chain, components or micro" >&2; exit 2 ;;
esac
[[ -r "$key" ]] || { echo "Cannot read SSH key: $key" >&2; exit 2; }
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
run_name=$(date -u +%Y-%m-%dT%H%M%SZ)-gh200
result_path=experiments/results/$result_group/$run_name
ssh_options=(-i "$key" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15)
printf -v transport '%q ' ssh "${ssh_options[@]}"

rsync -az --exclude=.git --exclude=.agentlog --exclude=build \
  --exclude=__pycache__ --exclude=.pytest_cache --exclude='*.so' \
  --exclude='*.dylib' --exclude='*.o' --exclude='*.pyc' \
  --exclude='*.egg-info' --exclude=/experiments/results \
  -e "$transport" "$root/" "$target:vdcores-bench/"

ssh "${ssh_options[@]}" "$target" bash -s -- "$result_path" "$runner" "$experiment" <<'REMOTE'
set -euo pipefail
cd "$HOME/vdcores-bench"
python3 -c 'import pybind11' >/dev/null 2>&1 || python3 -m pip install --user pybind11
export CPATH="$(python3 -c 'import pybind11; print(pybind11.get_include())')${CPATH:+:$CPATH}"
export TORCH_CUDA_ARCH_LIST=9.0
export MAX_JOBS=2
mkdir -p build
if ! python3 setup_handoff.py build_ext --inplace --build-temp build/handoff > build/handoff-build.log 2>&1; then
  tail -60 build/handoff-build.log
  exit 1
fi
extra=()
if [[ "$3" == micro ]]; then extra=(--experiment all); fi
python3 "experiments/scripts/$2" \
  --iterations 1000 --warmup 100 --trials 3 --output-dir "$1" "${extra[@]}"
REMOTE

mkdir -p "$root/experiments/results/$result_group"
rsync -az -e "$transport" "$target:vdcores-bench/$result_path/" "$root/$result_path/"
echo "Results: $root/$result_path/README.md"
