"""How does the matched bridge behave when the CPU stage takes longer?"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from benchmark_cpu_gpu_chain import ROOT, collect_environment, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pauses-us', type=int, nargs='+', default=[0, 25, 100])
    parser.add_argument('--iterations', type=int, default=1000)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if any(p < 0 or p > 1000000 for p in args.pauses_us) or args.iterations <= 0 or args.warmup < 0 or args.trials <= 0:
        parser.error('invalid pause or run count')
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')
    directory = args.output_dir or ROOT / 'experiments/results/cpu_pause' / stamp
    if directory.exists():
        parser.error('choose a fresh output directory')

    import torch
    from dae import handoff_runtime

    environment = collect_environment(torch, handoff_runtime,
        ["experiments/scripts/benchmark_cpu_pause.py"])
    fixtures = [[i % 17 - 8 for i in range(1024)], [(i * 7) % 23 - 11 for i in range(1024)]]
    inputs = [torch.tensor(values, dtype=torch.float64, device='cuda') for values in fixtures]
    expected = [float(sum(v * v for v in values)) for values in fixtures]
    payload = torch.empty(3, dtype=torch.float64, device='cpu')
    counter = torch.zeros(1, dtype=torch.int32, device='cpu')
    validations = []
    for fixture, (device_input, reference) in enumerate(zip(inputs, expected)):
        check = handoff_runtime.benchmark_cpu_gpu_chain(device_input, payload, counter, reference, 0, 2, 0)
        validations.append({'fixture': fixture, 'checked_chains': check['checked_chains']})
    results = []
    for pause in args.pauses_us:
        trials = []
        for trial in range(args.trials):
            run = dict(handoff_runtime.benchmark_cpu_gpu_chain(
                inputs[0], payload, counter, expected[0], args.warmup, args.iterations, pause))
            run['trial'] = trial + 1
            for method in ('traditional', 'custom'):
                run[method]['summary'] = {metric: summarize(run[method][metric])
                    for metric in ('latency_ns', 'host_thread_cpu_ns')}
            trials.append(run)
            normal = run['traditional']['summary']['latency_ns']['median_ns'] / 1000
            custom = run['custom']['summary']['latency_ns']['median_ns'] / 1000
            print(f'pause {pause} us, trial {trial+1}: {normal:.3f} vs {custom:.3f} us', flush=True)
        results.append({'requested_pause_us': pause, 'runs': trials})
    result = {'experiment': 'matched_chain_with_cpu_pause', 'created_at_utc': stamp,
              'scope': 'standalone bridge; simulated CPU delay between GPU stages, not useful CPU computation',
              'timing': 'host time before producer submission through consumer completion, including CPU pause',
              'configuration': vars(args) | {'output_dir': str(directory)},
              'environment': environment,
              'validation': validations, 'conditions': results}
    lines = ['# CPU pause sensitivity', '',
             'The same data-dependent GPU → CPU → GPU chain runs with a requested 0, 25, or 100 µs sleep after the GPU result becomes visible to the CPU. Both methods pause at the same point. The pause simulates a longer CPU stage; it performs no useful calculation.', '',
             f'Each condition: {args.trials} trials, {args.warmup} warmup pairs and {args.iterations} measured pairs per trial, alternating method order. Correctness is checked after every pair.', '',
             '| Requested pause | Trial | Traditional median / p95 (µs) | Custom median / p95 (µs) | Difference (µs) |',
             '| ---: | ---: | ---: | ---: | ---: |']
    for condition in results:
        for run in condition['runs']:
            n,c=[run[m]['summary']['latency_ns'] for m in ('traditional','custom')]
            lines.append(f"| {condition['requested_pause_us']} | {run['trial']} | {n['median_ns']/1000:.3f} / {n['p95_ns']/1000:.3f} | {c['median_ns']/1000:.3f} / {c['p95_ns']/1000:.3f} | {(n['median_ns']-c['median_ns'])/1000:.3f} |")
    lines += ['', 'Interpretation: requested sleep is not the actual elapsed CPU interval. Python dispatch, setup and checks are excluded from timing. The 0 µs condition is a new run of the original full chain. A longer wait keeps the custom GPU consumer resident, so this test does not measure its resource cost under competing GPU work.', '', '[Raw samples and source hashes](results.json).']
    directory.mkdir(parents=True)
    (directory / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (directory / 'README.md').write_text('\n'.join(lines)+'\n')
    print(f'Saved {directory}')


if __name__ == '__main__':
    main()
