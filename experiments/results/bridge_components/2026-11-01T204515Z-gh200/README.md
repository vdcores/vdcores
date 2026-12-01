# Bridge component measurements

Run: 2026-11-01T204502Z (UTC).

Standalone bridge only. These experiments do not execute the VDCores VM.

## Notification

GPU sums 1,024 squared resident values; CPU observes and reads the result. Traditional polls a CUDA event; custom polls the producer's shared counter.

Host time before producer submission through CPU reading its output. Includes launch, reduction, notification and observation; excludes final stream drain. This is submission-to-observation latency, not pure atomic latency.

| Trial | Traditional median / p95 (us) | Custom median / p95 (us) | Median reduction |
| --- | ---: | ---: | ---: |
| 1 | 8.544 / 9.344 | 7.616 / 8.384 | 10.86% |
| 2 | 8.576 / 9.311 | 7.680 / 8.287 | 10.45% |
| 3 | 8.672 / 9.408 | 7.744 / 8.384 | 10.70% |

Correctness: 6,608 operations checked against exact CPU references, including two input fixtures and warmup. Negative reduction means a regression.

## Continuation

CPU writes b; GPU computes c=3b. Traditional launches a plain consumer. Custom releases an already-running consumer, whose readiness was confirmed before timing.

Host time before writing b through consumer stream completion. Excludes custom prelaunch and readiness polling, and excludes calculating b. Includes publication, launch or release, arithmetic and common completion observation. This measures the benefit when a waiting consumer is already available, not its total cost.

| Trial | Traditional median / p95 (us) | Custom median / p95 (us) | Median reduction |
| --- | ---: | ---: | ---: |
| 1 | 7.488 / 8.064 | 2.880 / 3.200 | 61.54% |
| 2 | 7.520 / 8.192 | 3.040 / 3.584 | 59.57% |
| 3 | 7.456 / 8.096 | 3.040 / 3.104 | 59.23% |

Correctness: 6,608 operations checked against exact CPU references, including two input fixtures and warmup. Negative reduction means a regression.

Each experiment uses 3 trials, 100 warmup pairs and 1000 measured pairs per trial, alternating method order each pair.

Both methods use the same arithmetic and coherent host scalar payloads. Allocation, Python dispatch and correctness assertions are outside timing. Host-thread CPU time is recorded separately in the JSON; its interval also includes wall-clock read overhead.

These are separate operating conditions. Do not add their medians or subtract them from the full-chain result to claim an exact breakdown. A waiting kernel occupies GPU resources; this test has no competing workload. Neither experiment measures bulk copies or establishes application performance.

[Raw samples, CPU-time summaries, versions and source hashes](results.json).

[Reproduction, measured source archive and host context](REPRODUCE.md).
