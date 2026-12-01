# First CPU/GPU benchmark

Anant Gupta · October 25, 2026

**First comparison completed on GH200:** see the
[report and raw samples](../results/cpu_gpu_chain/2026-10-25-gh200/README.md).
The cleaned source and notification/continuation experiments were rebuilt and
measured November 1: [chain](../results/cpu_gpu_chain/2026-11-01T204345Z-gh200/README.md),
[components](../results/bridge_components/2026-11-01T204515Z-gh200/README.md).
The conventional [actual-attention feedback baseline](../results/vdcores_feedback/2026-11-01T205000Z-gh200/README.md)
passed changing-query reference checks and three timing trials. See the
[current overview](../README.md).
Data-placement and copy-mechanism comparisons remain future work.

## Purpose

Test whether our shared-counter handoff reduces the time for a small CPU/GPU
dependency chain. Start with the [component map and current status](../README.md).
Compare a complete task first; measure individual costs afterward.

## One task, two implementations

The implemented task uses 1,024 float64 GPU input values: GPU `a = sum(x*x)`,
CPU `b = 2a + 1`, then GPU `c = 3b`. Both methods use resident GPU input and
three ordinary coherent CPU float64 payload scalars. The custom counter is a
separate CPU int32 tensor. Arithmetic and payload access match.

| Traditional | Custom |
| --- | --- |
| GPU producer → CUDA completion observation → CPU reads result and computes → CPU publishes result and launches a normal GPU consumer | Same GPU producer → shared-counter notification → CPU reads result and computes → CPU publishes result and acknowledges → prequeued GPU consumer continues |

Check the final answer against a reference. Time from submitting the producer
to observing successor completion on the host. Allocate buffers before timing,
warm up both methods, alternate their order, and record raw samples plus median
and p95 over repeated trials. Record host-thread CPU time alongside latency; this includes more than polling.

The counter and payload must use a valid ownership/publication protocol for
the target machine. Hold the payload path fixed for this first coordination
comparison; changing it at the same time would mix two effects.

The new native routine implements both paths, including a plain non-waiting
traditional consumer. CUDA-event polling and counter polling run in native code;
Python dispatch is outside timing. Three trials each used 100 warmup pairs and
1,000 measured pairs, alternating method order. Two separate fixtures checked
correctness before timing. This completes the first standalone comparison.
The original-attention feedback runner is separate. November 1 established its
conventional baseline at 2.882–2.883 ms median across three trials; no custom
mechanism comparison is established for actual attention. Notification custom
medians were 10.5–10.9% lower, and continuation custom medians 59.2–61.5% lower,
under their different timing boundaries. These component medians must not be
added to reconstruct the full-chain measurement.

## After the basic comparison

- **Handoff versus launch:** release a prequeued consumer versus launch the
  same consumer from the CPU. Separately compare counter notification with
  CUDA completion observation.
- **Data placement:** no payload transfer, fresh CPU-to-GPU transfer, and data
  uploaded once and kept on the GPU. Label these separate cases because they
  perform different work. Include required CPU readback consistently.
- **Copy mechanism:** CPU-issued copy versus a defined custom path for the
  same bytes. The current counter is a signal, not a bulk copy. Clarify whether
  the intended comparison concerns host/device transfer or GPU-local tile movement.

Keep host timings and device timings separate. A measurement starting before
a GPU launch includes that launch; it is not isolated atomic latency.

Zhiyuan is investigating realistic workloads. Select the next workload from
those findings after the basic comparison is established.
