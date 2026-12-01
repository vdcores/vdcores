# VDCores presentation script

About 7–9 minutes with pauses to explain the diagrams and results.

## Slide 1: Introduction

I’ve been working on how to handle a CPU calculation between two GPU operations in VDCores. Following Zhiyuan’s feedback, I started by separating the components and building a small comparison against the traditional approach. I’ll go through the three bridge experiments we ran, then the baseline using actual VDCores attention.

## Slide 2: What we built

The VDCores GPU runtime already existed. Our additions are the shared-counter bridge, the CPU feedback code, and the benchmarks. The counter tells the CPU or GPU that a result is ready. The numerical result lives in a separate buffer. The GPU consumer then uses the CPU’s result. The bridge is currently separate from the VDCores instruction runtime; we haven’t added a CPU instruction to that runtime.

## Slide 3: Experiments and measurement

We asked three small questions first: does the whole chain get faster, how quickly can the CPU observe a GPU result, and how quickly can the GPU continue after the CPU finishes? Both methods use the same arithmetic and buffers. We ran three trials, alternating which method went first, with warmups before measurement. The fourth experiment establishes a working attention feedback baseline.

## Slide 4: 1. Complete chain: task and comparison

The task starts with the GPU summing 1,024 squared input values. The CPU takes that actual result, doubles it and adds one. The GPU then multiplies the CPU result by three. Every stage depends on the previous output. In the baseline, the CPU checks a CUDA event, calculates its result, and launches the consumer. In our method, the consumer is queued early. The CPU checks a shared counter and updates it when its calculation is ready. We time from submitting the producer through the consumer finishing.

## Slide 5: 1. Complete chain: results

The baseline took around 16 microseconds, and our method took around 12. That is about 26 to 27 percent lower median latency across the three trials. The dots show the 95th percentile, which gives a sense of slower samples as well. All correctness checks passed. This is the main result: the bridge helps this small dependency chain. It doesn’t yet establish a speedup for a full VDCores application.

## Slide 6: 2. Notification: task and comparison

The second experiment stops after the first handoff. The GPU calculates the same sum, and the CPU reads it. The baseline uses a CUDA event to tell the CPU it can read. Our method uses the counter. There’s no CPU arithmetic or second GPU operation here. The timer includes submitting and running the producer, and ends after the CPU reads its output.

## Slide 7: 2. Notification: results

The counter path saved about nine-tenths of a microsecond, around eleven percent. So there is a benefit on the notification side, but it is relatively small. This includes the producer’s launch and computation, rather than measuring an individual atomic operation. There is also a difference in when readiness is reported: the counter can announce the data before the kernel exits, while the event waits for the preceding GPU work to finish.

## Slide 8: 3. Continuation: task and comparison

The third experiment focuses on the other handoff. We start with a prepared CPU value, and the GPU multiplies it by three. The baseline writes that value and launches the GPU consumer. Our method writes the value and releases a consumer that is already running and waiting. We start timing just before the CPU write and stop when the GPU finishes. Getting the waiting consumer ready happens before this timer starts.

## Slide 9: 3. Continuation: results

This saved about four and a half microseconds, with the measured interval falling from around seven and a half to around three. That suggests prelaunching the consumer is useful when we already know what work comes next. But the roughly sixty percent reduction excludes preparing the waiting consumer. The full-chain experiment includes queuing it. Waiting also uses GPU resources, and we haven’t tested the effect on competing work. These component medians aren’t an additive breakdown of the full-chain result.

## Slide 10: 4. Attention feedback: task and baseline

We also built a loop around actual VDCores attention. The CPU prepares a query, the GPU runs attention using key and value data already resident there, and the CPU reads the output. It computes the output’s RMS magnitude and uses a small control formula to change the next query. The feedback formula is synthetic, but the data dependency is real. This version uses ordinary blocking completion and readback. We have not built or run the custom-counter attention comparison yet.

## Slide 11: 4. Attention feedback: results

The loop took about 2.88 milliseconds per iteration, consistently across three trials. That includes query preparation, transfers, runtime setup, attention, and CPU feedback. We checked six selected outputs against the reference implementation; they passed, with final normalized error around 0.2 percent. Other iterations were checked for finite output. This gives us a working baseline. The next question is whether saving a few microseconds on coordination makes a useful difference in this larger loop.

## Slide 12: The next experiments

The immediate next test is to add controlled CPU pauses and see how the benefit changes as the CPU stage gets longer. That code is prepared but hasn’t been run on hardware. After that, we want to compare a few payload sizes and data placements, then connect the custom bridge to the attention baseline. The GH200 instance is gone, so those measurements need a new machine. The application comparison is still the main missing result.

## Slide 13: Code and evidence

The raw measurements, measured source versions, and reproduction instructions are saved locally. We can reproduce the charts and inspect the existing results even though the instance is gone. I’ll leave these references up for questions.
