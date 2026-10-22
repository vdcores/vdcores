# What we are building

## The basic problem

A GPU finishes some work. A CPU must use its result, make a decision, and let
the GPU continue. The useful computation may be short, so waiting, moving
data, and submitting the next GPU operation can dominate the total time.

There are three separate questions:

1. **Who knows the work is finished?** A completion signal answers this.
2. **Where are the result bytes?** A copy or suitable shared-memory access
   makes them available to the next processor. A signal alone does not.
3. **Who starts the next operation?** The CPU can issue another launch, or
   already-queued GPU work can wait for its dependency and then continue.

Our custom counter addresses notification/dependency release. It does not
automatically move data, remove every launch, or choose the best processor.

## The original VDCores runtime

Python prepares GPU instruction streams. On the GPU, compute virtual cores do
the arithmetic, while memory virtual cores load/store tiles and manage their
availability. Ready/completion tokens connect these roles. This is GPU-local
resource decoupling; extending dependencies to CPU work is the research topic.

Do not confuse GPU global-memory-to-shared-memory tile movement inside VDCores
with host CPU-memory-to-GPU-memory transfers. They are different boundaries.

## Component boundaries

Paths below are relative to the repository root.

| Component | Input -> output | Implementation | Boundary / status |
| --- | --- | --- | --- |
| Original GPU VM | GPU instructions and buffers -> computed GPU output | `src/runtime.cu`, `include/dae/`, `include/task/` | Existing memory/compute virtual cores; not ported to A100 |
| Original Python Launcher | App schedule/tensors -> GPU launch and completion | `python/dae/launcher.py`, `app/python/attention_split_kv.py` | Interface reused by real-VM experiments; unchanged by the host prototypes |
| Coherent signal bridge | GPU completion / CPU acknowledgement -> shared counter states | `src/torch_handoff.cu`, optional `setup_handoff.py` | Separate extension; requires verified cross-device memory/atomic capabilities |
| Host readiness and placement | Dependencies, costs, queue estimates -> eligible task/device | `python/dae/heterogeneous.py`, `placement.py`, `graph_execution.py` | Shared Python/reference helpers; not new GPU instruction lowering |
| Standalone native loop | Synthetic frame -> feature -> control -> next frame | `experiments/native/embedded_loop.cpp` | Fixed graph and persistent CPU workers; not a general VDCores CPU VM |
| Reference transports/workloads | CPU/GPU task arguments -> owned output and completion | `experiments/python/dae_experiments/embedded_backends.py`, `camera_control.py` | Ordinary Torch CUDA or CPU execution; A100 reference evidence only |
| Actual-attention binding | CPU query -> original VDCores attention -> CPU control -> next query | `experiments/python/dae_experiments/attention_feedback.py` | Stream completion plus readback; CPU-tested preparation, hardware-pending |
| Measurement/reporting | Matched trial setup -> raw data and summaries | `experiments/scripts/`, `experiments/results/` | Does not become part of the production runtime; scope labels must survive plotting |

## Follow one old GH200 iteration

1. CPU launches the real split-attention workload.
2. A small GPU signal operation follows attention on its stream. A GPU consumer
   is queued ahead of time to wait for the CPU acknowledgement.
3. CPU observes the shared counter and runs a dot product on a prepared CPU
   input, then changes the counter to acknowledge completion.
4. The queued GPU consumer observes the acknowledgement, computes its dot
   product, and signals final completion.

The CPU dot product does **not** consume the attention tensor in this old
experiment. It tests a control dependency across processors. Also, the signal
and waiting consumer are separate queued CUDA operations, not a demonstrated
notification opcode inside the VDCores VM.

Its matched legacy blocking baseline waits for attention, runs the same CPU
dot, then launches the same GPU consumer with its dependency already satisfied.
That baseline still uses the custom consumer wrapper. A fully traditional
non-waiting consumer is a useful additional baseline, not an already measured
component comparison.

The recorded 3.389 -> 2.847 ms result includes the entire fixed chain. It cannot
tell us the isolated cost of the counter, kernel launch, or bulk data transfer.

## Follow one newly prepared feedback iteration

```mermaid
flowchart LR
    Q[CPU prepares query] --> U[Copy query into existing GPU buffer]
    U --> A[Original VDCores attention]
    A --> R[Observe stream completion and read output to CPU]
    R --> C[CPU controller uses attention result]
    C -->|changes next query| Q
```

Here the CPU controller really consumes the attention output. The binding
keeps GPU tensor addresses fixed and gives the CPU an owned output copy before
reusing the GPU buffer. This is a small computational feedback loop, not yet
a validated robotics application or a new coherent-counter path. It has not
been executed on real Hopper hardware.

## How to read the existing results

- **GH200 fixed chain:** demonstrates an end-to-end benefit in the recorded
  setup from avoiding a later host submission boundary. It is one specific chain.
- **A100 reference graphs:** study ordinary Torch scheduling, device choice,
  and queueing. They do not measure the original VDCores GPU VM.
- **CPU fake-Launcher tests:** check ownership, feedback, cleanup, and API use.
  They establish neither GPU correctness nor a speedup.
- **Prepared attention feedback:** concrete source exists; real execution,
  repeated-launch behavior, and performance remain hardware validation gates.

Read [the benchmark plan](BENCHMARK_PLAN.md) next. Its purpose is to separate
the costs that the older end-to-end experiments bundled together.
