# VDCores Operator Semantics

This note records the field meanings and state effects of the operators defined in the checked-in runtime sources.

Primary references:

- [include/dae/context.cuh](/home1/11362/depctg/vdcores/include/dae/context.cuh)
- [include/dae/opcode.cuh.inc](/home1/11362/depctg/vdcores/include/dae/opcode.cuh.inc)
- [include/dae/compute_dispatch.cuh](/home1/11362/depctg/vdcores/include/dae/compute_dispatch.cuh)
- [include/dae/pipeline/allocwarp.cuh](/home1/11362/depctg/vdcores/include/dae/pipeline/allocwarp.cuh)
- [include/dae/pipeline/ldwarp.cuh](/home1/11362/depctg/vdcores/include/dae/pipeline/ldwarp.cuh)
- [include/dae/pipeline/stwarp.cuh](/home1/11362/depctg/vdcores/include/dae/pipeline/stwarp.cuh)
- [python/dae/instructions.py](/home1/11362/depctg/vdcores/python/dae/instructions.py)

## Instruction Formats

### `CInst`

- layout:
  - `opcode`
  - `args[0..2]`
- all args are `uint16`

### `MInst`

- layout:
  - `opcode`
  - `size`
  - `num_slots`
  - `arg`
  - `address` or `coords[4]`
- helpers:
  - `nslot()`
    - low 6 bits of `num_slots`
  - `bar()`
    - upper bits of `num_slots`

## Memory-Opcode Flags

The low 6 opcode bits are flags:

- `ALLOCATE`
  - allocator-backed op
- `WRITEBACK`
  - store-side op
- `GROUP`
  - apply `LoopM` resource-group shift to `num_slots/arg`
- `JUMP`
  - after this allocating op, use the active `RepeatM` loop-back path
- `BARRIER`
  - use the global `bars[]` dependency table
- `PORT`
  - route load work to load port `1` instead of `0`

## Memory Operators

The memory-op registry declared in [include/dae/opcode.cuh.inc](/home1/11362/depctg/vdcores/include/dae/opcode.cuh.inc) is:

- `OP_TERMINATE`
- `OP_REPEAT`
- `OP_LOOP`
- `OP_SHIFT_RESOURCE`
- `OP_ISSUE_BARRIER`
- `OP_CC0`
- `OP_CC0_ROW_BYTES`
- `OP_ALLOC_REG_LOAD`
- `OP_ALLOC_TMA_LOAD_1D`
- `OP_ALLOC_TMA_LOAD_TENSOR_1D`
- `OP_ALLOC_TMA_LOAD_2D`
- `OP_ALLOC_TMA_LOAD_3D`
- `OP_ALLOC_TMA_LOAD_4D`
- `OP_ALLOC_TMA_LOAD_5D_FIX0`
- `OP_ALLOC_WB_REG_STORE`
- `OP_ALLOC_WB_TMA_STORE_1D`
- `OP_ALLOC_WB_TMA_STORE_2D`
- `OP_ALLOC_WB_TMA_STORE_3D`
- `OP_ALLOC_WB_TMA_STORE_4D`
- `OP_ALLOC_WB_TMA_STORE_5D_FIX0`
- `OP_ALLOC_WB_TMA_REDUCE_ADD_2D`
- `OP_ALLOC_WB_TMA_REDUCE_ADD_3D`
- `OP_ALLOC_WB_RAW_ADDRESS`

### Control-flow and non-alloc ops

- `OP_TERMINATE`
  - fields:
    - none
  - effect:
    - stop the alloc warp
    - push `SLOT_END` to both load ports

- `OP_REPEAT`
  - fields:
    - `size` = repeat count
    - `address` or `coords` = per-iteration delta
    - low byte of `num_slots` = first lane/register to seed
    - high byte of `num_slots` = end lane/register
    - `arg == 0` = legacy repeat mode
    - `arg & 0x8000` = counter-derived offset mode
    - `arg & 0x4000` = add the selected counter value to the repeat count
    - `arg & 0x2000` = accumulate into `gpr[1]` instead of replacing it
    - `arg & 0x00ff` = source memory-loop counter lane in counter mode
  - effect:
    - seed `gpr[0]` and clear `gpr[1]`
    - in counter mode, seed `gpr[1] = delta * shfl(jmp_cnt, arg & 0x00ff)`
    - when not in accumulate mode, set `loop_counter = size`, or `size + shfl(jmp_cnt, arg & 0x00ff)` in count-counter mode
    - in accumulate mode, add the selected delta contribution into `gpr[1]` without resetting `loop_counter` or `loop_start_pc`; this supports combined token/block address offsets before one allocating instruction
    - later allocating `JUMP` instructions consume this repeat state
    - `RepeatM.offsetByCounters(...)` keeps the original zero seed active and writes accumulated contributions into the lane selected by the final consumer's `pc - loop_start_pc`
    - set `loop_start_pc = pc + 1` when not in accumulate mode
  - registers changed:
    - `loop_counter`
    - `loop_start_pc`
    - selected lanes of `gpr[0]`
    - selected lanes of `gpr[1]`

- `OP_LOOP`
  - fields:
    - `size` = trip count
    - `num_slots` = control lane whose per-thread `jmp_cnt` owns this loop
    - `coords[0]` = jump target pc
    - packed `coords[2:3]` = group-shift increment
  - effect:
    - update `next_pc`
    - update the resource-group `shift`
    - does not allocate or touch shared memory directly
  - registers changed:
    - control lane `jmp_cnt`
    - `next_pc`
    - `shift`

- `OP_ISSUE_BARRIER`
  - fields:
    - encoded barrier id in `num_slots`
  - effect:
    - alloc warp spins until `bars[bar] == 0`

- `OP_CC0`
  - fields:
    - `address` = pointer to token id
    - `arg` = log2(row_bytes)
  - effect:
    - read token id with an L2-cached global load
    - set `loop_counter = 1`
    - set `loop_start_pc = pc + 1`
    - seed lane `0` of `gpr[1] = token << arg`
    - next allocating op sees an address offset for embedding-row selection
  - registers changed:
    - `loop_counter`
    - `loop_start_pc`
    - lane `0` of `gpr[1]`

- `OP_CC0_ROW_BYTES`
  - fields:
    - `address` = pointer to token id
    - `size` = row width in bytes
  - effect:
    - same role as `OP_CC0`, but uses `token * size` for non-power-of-two row widths
    - reads the token id with the same L2-cached global load as `OP_CC0`
    - also sets `loop_counter = 1` and `loop_start_pc = pc + 1`
  - registers changed:
    - `loop_counter`
    - `loop_start_pc`
    - lane `0` of `gpr[1]`

- `OP_SHIFT_RESOURCE`
  - fields:
    - not documented by a checked-in Python wrapper
  - effect:
    - declared in the opcode registry, but there is no checked-in `allocwarp` case for it in this snapshot
  - status:
    - declared but unhandled in the checked-in runtime path

### Load-side allocating ops

- `OP_ALLOC_TMA_LOAD_1D`
  - fields:
    - `size` = byte count
    - `address` = global source pointer
  - effect:
    - allocate normal shared-memory slots
    - async copy global bytes into the slot span
    - publish a ready token to `m2c`

- `OP_ALLOC_TMA_LOAD_TENSOR_1D`
  - fields:
    - `arg` = TMA descriptor index
    - `address` = 1D tensor coordinate
    - `size` = byte count
  - effect:
    - issue 1D descriptor-backed TMA load into shared memory

- `OP_ALLOC_TMA_LOAD_2D`
  - fields:
    - `arg` = descriptor index
    - `coords[0:1]` = tensor coords
    - `size` = byte count
  - effect:
    - issue 2D TMA load

- `OP_ALLOC_TMA_LOAD_3D`
  - fields:
    - `arg` = descriptor index
    - `coords[0:2]`
    - `size`
  - effect:
    - issue 3D TMA load

- `OP_ALLOC_TMA_LOAD_4D`
  - fields:
    - `arg` = descriptor index
    - `coords[0:3]`
    - `size`
  - effect:
    - issue 4D TMA load

- `OP_ALLOC_TMA_LOAD_5D_FIX0`
  - fields:
    - `arg` = descriptor index
    - `coords[0:3]`
    - `size`
  - effect:
    - issue 5D TMA load with hardcoded leading coordinate `0`

Barrier behavior for load ops:

- if `BARRIER` is set and `WRITEBACK` is not set, the load warp waits for `bars[bar] == 0` before issuing the load

### Store-side / writeback ops

- `OP_ALLOC_WB_TMA_STORE_1D`
  - fields:
    - `size`
    - `address` = global destination pointer
  - effect:
    - store warp copies shared-memory slot contents to global memory

- `OP_ALLOC_WB_TMA_STORE_2D`
- `OP_ALLOC_WB_TMA_STORE_3D`
- `OP_ALLOC_WB_TMA_STORE_4D`
- `OP_ALLOC_WB_TMA_STORE_5D_FIX0`
  - fields:
    - `arg` = descriptor index
    - `coords[...]` = tensor destination coordinates
    - `size`
  - effect:
    - store warp issues descriptor-backed TMA store from shared memory

- `OP_ALLOC_WB_TMA_REDUCE_ADD_2D`
- `OP_ALLOC_WB_TMA_REDUCE_ADD_3D`
  - fields:
    - same shape as the matching TMA store ops
  - effect:
    - store warp issues `cp.reduce.async ... add` instead of plain store

Barrier behavior for writeback ops:

- if `BARRIER` is set, the store warp waits for the async store to complete and then decrements `bars[bar]`

### Pseudo-register and raw-address ops

- `OP_ALLOC_WB_REG_STORE`
  - fields:
    - `size` = register id
    - `nslot()` = size of the remembered slot span
  - observed effect:
    - loader computes the allocated slot mask and records it in `regFile[reg_id]`
    - loader also publishes that mask to `m2c` with the sign bit set
  - practical meaning:
    - this op captures a shared-memory slot span so later `RegLoad(reg_id)` can re-emit it without a fresh TMA load

- `OP_ALLOC_REG_LOAD`
  - fields:
    - `size` = register id
    - `nslot()` is encoded as a special slot id in Python
  - observed effect:
    - loader publishes `regFile[reg_id]` to `m2c`
  - practical meaning:
    - reload a previously remembered slot mask

- `OP_ALLOC_WB_RAW_ADDRESS`
  - fields:
    - `nslot()` is a special slot id
    - `arg` is also set to that slot id in Python
    - `address` = raw global pointer
  - observed effect:
    - allocator bypasses normal slot allocation
    - the pointer becomes available through `st_insts[special_slot].address`
  - practical meaning:
    - carry raw global pointers through the VM for compute kernels that write or read global memory directly

## Compute Operators

The compute-op registry declared in [include/dae/opcode.cuh.inc](/home1/11362/depctg/vdcores/include/dae/opcode.cuh.inc) is larger than the checked-in handler set. The checked-in control-flow opcodes are:

- `OP_TERMINATEC`
- `OP_LOOPC`
- `OP_DUMMY`
- `OP_COPY`

## Control ops

- `OP_TERMINATEC`
  - args:
    - none
  - effect:
    - set `finish = true`
    - queue a `0` token to `c2m`
    - write profiling end timestamp

- `OP_LOOPC`
  - args:
    - `args[0]` = repeat count
    - `args[1]` = target pc
    - `args[2]` = compute loop-counter register id
  - effect:
    - if `++count[args[2]] < args[0]`, jump to `pc = args[1]`
    - else clear `count[args[2]]`
  - registers changed:
    - `count[args[2]]`
    - maybe `pc`

- `OP_DUMMY`
  - args:
    - `args[0]` = number of input tokens to consume
    - `args[1]` = optional nanosleep delay
  - effect:
    - pop one `m2c` token per iteration
    - optionally sleep
    - return the same token through `c2m`

- `OP_COPY`
  - args:
    - `args[0]` = number of copies
    - `args[1]` = number of `uint32` words to move
  - effect:
    - per iteration:
      - pop source token
      - pop destination token
      - copy shared memory source to shared memory destination
      - queue destination as writeback
      - free source

## GEMV / GEMM families

The checked-in runtime has two declarative compute families in [include/dae/opcode.cuh.inc](/home1/11362/depctg/vdcores/include/dae/opcode.cuh.inc):

- `GEMV_WGMMA`
  - fields:
    - `M`
    - `N`
    - `K`
    - `BLOAD`
    - `RESIDUAL`
  - Python args:
    - `args[0]` = number of K tiles
    - `args[1]` = prefetch distance
  - task behavior from [include/task/gemv.cuh](/home1/11362/depctg/vdcores/include/task/gemv.cuh):
    - optional residual input first if `RESIDUAL=1`
    - then a stream of `A` tiles and periodically reused `B` tiles
    - final output tile is written to a shared-memory output slot and queued as writeback

- `GEMV_MMA`
  - fields:
    - `M`
    - `N`
    - `K`
  - Python args:
    - `args[0]` = number of K tiles
  - task behavior:
    - shared-memory `A/B` tiles in, one shared-memory output tile out

Static GEMM handlers:

- `OP_GEMM_M64N64`
- `OP_GEMM_M64N64K64`
- `OP_GEMM_M64N128K64`
  - args:
    - `args[0]` = number of K tiles
  - effect:
    - consume streams of shared-memory `A/B` tiles
    - accumulate in registers
    - write one shared-memory output tile
    - queue output as writeback

## Attention ops

Shared packing rules from [include/dae/compute_dispatch.cuh](/home1/11362/depctg/vdcores/include/dae/compute_dispatch.cuh):

- non-split variants:
  - `args[0]` = `num_kv_block`
  - `args[1]`:
    - low 8 bits = `num_active_q`
    - high 8 bits = `last_kv_active_token_len`
  - `args[2]`:
    - bit 0 = `need_norm`
    - bit 1 = `need_rope`
    - bit 2 = add a compute loop counter to `last_kv_active_token_len`
    - bit 3 = add a compute loop counter to `num_kv_block`
    - bits 4..7 = counter register id for bit 3
    - bits 8..15 = counter register id for bit 2

- split variants:
  - `args[0]`:
    - low 12 bits = `num_kv_block`
    - high 4 bits = `split_idx`
  - `args[1]`:
    - low 8 bits = `num_active_q`
    - high 8 bits = `last_kv_active_token_len`
  - `args[2]` = `kv_start_idx`

Operators:

- `OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim`
- `OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim64`
- `OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim_split`
- `OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim_MMA`
- `OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim64_MMA`
- `OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim_split_MMA`
  - effect:
    - optionally pop packed side-input weights/rope row and a K-store output slot
    - pop Q tile
    - per KV block:
      - pop K tile
      - pop V tile
      - run grouped flash-attention update
      - free old K/V tiles as soon as safe
    - free Q and optional side-input
    - queue K-store slot as writeback if fused norm/rope path is active
    - pop O output slot and queue it as writeback
    - split-KV variants also pop a raw-address LSE output slot and write LSE values directly to global memory

- `OP_ATTN_SPLIT_POST_REDUCE`
  - args:
    - `args[0]` = `num_split`
  - effect:
    - pop raw-address LSE buffer
    - pop shared-memory split-output tensor
    - reduce split outputs with LSE-derived weights
    - pop final output slot and queue it as writeback

## Elementwise / reduction ops

- `OP_SILU_MUL_SHARED_BF16_K_4096_INTER`
  - args:
    - `args[0]` = number of active tokens
  - effect:
    - pop output slot, gate slot, up slot
    - compute SiLU(gate) * up in shared memory
    - queue output as writeback
    - free gate and up

- `OP_SILU_MUL_SHARED_BF16_K_64_SW128`
  - args:
    - `args[0]` = number of active tokens
  - effect:
    - same slot protocol, different shared-memory layout

- `OP_RMS_NORM_F16_K_4096_SMEM`
- `OP_RMS_NORM_F16_K_2048_SMEM`
- `OP_RMS_NORM_F16_K_5120_SMEM`
- `OP_RMS_NORM_F16_K_128_SMEM`
  - args:
    - `args[0]` = number of tokens
    - `args[1]` = BF16-encoded epsilon
  - effect:
    - pop weights, input, output shared-memory slots
    - run RMSNorm row by row
    - queue output as writeback
    - free weights and input

- `OP_ARGMAX_PARTIAL_bf16_1152_50688_132`
- `OP_ARGMAX_PARTIAL_bf16_1024_65536_128`
  - args:
    - `args[0]` = number of active tokens
  - effect:
    - pop raw-address input pointer
    - pop raw-address output-value pointer
    - pop raw-address output-index pointer
    - compute per-chunk partial argmax directly in global memory

- `OP_ARGMAX_REDUCE_bf16_1152_132`
- `OP_ARGMAX_REDUCE_bf16_1024_128`
  - args:
    - `args[0]` = number of active tokens
  - effect:
    - pop raw-address partial-values pointer
    - pop raw-address partial-indices pointer
    - pop raw-address final-output pointer
    - compute final argmax directly in global memory

- `OP_ROPE_INTERLEAVE_512`
  - args:
    - none
  - effect:
    - pop RoPE table slot
    - pop input slot
    - pop output slot
    - apply interleaved complex multiply
    - queue output as writeback
    - free input and table

## Cooperatively launched row operations

`OP_TILED_LINEAR_TF32`, `OP_ROW_LAYERNORM_AFFINE_F32`, `OP_MASKED_AXPY_F32` and `OP_MASKED_ATTENTION_D32_F32` each read a 160-byte descriptor. Standalone row programs consume one memory-to-compute slot per task. Resident row programs index consecutive descriptors in the same slot and release it after the last one. Each descriptor carries GPU pointers, shapes, strides and dependency counts. Compute writes output matrices directly to global memory, publishes completion, and frees the slot. One incoming dependency names its producer count directly. A join names a list of offsets relative to the task's own count. Standalone programs initialize their counts at each launch. Resident counts accumulate per shard. The consumer waits for the binding generation multiplied by that shard’s producer count, modulo 2³². The cooperative grid keeps every producer resident. [Task implementation](../../../include/task/row_tasks.cuh) · [Schedule builder](../../../python/dae/row_tasks.py)

The UMA manifest supports two implementations of tensor-core row projections and masked attention. On Hopper, WGMMA operates on 64 rows across four warps. With `DAE_ROW_BACKEND=mma`, each warp computes 16 of those rows using `mma.sync.m16n8k16` for FP16 or `m16n8k8` for TF32. The output registers have the same row and column ownership, so both builds use the same FP32 accumulation, epilogues, softmax and completion counters. The SM120 build uses smaller K-panel groups and one descriptor slot. The client and owner advertise that schedule in the descriptor handshake. [Warp MMA](../../../include/task/row_mma.cuh) · [UMA schedule and measurements](../uma/full-gpu-port.md)

## Coverage Mismatches Worth Knowing

The source tree currently has three layers of operator availability.

### Declared in the opcode registry

Many opcodes are declared in [include/dae/opcode.cuh.inc](/home1/11362/depctg/vdcores/include/dae/opcode.cuh.inc).

### Handled in the checked-in compute dispatch

[include/dae/compute_dispatch.cuh](/home1/11362/depctg/vdcores/include/dae/compute_dispatch.cuh) only contains a subset of concrete handlers in-tree.

### Actually selected in the current build artifact

[build/generated/dae/selected_compute_ops.inc](/home1/11362/depctg/vdcores/build/generated/dae/selected_compute_ops.inc) is generated build state, so re-read it before claiming an op is runnable in the local extension. At integration time on 2026-04-20, the current checkout selected:

- `OP_RMS_NORM_F16_K_4096_SMEM`
- `OP_GEMV_WGMMA__M_64__N_8__K_256__BLOAD_4__RESIDUAL_0`
- `OP_ROPE_INTERLEAVE_512`
- `OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim`
- `OP_SILU_MUL_SHARED_BF16_K_64_SW128`
- `OP_LOOPC`
- `OP_ARGMAX_PARTIAL_bf16_1024_65536_128`
- `OP_ARGMAX_REDUCE_bf16_1024_128`
- `OP_TERMINATEC`
- `OP_COPY`
- `OP_SILU_MUL_SHARED_BF16_K_4096_INTER`

Also, some Python wrappers reference opcode names that are declared but do not have a checked-in handler in the current source snapshot, including:

- `OP_RMS_NORM_F16_K_4096`
- `OP_DEBUG_WGMMA`
- `OP_GEMV_M64_PREFETCH`
- `OP_GEMV_M192`
- `OP_GEMV_M64N8_ROPE_128`
- `OP_WGMMA_M64N256K16_F16`
- `OP_WGMMA_M64N256K16_BF16`

Treat those as source/interface drift until their lowering path is confirmed through generated handlers or updated dispatch code.

There is also one handler declaration that is not declared in the checked-in opcode registry:

- `OP_GEMV_M64N8_MMA`

Treat the dynamic `GEMV_MMA` family as the current declared MMA GEMV path unless `OP_GEMV_M64N8_MMA` is reintroduced into [include/dae/opcode.cuh.inc](/home1/11362/depctg/vdcores/include/dae/opcode.cuh.inc).

## Persistent execution boundary

`BarrierThenJumpTo(memory_pc, compute_pc)` is a memory instruction. The general VM drains both load ports and the compute terminator drains the store port. In the descriptor-only row image the allocation warp issues each load itself and drains the compute terminator. After all warps rendezvous, each CTA publishes its epoch to a mapped host mailbox and waits for a new generation. Restart resets queues, allocation state and loop counters and resumes the static instruction image at the gate targets. The row runner supplies a compute entry offset and initial repeat counts, permitting a context prefix to be bypassed and the same flow body to run a different number of times. A stop generation retires the parked grid. The owner’s IPC allocation holds the bound workspace and a ring of data slots. The command packet can supply mapped addresses for an individual generation. [Owner and client](../../../python/dae/resident.py)


### Resident row tasks on Hopper

The direct prepared-frame API issues one restart for the resident compute program. The optional callback adapter installs three host instruction programs on persistent client threads. Each core repeats its program in frame admission order. The Python command registry resolves local leases and callbacks. Explicit waits and signals exchange generation values in the owner-mapped packet. The GPU compute and memory warps interpret the resident instruction image. GPU row operators exchange device-scope sharded counters. [Host instruction interpreter](../../../python/dae/host_vm.py) · [GPU gate](../../../include/dae/dae2.cuh)

| Core | Instructions for one admitted frame |
| --- | --- |
| Capture | Wait for request, call the sensor with leased inputs, signal captured after all writes. |
| Publisher | Wait for captured, pack the operand addresses and RNG state, release-store the warm GPU restart epoch, signal issued. |
| GPU | Acquire restart, execute the bound image, then publish the per-slot completion epoch and release scratch at `BarrierThenJumpTo`. |
| Controller | Wait for issued and the GPU completion epoch, call the controller with borrowed outputs, signal and acquire consumed, return the data slot. |

The four host signal words occupy the tail of each 2 KiB packet. A lease resets them before the next command. Host generation IDs are local to a loop. GPU epochs come from the shared executor, so the host uses the actual issued epoch for the device wait. Application callbacks may enqueue CUDA work onto their runtime-supplied current stream. The adapter release-publishes only after the queued work completes. Cold binding and profiling publish device completion after synchronous execution and any staged output. [Mapped packet](../../../python/dae/host_ring.py) · [Publisher](../../../python/dae/resident.py) · [Counter primitives](../../../src/torch_runtime.cu)

The descriptor-only restart mailbox contains ten 32-bit words. In order, they are the request epoch, compute entry, loop seed, descriptor-group count, completed epoch, binding generation, device-release flag, low and high halves of the frame packet address, and workspace owner PID. The producer fills the operands while holding the workspace and release-publishes the request. A warm downstream CUDA consumer can wait for the epoch in its frame's own `RowOperandPacket.completed` word. The GPU can then reuse its workspace while that consumer holds the frame. [GPU gate](../../../include/dae/dae2.cuh) · [Shared header and mapped slots](../../../python/dae/host_ring.py)

The generic row owner uses a 256-thread block with four compute warps, an allocation warp, a store warp and two load warps. The default UMA owner adds a second compute warpgroup per block. The allocation warp sends descriptor TMA requests to the memory instruction's designated port, the store warp consumes the compute terminator and the load warps drain at restart. The optional 288-thread row runner assigns the fixed memory program to one descriptor warp. All three shapes allocate two 8 KiB descriptor slots. Each compute warpgroup owns a 96 KiB tile workspace with alignment padding. The groups acquire the same instruction and descriptor, divide its tiles, then join before a single CTA publication. One CTA polls the system-scope generation and broadcasts it through device memory. At the terminal instruction the CTAs join on a device counter. The last arrival release-publishes completion. For a direct submission it also writes the epoch into the leased frame and releases the scratch workspace independently of the controller.

In descriptor argument 15, bit 31 selects per-generation operand resolution. A full-grid descriptor stores the predecessor count in bits 0–15 and the active CTA count in bits 16–29. Bit 30 marks a placed task. Its predecessor count uses bits 0–7, its starting CTA uses bits 8–15 plus bit 29, and its active CTA count uses bits 16–28. Tagged pointer fields specify an operand index and a byte offset. The CTA resolves them after loading the descriptor. Resident writers release one of 16 counter shards and their dependents acquire all the shards. A zero-extent task relays its dependencies with one CTA. Optional per-CTA tracing records timestamps before and after acquisition and at publication.

The UMA lowering can pack 64-row activation panels and model weights in Hopper's shared-memory swizzle order. Tensor cores accumulate in FP32. Sparse 64-query by 64-key mask summaries select the K/V panels fetched for each head. Online softmax uses FP32, and the weighted-value product reads its probabilities from registers. For scaled FP16 attention with at least eight key panels, the binding can schedule pairs of CTAs in one pass or two passes if the stride is even. With two compute warpgroups the two halves of a head execute inside one CTA. The pair divides the nonempty key panels of each query tile and head. One writes its FP32 numerator, row maximum and denominator. The other acquires those partials and rescales both halves to a common maximum before normalizing. The row ABI includes the precision, tensor maps, shape, strides, mask and epilogue in each descriptor. [Row operators](../../../include/task/row_tasks.cuh) · [Descriptor preparation](../../../python/dae/row_tasks.py)


### UMA observation and encoder instructions

`OP_PREPARE_PHILOX` consumes two (seed, base offset) pairs, one for depth and one for action and flow. The binding encodes each draw's increment and CUDA-compatible stride in the instruction descriptor. Three lanes write the 96-byte state table, placing flow after the action draw. The two `OP_FLOW_NOISE` instructions and `OP_DEPTH_RUNS` acquire the producer through the storage dependency. For unseeded public predictions the client reserves the two underlying generator ranges on the host. Once the frame is published, every prediction stage is dispatched by the resident GPU. [Lowering](../../../app/python/uma/observation.py) · [State expansion and Gaussian draws](../../../include/task/flow_prepare.cuh) · [Depth keys](../../../include/task/depth_sample.cuh)

A placed row operator names a contiguous range of physical CTAs. Each participating CTA indexes its work by rank within that range and publishes to the corresponding counter shard. CTAs outside the range proceed through the instruction stream, so independent producers can run concurrently. The first operator that consumes both outputs acquires both sets of counters. [Row execution](../../../include/task/row_tasks.cuh) · [Binding](../../../python/dae/resident.py)

The released UMA image streams a text prefix, raw observation and noise operators, encoder operators, decoder masks, the optional K/V prefix, a counted Euler body and two final coordinate conversions. Data dependencies use shared arena addresses and sharded device counters across all sections. A zero-extent descriptor relays completion. The row image folds repeated frontend blocks with compute counter 3 and pads each iteration to descriptor-group alignment. A binding can tag invariant operators in the low bits of the timeline field. The restart instruction broadcasts a binding-reload bit. Tagged operators execute on reload and relay dependencies on later generations. The descriptor image stays immutable. The public language binding uses this for both text encoding and prompt aggregation. [Image](../../../app/python/uma/worker.py) · [Binding and loop lowering](../../../python/dae/resident.py) · [Operator sources and tests](../uma/full-gpu-port.md)

The linear descriptor can select a full-FP32 dot product through bit 10 of argument 14. The image uses that mode for the original patch convolution and for short prompt projections where the upstream library selects FP32. Argument 11 of the normalization descriptor selects the unmodulated 768-channel SigLIP Welford LayerNorm, with one CTA per row. Both variants use the same image opcodes as the other projection and normalization tasks. [Lowering](../../../app/python/uma/vision.py) · [CTA counts and descriptors](../../../python/dae/row_tasks.py) · [Implementations](../../../include/task/row_tasks.cuh)
