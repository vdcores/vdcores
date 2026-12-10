#pragma once

#include "virtualcore.cuh"

#include "allocator.cuh"
#include "queue.cuh"
#include "compute_dispatch.cuh"

#include <cuda.h>
#include <cuda/barrier>
#include <cuda/ptx>
#include <bit>

// pipeline stages
#include "pipeline/allocwarp.cuh"
#include "pipeline/ldwarp.cuh"
#include "pipeline/stwarp.cuh"

static __device__ __forceinline__ void * align_to(void *ptr, size_t align) {
  uintptr_t addr = (uintptr_t)ptr;
  uintptr_t aligned = (addr + align - 1) & ~(align - 1);
  return (void*)aligned;
}

// TODO(zhiyuang): decide this maxnreg size.
// Also with setnreg for computation and memory separately?
template<bool Resident, bool RowProgram = false, int ComputeGroups = 1, bool DirectLoads = false>
static __device__ __forceinline__ void run_dae2(
  const CInst* __restrict__ compute_instructions,
  const MInst* __restrict__ memory_instructions,
  const CUtensorMap* __restrict__ tma_descs,
  int * __restrict__ bars,
  uint64_t *  __restrict__ g_events, int *control, int first_gate, int *device_epoch, int active_slots
) {

  int sm_id = blockIdx.x;
  const int thread_id = row_tasks::instruction_thread();
  const int block_threads = blockDim.x;
  int warp_id = (thread_id % 128) / 32;
  int lane_id = thread_id % 32;


  __kprint("[DAE2 SM %d] Kernel launched with %d threads (%d warps)\n", sm_id, block_threads, block_threads / 32);


  // Leave room for SM120's per-block system reservation as well as the row tile.
  // Later PCs use the same immutable per-SM image in global memory.
  constexpr int cached_compute_insts = DAE_SM120 ? numInsts - 128 : numInsts;
  const CInst* __restrict__ cinsts;
  const MInst* __restrict__ minsts;

  // local datastructures
  if constexpr (dae2LoadInstructions) {
    __shared__ CInst smem_cinsts[cached_compute_insts];
    // A row image normally contains just Repeat, TmaLoad1D and the restart gate.
    constexpr int cached_memory_insts = RowProgram || DAE_SM120 ? 8 : numInsts;
    __shared__ MInst smem_minsts[cached_memory_insts];

    for (int i = thread_id; i < max(cached_compute_insts, cached_memory_insts); i += block_threads) {
      if (i < cached_compute_insts) smem_cinsts[i] = compute_instructions[sm_id * numInsts + i];
      if (i < cached_memory_insts) smem_minsts[i] = memory_instructions[sm_id * numInsts + i];
    }

    cinsts = smem_cinsts;
    if constexpr (DAE_SM120 && !RowProgram)
      minsts = memory_instructions + sm_id * numInsts;
    else
      minsts = RowProgram && first_gate >= cached_memory_insts
                   ? memory_instructions + sm_id * numInsts : smem_minsts;
  } else {
    cinsts = compute_instructions + sm_id * numInsts;
    minsts = memory_instructions + sm_id * numInsts;
  }

  // A resident grid boots at the same gate it reaches after every execution.
  // Static instruction fetch is outside the epoch loop.
  __shared__ int gate, command;
  int epoch = 0, compute_entry = 0, memory_entry = 0, loop_seed = 0, records = 0;
  if constexpr (Resident) {
    if (thread_id == 0) gate = first_gate;
    __syncthreads();
  }
  do {
    if constexpr (Resident) {
      const MInst restart = minsts[gate];
      if (thread_id == 0) {
        cuda::atomic_ref<int, cuda::thread_scope_system> request(control[0]);
        if constexpr (RowProgram) {
          // Every CTA has fenced its frame writes at the terminal instruction.
          // The last arrival publishes one completion word for the consumer.
          cuda::atomic_ref<int, cuda::thread_scope_device> arrivals(device_epoch[1]);
          if (arrivals.fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1) {
            arrivals.store(0, cuda::memory_order_relaxed);
            const bool direct = epoch && control[6];
            if (direct) {
              uintptr_t address = uint32_t(control[7]) | (uint64_t(uint32_t(control[8])) << 32);
              auto *packet = reinterpret_cast<RowOperandPacket *>(address);
              cuda::atomic_ref<int, cuda::thread_scope_system>(packet->completed)
                  .store(epoch, cuda::memory_order_release);
            }
            cuda::atomic_ref<int, cuda::thread_scope_system>(control[4])
                .store(epoch, cuda::memory_order_release);
            if (direct) {
              // Scratch is reusable now, independently of the consumer stream.
              cuda::atomic_ref<int, cuda::thread_scope_system>(control[9])
                  .store(0, cuda::memory_order_release);
            }
          }
        } else {
          cuda::atomic_ref<int, cuda::thread_scope_system>(control[4 + sm_id])
              .store(epoch, cuda::memory_order_release);
        }
        cuda::atomic_ref<int, cuda::thread_scope_device> wake(*device_epoch);
        int next = epoch;
        if (sm_id == 0) {
          while ((next = request.load(cuda::memory_order_acquire)) == epoch) __nanosleep(512);
          wake.store(next, cuda::memory_order_release);
        } else {
          while ((next = wake.load(cuda::memory_order_acquire)) == epoch) __nanosleep(512);
        }
        command = next;
      }
      __syncthreads();
      epoch = command;
      if (epoch < 0) return;
      memory_entry = restart.coords[0];
      compute_entry = restart.coords[1] + control[1];
      loop_seed = control[2];
      records = control[3];
      if (thread_id == 0) {
        gate = -1;
        if constexpr (RowProgram) {
          const int *invocation = control + 5;
          row_generation() = invocation[0];
          row_binding_reload() = (loop_seed & (1 << 18)) != 0;
          uintptr_t address = uint32_t(invocation[2]) | (uint64_t(uint32_t(invocation[3])) << 32);
          row_packet() = reinterpret_cast<const RowOperand *>(address);
        }
      }
      __syncthreads();
    }
    // intermidate insts
    constexpr int numQueueElements = 32;
    __shared__ MInst st_insts[numSlots + numSpecialSlots]; // we can have some special slots that don't go through the allocator, for special purposes like reduction output, argmax output, etc. these are indexed from numSlots and above.

    // allocator
    // TODO(zhiyuang): align this to lane 31 to avoid bank conflict?
    __shared__ int slot_avail;
    if (thread_id == 0)
      slot_avail = (1U << active_slots) - 1; // all slots are available at the beginning. each bit represents a slot. 1 means available, 0 means occupied.

    // Init the queues
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ cuda::barrier<cuda::thread_scope_block> barriers[4][numQueueElements];
    assert(numQueueElements <= block_threads && "Too many slots for barriers");
    if (thread_id < numQueueElements) {
      init(&barriers[0][thread_id], numThreadsM2CBarrier + (ComputeGroups - 1) * 128);
      init(&barriers[1][thread_id], numThreadsC2MBarrier + (ComputeGroups - 1) * 128);
      init(&barriers[2][thread_id], numThreadsLDBarrier);
      init(&barriers[3][thread_id], numThreadsLDBarrier);
    }

    __shared__ int m2c_data[numQueueElements];
    __shared__ int c2m_data[numQueueElements];
    __shared__ int m2ld_data[2][numQueueElements];

    SizeBoundedBarrierQueue<int, numQueueElements> m2c {
      .barriers = barriers[0], .data = m2c_data, .ptr = 0
    };
    SizeBoundedBarrierAllocQueue<numQueueElements> c2m {
      barriers[1], c2m_data, 0, &slot_avail
    };
    SizeBoundedBarrierQueue<int, numQueueElements> m2ld[2] = {
      { .barriers = barriers[2], .data = m2ld_data[0], .ptr = 0 },
      { .barriers = barriers[3], .data = m2ld_data[1], .ptr = 0 }
    };

    // init the slots
    extern __shared__ uint8_t shared_mem[];
    void * smem_base = align_to((void*)shared_mem, 1024); // align to 1KB

    // alloc a small scratch space for temporary data
    // argmax uses this
    __shared__ uint64_t scratch_space[32]; // 8-bytes aligned

    if (thread_id == 0) {
      int event_base = sm_id * numProfileEvents;
      g_events[event_base + 0] = cuda::ptx::get_sreg_globaltimer();
    }

    __syncthreads();

    // start memory and computation execution
    if (thread_id < ComputeGroups * numComputeWarps * 32) {
      CInst inst;
      uint32_t pc = compute_entry;
      uint32_t count[numComputeLoopCounters] = {};
      count[0] = loop_seed & 0xffff;
      if constexpr (RowProgram) {
        // A count of one falls through LoopC(2, target), a zero takes the branch.
        count[1] = (loop_seed >> 16) & 1;
        count[2] = (loop_seed >> 17) & 1;
      }
      bool finish = false;

      while (!finish) {
        const unsigned address = (pc++) % numInsts;
        if constexpr (dae2LoadInstructions && cached_compute_insts < numInsts)
          inst = address < cached_compute_insts ? cinsts[address] : compute_instructions[sm_id * numInsts + address];
        else
          inst = cinsts[address];

        __cprint("Executing instruction at PC %d: opcode=%04x", pc - 1, inst.opcode);
        dispatch_compute_instruction(
          sm_id,
          thread_id,
          pc,
          count,
          finish,
          inst,
          smem_base,
          scratch_space,
          st_insts,
          m2c,
          c2m,
          g_events
        );
        // if (blockIdx.x == 0 && thread_id == 0) {
        //   printf("[COMP] after execution: pc=%d, opcode=%04x\n", pc-1, inst.opcode);
        // }
      }
      __cprint("Finished execution pc=%d", pc-1);
    } else { // memory warp group
      // TODO(zhiyuang): reduce the register usage in memory warps
      // cuda::ptx::set_max_nreg();

      // TODO(zhiyuang): change this to thread_id predicates. will be faster than lane_id based?
      if (warp_id == 0) {
        allocwarp_execute<DirectLoads>(
          lane_id,
          m2c, m2ld, minsts, &slot_avail,
          st_insts, smem_base, tma_descs, bars, memory_entry, records, Resident ? &gate : nullptr
        );
        if constexpr (DirectLoads) {
          if (lane_id == 0) c2m.pop(); // Acknowledge the compute terminator.
        }
      } else if (warp_id == 1) {
        if (lane_id == 0) {
          stwarp_execute_singlethread(
            c2m, st_insts,
            smem_base, tma_descs, bars
          );
        }
      } else if (warp_id >= 2) { // LD Warps 0-1
        if (lane_id == 0) {
          int port_id = warp_id - 2;
          ldwarp_execute_singlethread(
            m2ld[port_id], m2c,
            st_insts,
            smem_base, tma_descs, bars
          );
        }
      } // End of warps
    } // End of memory warp group

    if constexpr (Resident) {
      // The compute terminator drains the store warp and the gate drains both
      // load ports. Every global writer participates before publishing completion.
      __threadfence_system();
      __syncthreads();
      if (gate < 0) return;
      if (thread_id < numQueueElements) {
        for (int q = 0; q < 4; ++q) barriers[q][thread_id].~barrier();
      }
      __syncthreads();
    }
  } while (Resident);
}

static __global__ void dae2(const CInst *c, const MInst *m, const CUtensorMap *t,
                            int *bars, uint64_t *events) {
  // Standalone row programs can also use packed camera panels. The startup
  // block barrier in run_dae2 publishes these barriers before the first op.
  row_tasks::initialize_stages();
  run_dae2<false>(c, m, t, bars, events, nullptr, -1, nullptr, physicalSlots);
}


static __global__ void dae2_resident(const CInst *c, const MInst *m, const CUtensorMap *t,
                                     int *bars, uint64_t *events, int *control, int gate, int *device_epoch, int active_slots) {
  row_tasks::initialize_stages();
  __syncthreads();
  run_dae2<true>(c, m, t, bars, events, control, gate, device_epoch, active_slots);
}

static __global__ __launch_bounds__(numThreads, 1) void dae2_resident_rows(const CInst *c, const MInst *m, const CUtensorMap *t,
                                     int *bars, uint64_t *events, int *control, int gate, int *device_epoch, int active_slots) {
  row_tasks::initialize_stages();
  __syncthreads();
  run_dae2<true,true>(c, m, t, bars, events, control, gate, device_epoch, active_slots);
}

static __global__ __launch_bounds__(numThreads + 128, 1) void dae2_resident_rows_wide(const CInst *c, const MInst *m, const CUtensorMap *t,
                                     int *bars, uint64_t *events, int *control, int gate, int *device_epoch, int active_slots) {
  row_tasks::initialize_stages();
  __syncthreads();
  run_dae2<true,true,2>(c, m, t, bars, events, control, gate, device_epoch, active_slots);
}

static __global__ __launch_bounds__(288, 1) void dae2_resident_rows_compact(const CInst *c, const MInst *m, const CUtensorMap *t,
                                     int *bars, uint64_t *events, int *control, int gate, int *device_epoch, int active_slots) {
  row_tasks::initialize_stages();
  __syncthreads();
  run_dae2<true,true,2,true>(c, m, t, bars, events, control, gate, device_epoch, active_slots);
}
