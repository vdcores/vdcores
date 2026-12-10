#pragma once

#include <cstdint>
#include "row_operand.cuh"
#include <cuda_runtime.h>
#include <cuda/barrier>
#include <cuda/ptx>

#ifndef DAE_SM120
#define DAE_SM120 0
#endif
#ifndef DAE_ROW_MMA
#define DAE_ROW_MMA 0
#endif

// features
constexpr bool dae2EnableLooping = true;
constexpr bool dae2EnableGroup = true;
constexpr bool dae2BlockingStore = false;
constexpr bool dae2LoadInstructions = true;

static constexpr int slotSizeKb = 8;
// The allocator interprets requests >= numSlots as special slot IDs.
// On SM120 an eleven-slot request is ordinary; only those eleven physical
// slots are enabled in the initial availability mask.
static constexpr int numSlots = DAE_SM120 ? 12 : 24;
static constexpr int physicalSlots = DAE_SM120 ? 11 : numSlots;
static constexpr int rowDescriptorGroup = 24;
static constexpr int rowDescriptorSlots = DAE_SM120 ? 1 : 2;
// The UMA memory instruction fetches at most 24 descriptors of 160 bytes.
// With one outstanding load, the second half of slot zero is tile workspace.
static constexpr int rowScratchOffset = DAE_SM120 ? 4096 : rowDescriptorSlots * slotSizeKb * 1024;
static constexpr int rowSingleShared = (DAE_SM120 ? 92 : 202) * 1024;
static constexpr int rowAttentionPanels = DAE_SM120 ? 10 : 11;
static constexpr int rowCounterShards = 16;
static constexpr int rowScratchSlots = 12;
// Private tile workspace per compute warpgroup, including its 1 KiB alignment.
static constexpr int rowScratchStride = (rowScratchSlots * slotSizeKb + 1) * 1024;
static constexpr int rowWideShared = rowDescriptorSlots * slotSizeKb * 1024 + 2 * rowScratchStride + 2048;
// The binding generation starts at one after a reload. At the restart gate
// each CTA takes one snapshot for all sharded dependencies in that run.
__device__ inline unsigned &row_generation() {
  __shared__ unsigned generation;
  return generation;
}

__device__ inline bool &row_binding_reload() {
  __shared__ bool reload;
  return reload;
}

static constexpr int numInsts = dae2LoadInstructions ? 512 : 4096;
static constexpr int numTmas = 1024;
static constexpr int numBars = 1024;

static constexpr int numSpecialSlots = 9;

static_assert(numSlots + numSpecialSlots <= ((2<<6) - 1), "Total number of slots must be less than or equal to 32");

static constexpr int numComputeWarps = 4;
static constexpr int numMemoryWarps = 4;

static constexpr int numThreadsPerWarp = 32;
static constexpr int numThreads = numThreadsPerWarp * (numComputeWarps + numMemoryWarps);
// one warpgroup + 1 memory warp
static constexpr int numProfileEvents = 128;
static constexpr int numComputeLoopCounters = 4;

// barrier configurations
static constexpr int numThreadsM2CBarrier = numComputeWarps * numThreadsPerWarp + 1;
static constexpr int numThreadsC2MBarrier = numComputeWarps * numThreadsPerWarp + 1;
static constexpr int numThreadsLDBarrier = 2;

// Polling backoff for the memory core hot loops.
static constexpr int allocRetrySleepCycles = 16;
static constexpr int barrierPollSleepCycles = 16;

// Allocwarp instruction prefetch policy.
static constexpr int allocwarpInstructionPrefetchDistance = 2;
static constexpr int allocwarpInstructionSeedCount = 2;
static constexpr int allocwarpInstructionTargetSpan = 2;

constexpr int flagBits = 6;
constexpr int slotBits = 6;
static_assert(numSlots <= (1 << slotBits), "numSlots exceeds slotBits capacity");

// definition of instruction formats
struct alignas(8) CInst {
  uint16_t opcode;
  uint16_t args[3];
};


// we reserve the lower 6 bit of opcode as decode bits
enum InstOpDecode : uint16_t {
  MEM_OP_FLAGS_NONE = 0x0,
  MEM_OP_FLAGS_ALLOCATE = 0x1,
  MEM_OP_FLAGS_WRITEBACK = 0x2,
  MEM_OP_FLAGS_GROUP = 0x4,
  MEM_OP_FLAGS_JUMP = 0x8,
  MEM_OP_FLAGS_BARRIER = 0x10,
  MEM_OP_FLAGS_PORT = 0x20,
};

enum InstOpDecodeMask : uint16_t {
  MEM_OP_MASK_FLAGS = (1U << flagBits) - 1,
  MEM_OP_MASK_PENDING = 0x0003,
};

static __device__ __host__ __forceinline__ constexpr uint16_t rmask(const uint16_t mask) {
  return (uint16_t)(~mask);
}

#define MK_MOP(opcode, flags) \
    ((uint16_t)(((opcode) << flagBits) | ((flags) & ((1U << flagBits) - 1))))
    
enum InstOpcode : uint16_t {
  #define DAE_OP(name, value) name = value,
    #include "dae/opcode.cuh.inc"
  #undef DAE_OP
};

// TODO(zhiyuang): load128
struct alignas(16) MInst {
  uint16_t opcode; // 12 bits opcode + 4 bits flags
  uint16_t size;
  union {
    struct {
      uint16_t num_slots;
      uint16_t arg;
    };
    uint32_t shifter; // for shifting the address or arg field
  };

  union {
    uint64_t address;     // For other purpose
    uint16_t coords[4];   // For up to 4D TMA coordinates
  };

  __device__ __forceinline__ uint16_t flag(const uint16_t f) const {
    return opcode & f;
  }
  __device__ __forceinline__ uint16_t nslot() const {
    constexpr uint16_t slotMask = (1U << slotBits) - 1;
    return num_slots & slotMask;
  }
  __device__ __forceinline__ uint16_t bar() const {
    return num_slots >> slotBits;
  }
};

// helpers for building opcode
static __device__ __host__ constexpr uint16_t op(const uint16_t opcode) {
  return opcode >> flagBits;
}

static __device__ __host__ constexpr uint16_t jump(const uint16_t opcode) {
  return opcode | MEM_OP_FLAGS_JUMP;
}
