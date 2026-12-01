#pragma once

#include "context.cuh"
#include <cuda.h>

// runtime interface for DAE kernels
size_t set_smem_size(size_t smem_size = (1024 * 212));

cudaError_t launch_dae(
  int numSMs,
  size_t smem_size,
  CInst* compute_instructions,
  MInst* memory_instructions,
  CUtensorMap* tma_descs,
  int * bars,
  uint64_t * profile,
  int64_t stream,
  bool cooperative = false
);

cudaError_t launch_resident(int sms, size_t shared, CInst *c, MInst *m, CUtensorMap *t,
                            int *bars, uint64_t *events, int *control, int gate, int *device_epoch, int active_slots, int64_t stream, int row_groups = 0, bool direct_loads = false);

CUtensorMap create_tma_descriptor(
  CUtensorMapDataType data_type,
  int dims,
  void * base,
  std::array<uint64_t, 5> global_dims,
  std::array<uint32_t, 5> box_dims,
  CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE,
  std::array<uint64_t, 5> global_strides_opt = {0, 0, 0, 0, 0}
);

