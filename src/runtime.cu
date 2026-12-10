#include "dae2.cuh"
#include "runtime.cuh"

#include <cuda.h>

size_t set_smem_size(size_t smem_size) {
    cudaError_t err = cudaFuncSetAttribute(
        dae2,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_size
    );
    if (err != cudaSuccess) {
        std::cerr << "Kernel set parameter failed: " << cudaGetErrorString(err) << std::endl;
    }
    return smem_size;
}

cudaError_t launch_dae(
  int numSMs,
  size_t smem_size,
  CInst* compute_instructions,
  MInst* memory_instructions,
  CUtensorMap* tma_descs,
  int * bars,
  uint64_t * profile,
  int64_t stream,
  bool cooperative
) {
  if (cooperative) {
    void *args[] = {&compute_instructions, &memory_instructions, &tma_descs, &bars, &profile};
    return cudaLaunchCooperativeKernel(reinterpret_cast<void*>(dae2), numSMs, numThreads,
                                       args, smem_size, reinterpret_cast<cudaStream_t>(stream));
  }
  // wait for all pre-launch meta-data copying
  cudaDeviceSynchronize();
  cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  dae2<<<numSMs, numThreads, smem_size, cuda_stream>>>(
    compute_instructions,
    memory_instructions,
    tma_descs,
    bars,
    profile
  );
  // TODO(zhiyuang): check launch error here?

  cudaDeviceSynchronize();

  return cudaGetLastError();
}

cudaError_t launch_resident(int sms, size_t shared, CInst *c, MInst *m, CUtensorMap *t,
                            int *bars, uint64_t *events, int *control, int gate, int *device_epoch, int active_slots, int64_t stream, int row_groups, bool direct_loads) {
  const bool wide = row_groups == 2;
  if (direct_loads && !wide) return cudaErrorInvalidConfiguration;
  const auto kernel = direct_loads ? dae2_resident_rows_compact : wide ? dae2_resident_rows_wide : row_groups ? dae2_resident_rows : dae2_resident;
  const int threads = direct_loads ? 288 : wide ? numThreads + 128 : numThreads;

  constexpr size_t row_min_shared = DAE_SM120 ? rowSingleShared :
      (rowDescriptorSlots + rowScratchSlots) * slotSizeKb * 1024 + 2048;
  if (DAE_SM120 && wide) return cudaErrorInvalidConfiguration;
  if (row_groups && shared < (wide ? rowWideShared : row_min_shared)) return cudaErrorInvalidConfiguration;
  auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
  if (status != cudaSuccess) return status;
  if (row_groups) {
    // A cooperative grid with this occupancy places each VDCore on a distinct SM.
    int blocks_per_sm;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, threads, shared);
    if (status != cudaSuccess) return status;
    if (blocks_per_sm != 1) return cudaErrorInvalidConfiguration;
  }
  void *args[] = {&c, &m, &t, &bars, &events, &control, &gate, &device_epoch, &active_slots};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void *>(kernel), sms, threads,
                                     args, shared, reinterpret_cast<cudaStream_t>(stream));
}

CUtensorMap create_tma_descriptor(
  CUtensorMapDataType data_type,
  int dims,
  void * base,
  std::array<uint64_t, 5> global_dims,
  std::array<uint32_t, 5> box_dims,
  CUtensorMapSwizzle swizzle,
  std::array<uint64_t, 5> global_strides_opt
) {
  assert(dims <= 5 && "Maximum 5 dimensions supported");

  CUtensorMap desc;

  int element_size = -1; // default to BF16

  if (data_type == CU_TENSOR_MAP_DATA_TYPE_UINT8) {
    element_size = 1;
  } else if (data_type == CU_TENSOR_MAP_DATA_TYPE_UINT16 ||
             data_type == CU_TENSOR_MAP_DATA_TYPE_BFLOAT16) {
    element_size = 2;
  } else if (data_type == CU_TENSOR_MAP_DATA_TYPE_UINT32 ||
             data_type == CU_TENSOR_MAP_DATA_TYPE_INT32) {
    element_size = 4;
  } else if (data_type == CU_TENSOR_MAP_DATA_TYPE_UINT64 ||
             data_type == CU_TENSOR_MAP_DATA_TYPE_INT64) {
    element_size = 8;
  }
  assert(element_size > 0 && "Unsupported data type");

  uint64_t global_strides[5];
  uint32_t box_strides[5];

  // Calculate global strides using cumulative products
  global_strides[0] = global_dims[0] * element_size;
  for (int i = 1; i < dims - 1; i++) {
    global_strides[i] = global_strides[i-1] * global_dims[i];
  }

  // Box strides are always 1 (contiguous within each tile)
  for (int i = 0; i < dims; i++) {
    box_strides[i] = 1;
  }

  auto result = cuTensorMapEncodeTiled(
    &desc,
    data_type,
    dims,
    base,
    global_dims.data(),
    // we go with a compact layout if no strides are provided
    global_strides_opt[0] == 0 ? global_strides : global_strides_opt.data(),
    box_dims.data(),
    box_strides,

    CU_TENSOR_MAP_INTERLEAVE_NONE,    // No interleaving
    swizzle,       // Swizzle mode
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,  // No L2 promotion
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE // No special OOB handling
  );
  assert(result == CUDA_SUCCESS && "Failed to create tensor map");
  
  return desc;
}
