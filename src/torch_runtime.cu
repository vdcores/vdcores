#include "dae/runtime.cuh"
#include "dae/context.cuh"

#include <torch/extension.h>
#include <torch/csrc/autograd/python_variable.h>
#include <unordered_set>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda.h>            // Driver API
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cstdlib>
#include <optional>
#include <cstdint>
#include <string>
#include <vector>

namespace py = pybind11;

// function 1: set smem size
size_t py_set_smem_size(size_t requested_size) {
  return set_smem_size(requested_size);
}

template <typename T>
static inline T* check_tensor_ptr(torch::Tensor t, const char* name) {
  TORCH_CHECK(t.defined(), name, " must be defined");
  TORCH_CHECK(t.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(t.scalar_type() == torch::kUInt8, name, " must be uint8");
  TORCH_CHECK(t.dim() == 2, name, " must be rank-2");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");

  const int64_t rows = t.size(0);
  const int64_t cols = t.size(1);

  TORCH_CHECK(cols == (int64_t)sizeof(T),
              name, " second dimension must equal sizeof(T) = ",
              sizeof(T), " but got ", cols);

  // Now memory layout is guaranteed to be:
  // rows contiguous records of sizeof(T) bytes each.
  auto* p = reinterpret_cast<T*>(t.data_ptr<uint8_t>());

  // Alignment safety (important for 16-byte aligned structs)
  uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  TORCH_CHECK(addr % alignof(T) == 0,
              name, " misaligned pointer: address mod alignof(T) = ",
              (addr % alignof(T)));

  return p;
}

static cudaDeviceProp current_device_prop() {
  cudaDeviceProp prop{};
  int dev = 0;
  cudaGetDevice(&dev);
  cudaGetDeviceProperties(&prop, dev);
  return prop;
}

// Read nn.Module registries without constructing Python named-parameter generators
// for every observation. Include identity, storage and version to detect edits,
// swaps, .data replacement and registered submodule changes.
static py::object module_revision(py::object root) {
  const py::str names[] = {"_modules", "_parameters", "_buffers"};
  std::vector<py::object> modules{root};
  std::unordered_set<PyObject*> visited;
  std::vector<uintptr_t> revision;
  modules.reserve(256);
  visited.reserve(256);
  revision.reserve(8192);
  for (size_t i = 0; i < modules.size(); ++i) {
    PyObject *module = modules[i].ptr();
    if (!visited.insert(module).second) continue;
    revision.push_back(reinterpret_cast<uintptr_t>(module));
    for (int j = 0; j < 3; ++j) {
      auto registry = py::reinterpret_steal<py::object>(PyObject_GetAttr(module, names[j].ptr()));
      if (!registry) throw py::error_already_set();
      if (!PyDict_Check(registry.ptr())) throw py::type_error("expected a module registry dict");
      Py_ssize_t pos = 0;
      PyObject *name, *value;
      while (PyDict_Next(registry.ptr(), &pos, &name, &value)) {
        if (value == Py_None) continue;
        revision.push_back(reinterpret_cast<uintptr_t>(name));
        revision.push_back(reinterpret_cast<uintptr_t>(value));
        if (j == 0) {
          modules.push_back(py::reinterpret_borrow<py::object>(value));
        } else {
          const at::Tensor &tensor = THPVariable_Unpack(value);
          if (tensor.is_inference()) return py::none();
          revision.push_back(reinterpret_cast<uintptr_t>(tensor.const_data_ptr()));
          revision.push_back(tensor._version());
        }
      }
    }
  }
  return py::bytes(reinterpret_cast<const char*>(revision.data()), revision.size()*sizeof(uintptr_t));
}

// Copy a logical strided source to a contiguous IPC operand using DMA alone.
// Contiguous images require one transfer. Expanded batches copy one image per
// example. CUDA 2-D copies cover pitched or transposed innermost dimensions.
static void stage_strided(char *dst, const char *src, const at::Tensor &x, int dim,
                          int64_t bytes, cudaStream_t stream) {
  int rank = x.dim();
  if (!bytes) return;
  int64_t row = x.element_size();
  int suffix = rank;
  while (suffix > dim && (x.size(suffix-1) == 1 || x.stride(suffix-1)*x.element_size() == row)) {
    row *= x.size(--suffix);
  }
  if (suffix == dim) {
    TORCH_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess,
                "resident input memcpy failed");
    return;
  }
  if (suffix == dim+1 && x.stride(dim)*x.element_size() >= row) {
    TORCH_CHECK(cudaMemcpy2DAsync(dst, row, src, x.stride(dim)*x.element_size(), row, x.size(dim),
                                  cudaMemcpyDeviceToDevice, stream) == cudaSuccess,
                "resident pitched input memcpy failed");
    return;
  }
  int64_t step = bytes / x.size(dim);
  for (int64_t i=0; i<x.size(dim); ++i)
    stage_strided(dst+i*step, src+i*x.stride(dim)*x.element_size(), x, dim+1, step, stream);
}

static void stage_operands(const std::vector<at::Tensor>& destinations,
                           const std::vector<at::Tensor>& sources, uint64_t stream) {
  TORCH_CHECK(sources.size() == destinations.size(), "resident input count changed");
  for (size_t i=0; i<sources.size(); ++i) {
    const auto &x = sources[i], &dst = destinations[i];
    TORCH_CHECK(dst.is_contiguous() && x.sizes() == dst.sizes() && x.device().is_cuda() &&
                x.device() == dst.device() && x.scalar_type() == dst.scalar_type(),
                "resident input layout changed");
    stage_strided(static_cast<char*>(dst.mutable_data_ptr()), static_cast<const char*>(x.const_data_ptr()),
                  x, 0, x.numel()*x.element_size(), reinterpret_cast<cudaStream_t>(stream));
  }
}

static std::pair<uint64_t, uint64_t> reserve_philox_range(at::Generator generator, int64_t increment) {
  TORCH_CHECK(generator.device().is_cuda() && increment > 0 && increment % 4 == 0,
              "expected a CUDA generator and a positive Philox increment divisible by four");
  auto *gen = at::check_generator<at::CUDAGeneratorImpl>(generator);
  std::lock_guard<std::mutex> lock(gen->mutex_);
  return gen->philox_engine_inputs(increment);
}

// Reserve the same subsequences as consecutive FP32 torch.rand/randn calls.
static std::vector<uint64_t> reserve_philox(at::Generator generator, int64_t elements, int draws) {
  TORCH_CHECK(generator.device().is_cuda() && elements > 0 && draws > 0,
              "expected a CUDA generator and positive draw sizes");
  const c10::cuda::CUDAGuard guard(generator.device());
  const auto prop = current_device_prop();
  const int64_t blocks = std::min<int64_t>((elements + 255) / 256,
      prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / 256));
  const uint64_t stride = blocks * 256;
  const uint64_t increment = ((elements - 1) / (4 * stride) + 1) * 4;
  auto [seed, offset] = reserve_philox_range(generator, increment * draws);
  return {seed, offset, increment, stride};
}

static std::optional<size_t> env_size_t(const char* name) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') {
    return std::nullopt;
  }
  char* end = nullptr;
  unsigned long long parsed = std::strtoull(raw, &end, 10);
  if (end == raw || (end != nullptr && *end != '\0')) {
    return std::nullopt;
  }
  return static_cast<size_t>(parsed);
}

static std::optional<double> env_double(const char* name) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') {
    return std::nullopt;
  }
  char* end = nullptr;
  double parsed = std::strtod(raw, &end);
  if (end == raw || (end != nullptr && *end != '\0')) {
    return std::nullopt;
  }
  return parsed;
}

static size_t select_persisting_l2_size(const cudaDeviceProp& prop) {
  const size_t max_size = static_cast<size_t>(prop.persistingL2CacheMaxSize);
  if (max_size == 0) {
    return 0;
  }
  if (auto requested_bytes = env_size_t("DAE_PERSISTING_L2_BYTES")) {
    return std::min(*requested_bytes, max_size);
  }

  const double requested_fraction = env_double("DAE_PERSISTING_L2_FRACTION").value_or(0.0625);
  const double clamped_fraction = std::clamp(requested_fraction, 0.0, 1.0);
  return std::min(static_cast<size_t>(clamped_fraction * max_size), max_size);
}

static CUtensorMapL2promotion select_tma_l2_promotion() {
  const char* raw = std::getenv("DAE_TMA_L2_PROMOTION");
  if (raw == nullptr || raw[0] == '\0') {
    return CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  }

  const std::string value(raw);
  if (value == "0" || value == "none") {
    return CU_TENSOR_MAP_L2_PROMOTION_NONE;
  }
  if (value == "64" || value == "64b" || value == "l2_64b") {
    return CU_TENSOR_MAP_L2_PROMOTION_L2_64B;
  }
  if (value == "128" || value == "128b" || value == "l2_128b") {
    return CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
  }
  if (value == "256" || value == "256b" || value == "l2_256b") {
    return CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  }
  TORCH_CHECK(false, "Unsupported DAE_TMA_L2_PROMOTION=", value, " (expected none/64/128/256)");
}

static void set_persistent_cache() {
  const cudaDeviceProp prop = current_device_prop();

  // printf("L2 size: %d bytes\n", prop.l2CacheSize);
  // printf("persistingL2CacheMaxSize: %zu bytes\n", prop.persistingL2CacheMaxSize);
  // printf("accessPolicyMaxWindowSize: %zu bytes\n", prop.accessPolicyMaxWindowSize);

  const size_t set_aside = select_persisting_l2_size(prop);
  cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_aside);
  // printf("persistentCacheSize: %zu bytes\n", set_aside);
}

// function 2: launch_dae
template<bool Cooperative>
int py_launch_dae(
    int64_t num_sms,
    size_t smem_size,
    torch::Tensor compute_insts_bytes,   // uint8 buffer
    torch::Tensor memory_insts_bytes,    // uint8 buffer
    torch::Tensor tma_descs_bytes,       // uint8 buffer
    torch::Tensor bars_int32,            // int32
    torch::Tensor profile_u64,           // uint64
    int64_t stream
) {
  if constexpr (!Cooperative) set_persistent_cache();

  int max_sms = 0;
  auto status = cudaDeviceGetAttribute(&max_sms, cudaDevAttrMultiProcessorCount, compute_insts_bytes.get_device());
  TORCH_CHECK(status == cudaSuccess && num_sms > 0 && num_sms <= max_sms, "num_sms out of range");

  // Make sure we run on the right device/stream
  auto cinst = check_tensor_ptr<CInst>(compute_insts_bytes, "compute_insts_bytes");
  auto minst = check_tensor_ptr<MInst>(memory_insts_bytes, "memory_insts_bytes");
  auto tma = check_tensor_ptr<CUtensorMap>(tma_descs_bytes, "tma_descs_bytes");
  auto bars = check_tensor_ptr<int>(bars_int32, "bars_int32");
  auto prof = check_tensor_ptr<uint64_t>(profile_u64, "profile_u64");

  cudaError_t st = launch_dae(
      static_cast<int>(num_sms), smem_size,
      cinst, minst, tma,
      bars, prof, stream, Cooperative
  );

  TORCH_CHECK(st == cudaSuccess, "launch_dae failed: ", cudaGetErrorString(st));

  // Return something meaningful; often you return profile or nothing.
  return 0;
}

// function 3: build TMA descriptors
static inline CUtensorMapInterleave to_interleave(int64_t interleave) {
  switch (interleave) {
    case 0: return CU_TENSOR_MAP_INTERLEAVE_NONE;
    case 16: return CU_TENSOR_MAP_INTERLEAVE_16B;
    case 32: return CU_TENSOR_MAP_INTERLEAVE_32B;
    default: TORCH_CHECK(false, "Unsupported interleave=", interleave, " (expected 0/16/32)");
  }
}

static inline CUtensorMapSwizzle to_swizzle(int64_t swizzle_bytes) {
  switch (swizzle_bytes) {
    case 0:   return CU_TENSOR_MAP_SWIZZLE_NONE;
    case 32:  return CU_TENSOR_MAP_SWIZZLE_32B;
    case 64:  return CU_TENSOR_MAP_SWIZZLE_64B;
    case 128: return CU_TENSOR_MAP_SWIZZLE_128B;
    default: TORCH_CHECK(false, "Unsupported swizzle_bytes=", swizzle_bytes, " (expected 0/32/64/128)");
  }
}

static inline CUtensorMapDataType to_dtype(torch::ScalarType st) {
  // Extend as you need
  switch (st) {
    case torch::kFloat16:  return CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
    case torch::kBFloat16: return CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    case torch::kFloat32:  return CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
    case torch::kUInt8:    return CU_TENSOR_MAP_DATA_TYPE_UINT8;
    case torch::kInt32:    return CU_TENSOR_MAP_DATA_TYPE_INT32;
    case torch::kUInt32:   return CU_TENSOR_MAP_DATA_TYPE_UINT32;
    default:
      TORCH_CHECK(false, "Unsupported tensor dtype for TMA: ", c10::toString(st));
  }
}

// Build a CUtensorMap descriptor for a tensor.
// Arguments that must be consistent with your kernel's expected layout.
//
// shape:          sizes in elements, rank R
// strides_bytes:  strides in BYTES, rank R  (yes, bytes; not elements)
// box_dim:        tile dimensions in elements, rank R
// elem_strides:   element strides inside the tile, rank R (often all-ones)
// swizzle_bytes:  0/32/64/128
// interleave:     0 for NONE, 1 for 16B, 2 for 32B (optional; use NONE if unsure)
// l2_promo:       0 NONE, 1 64B, 2 128B, 3 256B (varies; use 256B commonly)
// oob_fill:       0 NONE, 1 NAN (float) etc (usually NONE)
torch::Tensor py_build_tma_desc(
    torch::Tensor base,                    // CUDA tensor providing base_ptr + device
    std::vector<int64_t> shape,            // length R
    std::vector<int64_t> strides_bytes,    // length R
    std::vector<int64_t> box_dim,          // length R
    std::vector<int64_t> elem_strides,     // length R
    int64_t swizzle_bytes,
    int64_t interleave_bytes, int64_t global_address = 0, bool convert_tf32 = false
) {
  TORCH_CHECK(base.defined(), "base must be defined");
  TORCH_CHECK(base.is_cuda(), "base must be a CUDA tensor");
  TORCH_CHECK(base.numel() > 0, "base must have storage");
  TORCH_CHECK(shape.size() == strides_bytes.size() + 1, "shape and strides_bytes must have same length");
  TORCH_CHECK(shape.size() == box_dim.size(), "shape and box_dim must have same length");
  TORCH_CHECK(shape.size() == elem_strides.size(), "shape and elem_strides must have same length");

  const int R = (int)shape.size();
  TORCH_CHECK(R >= 1 && R <= 5, "tensorRank=", R, " not supported here (adjust if needed)");

  // Allocate descriptor storage on device as opaque bytes
  auto desc = torch::empty({(int64_t)sizeof(CUtensorMap)},
                           torch::TensorOptions().dtype(torch::kUInt8));

  // Prepare arrays
  std::vector<cuuint64_t> gdim(5, 0);
  std::vector<cuuint64_t> gstride(5, 0);
  std::vector<cuuint32_t> bdim(5, 0);
  std::vector<cuuint32_t> estride(5, 0);

  for (int i = 0; i < R; i++) {
    TORCH_CHECK(shape[i] > 0, "shape[", i, "] must be > 0");
    TORCH_CHECK(box_dim[i] > 0, "box_dim[", i, "] must be > 0");
    TORCH_CHECK(elem_strides[i] > 0, "elem_strides[", i, "] must be > 0");
    gdim[i]    = (cuuint64_t)shape[i];
    bdim[i]    = (cuuint32_t)box_dim[i];
    estride[i] = (cuuint32_t)elem_strides[i];

    if (i < R - 1) {
      // TORCH_CHECK(strides_bytes[i] > 0, "strides_bytes[", i, "] must be > 0");
      gstride[i] = (cuuint64_t)strides_bytes[i];
    } else
      gstride[i] = (cuuint64_t)0; // last stride is not used by hardware, can be 0
  }

  TORCH_CHECK(!convert_tf32 || base.scalar_type() == torch::kFloat32, "TF32 conversion requires FP32 input");
  CUtensorMapDataType dtype = convert_tf32 ? CU_TENSOR_MAP_DATA_TYPE_TFLOAT32 : to_dtype(base.scalar_type());
  CUtensorMapSwizzle swz = to_swizzle(swizzle_bytes);
  CUtensorMapInterleave interleave = to_interleave(interleave_bytes);

  CUtensorMapL2promotion l2p = select_tma_l2_promotion();
  CUtensorMapFloatOOBfill oob = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;

  // Fill descriptor in device memory
  CUtensorMap* tma = reinterpret_cast<CUtensorMap*>(desc.data_ptr<uint8_t>());

  CUresult r = cuTensorMapEncodeTiled(
      tma,
      dtype,
      (cuuint32_t)R,
      global_address ? reinterpret_cast<void *>(global_address) : base.data_ptr(),
      gdim.data(),
      gstride.data(),
      bdim.data(),
      estride.data(),
      interleave,
      swz,
      l2p,
      oob
  );

  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed with error code ", r);

  return desc;
}

// Each client maps one dedicated allocation. CUDA IPC mapping addresses can
// differ between processes. Task pointers and tensor maps use the owner's VA.
static void cuda_check(cudaError_t err) {
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

#include "resident_operands.cuh"

static py::tuple ipc_arena(int64_t bytes) {
  TORCH_CHECK(bytes > 0, "empty IPC arena");
  int device;
  cuda_check(cudaGetDevice(&device));
  void *ptr;
  cuda_check(cudaMalloc(&ptr, bytes));
  auto options = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device);
  auto tensor = torch::from_blob(ptr, {bytes}, [](void *p){ cudaFree(p); }, options);
  cudaIpcMemHandle_t handle;
  cuda_check(cudaIpcGetMemHandle(&handle, ptr));
  return py::make_tuple(tensor, py::bytes(reinterpret_cast<char *>(&handle), sizeof(handle)));
}

static torch::Tensor map_ipc_arena(py::bytes encoded, int64_t bytes) {
  std::string data = encoded;
  cudaIpcMemHandle_t handle;
  TORCH_CHECK(bytes > 0 && data.size() == sizeof(handle), "invalid IPC arena handle");
  std::memcpy(&handle, data.data(), sizeof(handle));
  int device;
  cuda_check(cudaGetDevice(&device));
  void *ptr;
  cuda_check(cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess));
  return torch::from_blob(ptr, {bytes}, [](void *p){ cudaIpcCloseMemHandle(p); },
                          torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device));
}

// Map a process-shared instruction ring into this CUDA context. All tensor
// views retain the original mmap until the last local reference is dropped.
static torch::Tensor register_control(torch::Tensor bytes) {
  TORCH_CHECK(bytes.device().is_cpu() && bytes.is_contiguous() && bytes.dim() == 1 &&
              bytes.scalar_type() == torch::kUInt8 && bytes.numel() > 0,
              "expected a shared CPU byte buffer");
  auto *data = bytes.data_ptr();
  cuda_check(cudaHostRegister(data, bytes.numel(), cudaHostRegisterMapped));
  return torch::from_blob(data, bytes.sizes(), [bytes](void *p) { cudaHostUnregister(p); },
                          bytes.options());
}

static std::atomic_ref<int32_t> ring_word(torch::Tensor words, int index) {
  TORCH_CHECK(words.device().is_cpu() && words.is_contiguous() &&
              words.scalar_type() == torch::kInt32 && index >= 0 && index < words.numel(),
              "invalid host ring counter");
  return std::atomic_ref<int32_t>(words.data_ptr<int32_t>()[index]);
}

// Publish a VM counter only after earlier work on the producer stream. An
// already-idle stream can publish on the CPU without involving the GPU driver
// scheduler. A stream memory operation orders outstanding DMA before the store.
static void publish_on_stream(torch::Tensor words, int index, int value, int64_t stream) {
  auto word = ring_word(words, index);
  auto s = reinterpret_cast<cudaStream_t>(stream);
  auto status = cudaStreamQuery(s);
  if (status == cudaSuccess) {
    word.store(value, std::memory_order_release);
    return;
  }
  if (status != cudaErrorNotReady) cuda_check(status);
  void *mapped;
  cuda_check(cudaHostGetDevicePointer(&mapped, words.data_ptr<int32_t>() + index, 0));
  auto result = cuStreamWriteValue32(reinterpret_cast<CUstream>(s),
                                     reinterpret_cast<CUdeviceptr>(mapped), value, 0);
  TORCH_CHECK(result == CUDA_SUCCESS, "stream counter publication failed: ", int(result));
}

// Join a different producer stream through the same system-scope ring word.
static void wait_on_stream(torch::Tensor words, int index, int value, int64_t stream) {
  if (ring_word(words, index).load(std::memory_order_acquire) == value) return;
  void *mapped;
  cuda_check(cudaHostGetDevicePointer(&mapped, words.data_ptr<int32_t>() + index, 0));
  auto result = cuStreamWaitValue32(reinterpret_cast<CUstream>(stream),
                                    reinterpret_cast<CUdeviceptr>(mapped), value, CU_STREAM_WAIT_VALUE_EQ);
  TORCH_CHECK(result == CUDA_SUCCESS, "stream counter acquisition failed: ", int(result));
}

static int *host_control(torch::Tensor t) {
  TORCH_CHECK(t.device().is_cpu() && t.is_pinned() && t.is_contiguous() &&
              t.scalar_type() == torch::kInt32 && t.dim() == 1 && t.numel() > 4,
              "expected a pinned contiguous CPU int32 mailbox");
  return t.data_ptr<int>();
}

template <int RowGroups, bool DirectLoads = false> static void start_resident(int sms, int64_t shared, torch::Tensor c, torch::Tensor m,
                           torch::Tensor t, torch::Tensor bars, torch::Tensor events,
                           torch::Tensor mailbox, int gate, torch::Tensor epoch, int active_slots, int64_t stream) {
  TORCH_CHECK(sms > 0 && mailbox.numel() == (RowGroups ? 10 : 4 + sms) && gate >= 0 && gate < numInsts,
              "invalid resident grid or gate");
  TORCH_CHECK(epoch.is_cuda() && epoch.numel() == (RowGroups ? 2 : 1) && epoch.scalar_type() == torch::kInt32,
              "invalid resident device counters");
  TORCH_CHECK(active_slots > 0 && active_slots <= (RowGroups ? rowDescriptorSlots : physicalSlots), "invalid descriptor slot count");
  int *mapped;
  cuda_check(cudaHostGetDevicePointer(&mapped, host_control(mailbox), 0));
  TORCH_CHECK(events.device().is_cpu() && events.is_pinned() && events.is_contiguous() &&
              events.scalar_type() == torch::kInt64 && events.numel() == sms * numProfileEvents,
              "expected one pinned timestamp array per CTA");
  uint64_t *mapped_events;
  cuda_check(cudaHostGetDevicePointer(&mapped_events, events.data_ptr(), 0));
  cuda_check(launch_resident(sms, shared, check_tensor_ptr<CInst>(c, "compute"),
                             check_tensor_ptr<MInst>(m, "memory"), check_tensor_ptr<CUtensorMap>(t, "tma"),
                             check_tensor_ptr<int>(bars, "bars"), mapped_events,
                             mapped, gate, epoch.data_ptr<int>(), active_slots, stream, RowGroups, DirectLoads));
}

static void signal_resident(torch::Tensor mailbox, int epoch, int entry, int seed, int records) {
  int *p = host_control(mailbox);
  p[1] = entry;
  p[2] = seed;
  p[3] = records;
  std::atomic_ref<int>(p[0]).store(epoch, std::memory_order_release);
}

static bool resident_parked(torch::Tensor mailbox, int epoch) {
  int *p = host_control(mailbox);
  for (int i = 4; i < mailbox.numel(); ++i)
    if (std::atomic_ref<int>(p[i]).load(std::memory_order_acquire) != epoch) return false;
  return true;
}

enum CachePolicy : int {
  DAE_CACHE_NORMAL = cudaAccessPropertyNormal,
  DAE_CACHE_STREAMING = cudaAccessPropertyStreaming,
  DAE_CACHE_PERSISTING = cudaAccessPropertyPersisting
};

// Set cache policy for a CUDA tensor on the specified stream.
void py_reset_cache_policy(int64_t stream_id) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_id);
  cudaStreamAttrValue attr{};
  attr.accessPolicyWindow.base_ptr = nullptr;
  attr.accessPolicyWindow.num_bytes = 0;
  attr.accessPolicyWindow.hitRatio = 0.0f;
  attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
  attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
  auto err = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
  TORCH_CHECK(err == cudaSuccess, "cudaStreamSetAttribute reset failed: ", cudaGetErrorString(err));
}

void py_tensor_set_cache_policy(
    torch::Tensor t,
    int64_t stream_id,
    float hit_ratio,
    int hit_policy,
    int miss_policy,
    int64_t num_bytes) {
  TORCH_CHECK(t.defined(), "Tensor must be defined");
  TORCH_CHECK(t.is_cuda(), "Tensor must be a CUDA tensor");
  TORCH_CHECK(t.numel() > 0, "Tensor must have storage");

  // Get the current CUDA stream
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_id);

  cudaAccessPolicyWindow apw{};
  apw.base_ptr  = (void*)t.data_ptr();          // some device pointer
  const cudaDeviceProp prop = current_device_prop();

  const size_t tensor_bytes = (size_t)t.numel() * (size_t)t.element_size();
  size_t requested_bytes = tensor_bytes;
  if (num_bytes > 0) {
    requested_bytes = std::min(requested_bytes, static_cast<size_t>(num_bytes));
  }
  if (prop.accessPolicyMaxWindowSize > 0) {
    requested_bytes = std::min(requested_bytes, static_cast<size_t>(prop.accessPolicyMaxWindowSize));
  }
  TORCH_CHECK(requested_bytes > 0, "cache window must be non-zero");
  apw.num_bytes = requested_bytes;
  apw.hitRatio  = hit_ratio;                    // 0..1

  apw.hitProp = static_cast<cudaAccessProperty>(hit_policy);
  apw.missProp = static_cast<cudaAccessProperty>(miss_policy);

  cudaStreamAttrValue attr{};
  attr.accessPolicyWindow = apw;
  auto err = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
  TORCH_CHECK(err == cudaSuccess, "cudaStreamSetAttribute failed: ", cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  auto op = m.def_submodule("opcode", "DAE2 OpCodes");
  #define DAE_OP(name, value) op.attr(#name) = (int)name;
  #include "dae/opcode.cuh.inc"
  #undef DAE_OP

  py::list compute_family_specs;
  #define DAE_OP(name, value)
  #define DAE_DEFINE_COMP_FAMILY(name, ...) { \
    py::dict spec; \
    spec["family"] = py::str(#name); \
    spec["definition"] = py::str(#__VA_ARGS__); \
    compute_family_specs.append(spec); \
  }
  #include "dae/opcode.cuh.inc"
  #undef DAE_OP
  #undef DAE_DEFINE_COMP_FAMILY
  m.attr("compute_family_specs") = compute_family_specs;

  py::list supported_compute_ops;
  #define DAE_COMPUTE_OP(name) supported_compute_ops.append(py::str(#name));
  #include "dae/selected_compute_ops.inc"
  #undef DAE_COMPUTE_OP
  m.attr("supported_compute_ops") = supported_compute_ops;

  auto config = m.def_submodule("config", "DAE2 Configuration Constants");
  config.attr("slot_size") = slotSizeKb * 1024;
  config.attr("num_slots") = numSlots;
  config.attr("physical_slots") = physicalSlots;
  config.attr("row_sm120") = bool(DAE_SM120);
  config.attr("row_mma") = bool(DAE_ROW_MMA);
  config.attr("row_single_shared_bytes") = rowSingleShared;
  config.attr("row_descriptor_group") = rowDescriptorGroup;
  config.attr("row_descriptor_slots") = rowDescriptorSlots;
  config.attr("row_wide_shared_bytes") = rowWideShared;
  config.attr("row_scratch_slots") = rowScratchSlots;
  config.attr("max_insts") = numInsts;
  config.attr("num_profile_events") = numProfileEvents;
  config.attr("max_tmas") = numTmas;
  config.attr("max_bars") = numBars;
  config.attr("num_special_slots") = numSpecialSlots;

  // auto flag = m.def_submodule("flag", "DAE2 Instruction Flags");
  // flag.attr("jump") = MEM_OP_FLAGS_JUMP;
  // flag.attr("writeback") = MEM_OP_FLAGS_WRITEBACK;
  // flag.attr("group") = MEM_OP_FLAGS_GROUP;
  // flag.attr("barrier") = MEM_OP_FLAGS_BARRIER;
  // flag.attr("port") = MEM_OP_FLAGS_PORT;

  // auto cache = m.def_submodule("cache_policy", "DAE2 Cache Policy Constants");
  // cache.attr("normal") = DAE_CACHE_NORMAL;
  // cache.attr("streaming") = DAE_CACHE_STREAMING;
  // cache.attr("persisting") = DAE_CACHE_PERSISTING;

  m.def("set_smem_size", &py_set_smem_size,
            "Set dynamic shared memory size for DAE2 kernel");
  m.def("launch_dae", &py_launch_dae<false>,
            "Launch DAE2 kernel with given parameters");
  m.def("launch_dae_cooperative", &py_launch_dae<true>,
        "Launch a co-resident DAE2 grid asynchronously on the given stream");
  m.def("reserve_philox", &reserve_philox);
  m.def("reserve_philox_range", &reserve_philox_range);
  m.def("module_revision", &module_revision);
  m.def("stage_operands", &stage_operands);
  m.def("ipc_arena", &ipc_arena);
  m.def("map_ipc_arena", &map_ipc_arena);
  m.def("start_resident", &start_resident<0>);
  m.def("start_resident_rows", &start_resident<1>);
  m.def("start_resident_rows_wide", &start_resident<2>);
  m.def("start_resident_rows_compact", &start_resident<2, true>);
  m.attr("resident_operand_bytes") = sizeof(resident_operands::Packet);
  m.attr("resident_packet_done_word") = offsetof(RowOperandPacket, completed) / sizeof(int);
  m.def("pack_resident_operands", &resident_operands::pack);
  m.def("resident_packet_address", &resident_operands::mapped_address);
  m.def("register_control", &register_control);
  m.def("ring_load", [](torch::Tensor t, int i) {
    return ring_word(t, i).load(std::memory_order_acquire);
  });
  m.def("ring_store", [](torch::Tensor t, int i, int v) {
    ring_word(t, i).store(v, std::memory_order_release);
  });
  m.def("ring_claim", [](torch::Tensor t, int i, int old, int v) {
    return ring_word(t, i).compare_exchange_strong(old, v, std::memory_order_acq_rel);
  });
  m.def("publish_on_stream", &publish_on_stream);
  m.def("wait_on_stream", &wait_on_stream);
  m.def("signal_resident", &signal_resident);
  m.def("resident_parked", &resident_parked);
  m.def("build_tma_desc", &py_build_tma_desc,
            py::arg("base"), py::arg("shape"), py::arg("strides_bytes"), py::arg("box_dim"),
            py::arg("elem_strides"), py::arg("swizzle_bytes"), py::arg("interleave_bytes"),
            py::arg("global_address") = 0, py::arg("convert_tf32") = false,
            "Build CUtensorMap descriptor for given tensor and layout");
  m.def("reset_cache_policy", &py_reset_cache_policy,
            py::arg("stream"),
            "Clear the access-policy window on the specified CUDA stream");
  m.def("set_cache_policy", &py_tensor_set_cache_policy,
            py::arg("tensor"),
            py::arg("stream"),
            py::arg("hit_ratio"),
            py::arg("hit_policy"),
            py::arg("miss_policy"),
            py::arg("num_bytes") = -1,
            "Set cache policy for a CUDA tensor on the specified stream");
}
