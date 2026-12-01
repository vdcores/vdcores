// One fixed data-dependent chain, executed through two coordination methods.
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <ctime>
#include <limits>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

void checked(cudaError_t error) {
  TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
}

// Release a waiting GPU before destroying its stream, including on exceptions.
// Tensor arguments outlive this owner, so GPU accesses cannot outlive the buffers.
struct BenchmarkResources {
  cudaStream_t stream = nullptr;
  cudaEvent_t event = nullptr;
  std::atomic_ref<int32_t> flag;

  explicit BenchmarkResources(int32_t* counter) : flag(*counter) {
    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const auto error = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    if (error != cudaSuccess) {
      cudaStreamDestroy(stream);
      checked(error);
    }
  }

  BenchmarkResources(const BenchmarkResources&) = delete;
  BenchmarkResources& operator=(const BenchmarkResources&) = delete;

  ~BenchmarkResources() {
    flag.store(2, std::memory_order_release);
    cudaStreamSynchronize(stream);
    cudaEventDestroy(event);
    cudaStreamDestroy(stream);
  }
};

int64_t thread_cpu_ns() {
  timespec value{};
  TORCH_CHECK(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) == 0,
              "could not read host thread CPU time");
  return int64_t(value.tv_sec) * 1000000000 + value.tv_nsec;
}

template <bool Signal, bool Reduce = true>
__global__ void chain_producer(const double* input, double* payload, int32_t* counter) {
  __shared__ double partial[256];
  double sum = 0;
  if constexpr (Reduce) {
    for (int i = threadIdx.x; i < 1024; i += blockDim.x)
      sum += input[i] * input[i];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int offset = 128; offset; offset /= 2) {
      if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset];
      __syncthreads();
    }
  }
  if (threadIdx.x == 0) {
    if constexpr (Reduce) payload[0] = partial[0];
    else payload[0] = input[0];
    if constexpr (Signal) {
      cuda::atomic_ref<int32_t, cuda::thread_scope_system> flag(*counter);
      flag.store(1, cuda::memory_order_release);
    }
  }
}

enum class ConsumerMode { Plain, WaitForCpu, AnnounceAndWait };

template <ConsumerMode Mode>
__global__ void chain_consumer(double* payload, int32_t* counter, uint64_t timeout_cycles) {
  if constexpr (Mode != ConsumerMode::Plain) {
    cuda::atomic_ref<int32_t, cuda::thread_scope_system> flag(*counter);
    if constexpr (Mode == ConsumerMode::AnnounceAndWait) flag.store(1, cuda::memory_order_release);
    const auto start = clock64();
    while (flag.load(cuda::memory_order_acquire) != 2) {
      if (clock64() - start >= timeout_cycles) return;
      __nanosleep(64);
    }
  }
  payload[2] = 3 * payload[1];
}

template <typename Ready>
void poll(Ready ready) {
  const auto deadline = Clock::now() + std::chrono::seconds(5);
  unsigned spins = 0;
  while (!ready()) {
    if ((++spins & 1023U) == 0) {
      TORCH_CHECK(Clock::now() < deadline, "CPU/GPU chain timed out");
      std::this_thread::yield();
    }
  }
}

void wait_for_event(cudaEvent_t event) {
  poll([&] {
    const auto status = cudaEventQuery(event);
    if (status == cudaErrorNotReady) return false;
    checked(status);
    return true;
  });
}

int validate_buffers(torch::Tensor input, torch::Tensor payload, torch::Tensor counter,
                     double expected_a, int64_t warmup, int64_t iterations) {
  TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kFloat64 &&
                  input.is_contiguous() && input.numel() == 1024,
              "input must be 1024 contiguous CUDA float64 values");
  TORCH_CHECK(payload.device().is_cpu() && payload.scalar_type() == torch::kFloat64 &&
                  payload.is_contiguous() && payload.numel() == 3,
              "payload must be three contiguous CPU float64 scalars");
  TORCH_CHECK(counter.device().is_cpu() && counter.scalar_type() == torch::kInt32 &&
                  counter.is_contiguous() && counter.numel() == 1,
              "counter must be one contiguous CPU int32 value");
  TORCH_CHECK(iterations > 0 && warmup >= 0 && std::isfinite(expected_a), "invalid run counts/reference");
  int device, host_tables, native_atomics, clock_khz;
  checked(cudaGetDevice(&device));
  TORCH_CHECK(input.get_device() == device, "input must be on the current CUDA device");
  checked(cudaDeviceGetAttribute(&host_tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, device));
  checked(cudaDeviceGetAttribute(&native_atomics, cudaDevAttrHostNativeAtomicSupported, device));
  checked(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device));
  TORCH_CHECK(host_tables && native_atomics, "benchmark requires coherent host memory and native host atomics");
  auto* flag_ptr = counter.data_ptr<int32_t>();
  TORCH_CHECK(reinterpret_cast<uintptr_t>(flag_ptr) % std::atomic_ref<int32_t>::required_alignment == 0,
              "counter is not aligned for atomic_ref");
  std::atomic_ref<int32_t> flag(*flag_ptr);
  TORCH_CHECK(flag.is_lock_free(), "host counter must support lock-free atomics");
  return clock_khz;
}

pybind11::dict sample_results(const std::vector<int64_t> (&wall)[2],
                              const std::vector<int64_t> (&cpu)[2]) {
  pybind11::dict result;
  for (int method = 0; method < 2; ++method) {
    pybind11::dict samples;
    samples["latency_ns"] = wall[method];
    samples["host_thread_cpu_ns"] = cpu[method];
    result[method == 0 ? "traditional" : "custom"] = samples;
  }
  return result;
}
}  // namespace

pybind11::dict benchmark_cpu_gpu_chain(torch::Tensor input, torch::Tensor payload,
                                      torch::Tensor counter, double expected_a,
                                      int64_t warmup, int64_t iterations, int64_t cpu_pause_us) {
  TORCH_CHECK(cpu_pause_us >= 0 && cpu_pause_us <= 1000000, "cpu pause must be between 0 and 1,000,000 us");
  const int clock_khz = validate_buffers(input, payload, counter, expected_a, warmup, iterations);
  auto* data = payload.data_ptr<double>();
  auto* flag_ptr = counter.data_ptr<int32_t>();
  std::atomic_ref<int32_t> flag(*flag_ptr);
  std::vector<int64_t> wall[2], cpu[2];
  for (int method = 0; method < 2; ++method) {
    wall[method].reserve(iterations);
    cpu[method].reserve(iterations);
  }
  checked(cudaDeviceSynchronize());  // Input upload completes before setup/timing.
  BenchmarkResources resources(flag_ptr);
  const auto stream = resources.stream;
  const auto event = resources.event;
  {
    pybind11::gil_scoped_release release;
    for (int64_t pair = 0; pair < warmup + iterations; ++pair) {
      for (int position = 0; position < 2; ++position) {
        const int method = (pair + position) % 2;  // Alternate first method.
        flag.store(0, std::memory_order_release);
        for (int i = 0; i < 3; ++i) data[i] = std::numeric_limits<double>::quiet_NaN();
        const auto cpu_start = thread_cpu_ns();
        const auto start = Clock::now();
        if (method == 0) {
          chain_producer<false><<<1, 256, 0, stream>>>(input.data_ptr<double>(), data, flag_ptr);
          checked(cudaEventRecord(event, stream));
          wait_for_event(event);
          if (cpu_pause_us) std::this_thread::sleep_for(std::chrono::microseconds(cpu_pause_us));
          data[1] = 2 * data[0] + 1;
          chain_consumer<ConsumerMode::Plain><<<1, 1, 0, stream>>>(data, flag_ptr, 0);
        } else {
          chain_producer<true><<<1, 256, 0, stream>>>(input.data_ptr<double>(), data, flag_ptr);
          chain_consumer<ConsumerMode::WaitForCpu><<<1, 1, 0, stream>>>(data, flag_ptr, uint64_t(clock_khz) * 5000);
          // No CUDA API calls between queuing the waiter and acknowledging it.
          poll([&] { return flag.load(std::memory_order_acquire) == 1; });
          if (cpu_pause_us) std::this_thread::sleep_for(std::chrono::microseconds(cpu_pause_us));
          data[1] = 2 * data[0] + 1;
          flag.store(2, std::memory_order_release);
        }
        checked(cudaStreamSynchronize(stream));  // Same endpoint for both.
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        const auto cpu_elapsed = thread_cpu_ns() - cpu_start;
        TORCH_CHECK(data[0] == expected_a && data[1] == 2 * expected_a + 1 &&
                        data[2] == 3 * (2 * expected_a + 1),
                    "chain result disagrees with CPU reference");
        if (pair >= warmup) {
          wall[method].push_back(elapsed);
          cpu[method].push_back(cpu_elapsed);
        }
      }
    }
  }
  auto result = sample_results(wall, cpu);
  result["checked_chains"] = 2 * (warmup + iterations);
  result["expected_a"] = expected_a;
  result["expected_c"] = 3 * (2 * expected_a + 1);
  result["cpu_pause_us"] = cpu_pause_us;
  return result;
}

// Two component experiments share the first benchmark's arithmetic and polling.
// notification: submission -> CPU observes output (drain is outside timing).
// continuation: CPU publishes input -> consumer completes (prequeue is outside).
pybind11::dict benchmark_bridge_component(torch::Tensor input, torch::Tensor payload,
                                         torch::Tensor counter, double expected_a,
                                         bool notification, int64_t warmup,
                                         int64_t iterations, bool signal_baseline,
                                         bool empty_producer) {
  TORCH_CHECK(notification || (!signal_baseline && !empty_producer),
              "notification variants require notification mode");
  const int clock_khz = validate_buffers(input, payload, counter, expected_a, warmup, iterations);
  auto* data = payload.data_ptr<double>();
  auto* flag_ptr = counter.data_ptr<int32_t>();
  std::atomic_ref<int32_t> flag(*flag_ptr);
  const double expected_b = 2 * expected_a + 1;
  std::vector<int64_t> wall[2], cpu[2];
  for (int method = 0; method < 2; ++method) {
    wall[method].reserve(iterations);
    cpu[method].reserve(iterations);
  }
  checked(cudaDeviceSynchronize());
  BenchmarkResources resources(flag_ptr);
  const auto stream = resources.stream;
  const auto event = resources.event;
  {
    pybind11::gil_scoped_release release;
    for (int64_t pair = 0; pair < warmup + iterations; ++pair) {
      for (int position = 0; position < 2; ++position) {
        const int method = (pair + position) % 2;
        flag.store(0, std::memory_order_release);
        for (int i = 0; i < 3; ++i) data[i] = std::numeric_limits<double>::quiet_NaN();
        if (!notification && method == 1) {
          // Wait for proof the consumer is running before starting the timer.
          chain_consumer<ConsumerMode::AnnounceAndWait><<<1, 1, 0, stream>>>(data, flag_ptr, uint64_t(clock_khz) * 5000);
          poll([&] { return flag.load(std::memory_order_acquire) == 1; });
        }
        const auto cpu_start = thread_cpu_ns();
        const auto start = Clock::now();
        double observed_a = 0;
        if (notification) {
          if (method == 0) {
            if (empty_producer)
              chain_producer<true, false><<<1, 256, 0, stream>>>(input.data_ptr<double>(), data, flag_ptr);
            else if (signal_baseline)
              chain_producer<true><<<1, 256, 0, stream>>>(input.data_ptr<double>(), data, flag_ptr);
            else
              chain_producer<false><<<1, 256, 0, stream>>>(input.data_ptr<double>(), data, flag_ptr);
            checked(cudaEventRecord(event, stream));
            wait_for_event(event);
          } else {
            if (empty_producer)
              chain_producer<true, false><<<1, 256, 0, stream>>>(input.data_ptr<double>(), data, flag_ptr);
            else
              chain_producer<true><<<1, 256, 0, stream>>>(input.data_ptr<double>(), data, flag_ptr);
            poll([&] { return flag.load(std::memory_order_acquire) == 1; });
          }
          observed_a = data[0];  // Read after notification, before any CUDA drain.
        } else {
          data[1] = expected_b;
          if (method == 0)
            chain_consumer<ConsumerMode::Plain><<<1, 1, 0, stream>>>(data, flag_ptr, 0);
          else
            flag.store(2, std::memory_order_release);
          checked(cudaStreamSynchronize(stream));
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        const auto cpu_elapsed = thread_cpu_ns() - cpu_start;
        if (notification) checked(cudaStreamSynchronize(stream));
        TORCH_CHECK(notification ? observed_a == expected_a : data[2] == 3 * expected_b,
                    "component output disagrees with CPU reference");
        if (pair >= warmup) {
          wall[method].push_back(elapsed);
          cpu[method].push_back(cpu_elapsed);
        }
      }
    }
  }
  auto result = sample_results(wall, cpu);
  result["checked_operations"] = 2 * (warmup + iterations);
  return result;
}
