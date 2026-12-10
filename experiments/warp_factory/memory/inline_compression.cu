// Measure a real BF16 weight stream with Hopper inline compression requested.
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define DRIVER(call) do { CUresult e = (call); if (e != CUDA_SUCCESS) { \
  const char *s; cuGetErrorString(e, &s); std::fprintf(stderr, "%s: %s\n", #call, s); std::exit(1); } } while (0)
#define CUDA(call) do { auto e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); std::exit(1); } } while (0)

struct Mapping {
  CUdeviceptr address{};
  CUmemGenericAllocationHandle handle{};
  size_t bytes{};
  bool compressed{};
  Mapping(size_t n, bool request) {
    CUdevice device;
    DRIVER(cuCtxGetDevice(&device));
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
    prop.allocFlags.compressionType = request ? CU_MEM_ALLOCATION_COMP_GENERIC : CU_MEM_ALLOCATION_COMP_NONE;
    size_t unit;
    DRIVER(cuMemGetAllocationGranularity(&unit, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    bytes = (n + unit - 1) / unit * unit;
    DRIVER(cuMemCreate(&handle, bytes, &prop, 0));
    DRIVER(cuMemGetAllocationPropertiesFromHandle(&prop, handle));
    compressed = prop.allocFlags.compressionType == CU_MEM_ALLOCATION_COMP_GENERIC;
    DRIVER(cuMemAddressReserve(&address, bytes, unit, 0, 0));
    DRIVER(cuMemMap(address, bytes, 0, handle, 0));
    CUmemAccessDesc access{prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    DRIVER(cuMemSetAccess(address, bytes, &access, 1));
  }
  ~Mapping() {
    cuMemUnmap(address, bytes);
    cuMemAddressFree(address, bytes);
    cuMemRelease(handle);
  }
};

// Expose repeated high bits to hardware by bit transposition. This encoding
// preserves all BF16 bits. The measured read kernel includes reconstruction.
template<bool Planes> __global__ void encode(const unsigned *src, unsigned *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned word = src[i];
  if constexpr (Planes) {
    unsigned x = 0;
    for (int j = 0; j < 32; ++j) {
      unsigned plane = __ballot_sync(0xffffffffu, (word >> j) & 1);
      if ((i & 31) == j) x = plane;
    }
    word = x;
  }
  out[i] = word;
}

template<bool Planes> __global__ void read_stream(const uint4 *src, unsigned *sums, int n) {
  unsigned total = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    uint4 v = src[i];
    unsigned values[] = {v.x, v.y, v.z, v.w};
    if constexpr (Planes) {
      // A plane group occupies eight adjacent uint4 records. Reconstruct all
      // four words per lane without a second trip to global memory.
      for (int w = 0; w < 4; ++w) {
        unsigned decoded = 0;
        for (int j = 0; j < 32; ++j) {
          unsigned plane = __shfl_sync(0xffffffffu, values[j & 3], (i & 24) + (j >> 2));
          decoded |= ((plane >> ((i & 7) * 4 + w)) & 1) << j;
        }
        total ^= decoded;
      }
    } else total ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  sums[blockIdx.x * blockDim.x + threadIdx.x] = total;
}

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  CUDA(cudaSetDevice(0));
  CUdevice device;
  DRIVER(cuCtxGetDevice(&device));
  int supported;
  DRIVER(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, device));
  if (!supported) { std::puts("generic_compression_supported=0"); return 0; }
  FILE *f = std::fopen(argv[1], "rb");
  if (!f) return 2;
  std::fseek(f, 0, SEEK_END);
  size_t bytes = std::ftell(f);
  if (!bytes || bytes % 4096 || bytes > size_t(1) << 31) return 2;
  std::rewind(f);
  std::vector<unsigned> host(bytes / 4);
  if (std::fread(host.data(), 1, bytes, f) != bytes) return 2;
  std::fclose(f);
  unsigned *source, *sums;
  constexpr int blocks = 132 * 16, threads = 256;
  CUDA(cudaMalloc(&source, bytes));
  CUDA(cudaMalloc(&sums, blocks * threads * sizeof(unsigned)));
  CUDA(cudaMemcpy(source, host.data(), bytes, cudaMemcpyHostToDevice));
  int n = bytes / 4;
  Mapping plain(bytes, false), ilc(bytes, true);
  cudaEvent_t start, stop;
  CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop));
  std::vector<unsigned> reference;
  for (bool planes : {false, true}) {
    for (Mapping *mapping : {&plain, &ilc}) {
      auto out = reinterpret_cast<unsigned*>(mapping->address);
      if (planes) encode<true><<<n/256,256>>>(source,out,n);
      else encode<false><<<n/256,256>>>(source,out,n);
      CUDA(cudaDeviceSynchronize());
    }
    for (int round = -1; round < 9; ++round) {
      for (int j = 0; j < 2; ++j) {
        auto &m = ((j + round + 1) & 1) ? ilc : plain;
        auto in = reinterpret_cast<const uint4*>(m.address);
        CUDA(cudaEventRecord(start));
        for (int r = 0; r < 10; ++r) {
          if (planes) read_stream<true><<<blocks,threads>>>(in,sums,n/4);
          else read_stream<false><<<blocks,threads>>>(in,sums,n/4);
        }
        CUDA(cudaEventRecord(stop)); CUDA(cudaEventSynchronize(stop));
        float ms; CUDA(cudaEventElapsedTime(&ms,start,stop));
        std::vector<unsigned> checksum(blocks * threads);
        CUDA(cudaMemcpy(checksum.data(), sums, checksum.size()*4, cudaMemcpyDeviceToHost));
        if (reference.empty()) reference = checksum;
        if (reference != checksum) { std::fputs("decoded checksum mismatch\n", stderr); return 1; }
        if (round >= 0) std::printf("%zu,%d,%d,%d,%d,%.7f\n",bytes,planes,&m==&ilc,m.compressed,round,ms/10);
      }
    }
  }
  CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(stop));
  CUDA(cudaFree(sums)); CUDA(cudaFree(source));
}
