// Exercise the native VDCores argmax partial and final tasks with the same
// 128-way, two-slice layout as app/python/llama3/sched.py.
#include "task/argmax.cuh"

namespace {
constexpr int chunks = 128;
constexpr int shard = 1024;
constexpr int slice = 65536;
using BF = __nv_bfloat16;

__global__ void partial(const BF* logits, BF* vals, long long* ids, int rows, int repeats) {
    __shared__ long long scratch[32];
    const int chunk = blockIdx.x;
    const size_t first = size_t(chunk / (chunks / 2)) * rows * slice + chunk % (chunks / 2) * shard;
    for (int rep = 0; rep < repeats; ++rep) {
        const size_t idx = size_t(rep) * rows * chunks + chunk;
        _argmax_partial_helper<shard, slice, chunks, BF>(
            rows, scratch, reinterpret_cast<const __nv_bfloat162*>(logits + first), vals + idx, ids + idx);
    }
}

// The final task reads three raw addresses from m2c. Host-side launch ordering
// supplies visibility in this test. Only the surrounding VM transport is stubbed.
struct Slots {
    int next = 0;
    template<int> __device__ int pop() { return next++; }
    template<int, bool, bool> __device__ void push(int, int) {}
};

__global__ void final(const BF* vals, const long long* ids, long long* tokens, int rows) {
    __shared__ long long scratch[32];
    __shared__ MInst insts[3];
    const size_t row = size_t(blockIdx.y) * rows + blockIdx.x;
    if (!threadIdx.x) {
        insts[0].address = reinterpret_cast<uint64_t>(vals + row * chunks);
        insts[1].address = reinterpret_cast<uint64_t>(ids + row * chunks);
        insts[2].address = reinterpret_cast<uint64_t>(tokens + row);
    }
    __syncthreads();
    Slots m2c, c2m;
    task_argmax_reduce_kernel<shard, chunks, BF>(1, nullptr, insts, scratch, m2c, c2m);
}
}  // namespace

extern "C" int check(const BF* logits, BF* vals, long long* ids, long long* tokens,
                     int rows, int repeats, cudaStream_t stream) {
    partial<<<chunks, 128, 0, stream>>>(logits, vals, ids, rows, repeats);
    if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
    final<<<dim3(rows, repeats), 128, 0, stream>>>(vals, ids, tokens, rows);
    return cudaGetLastError();
}
