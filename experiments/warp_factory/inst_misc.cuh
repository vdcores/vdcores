#pragma once
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace warp_inst {
using BF = __nv_bfloat16;
using Pair = unsigned long long;
using Atomic = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;

// The comparator implements ATen GreaterOrNan for BF16 including signed zero.
// Packing reverses the index so a max reduction selects the first equal value.
__device__ inline unsigned order(BF value) {
    unsigned raw = __bfloat16_as_ushort(value);
    if ((raw & 0x7fff) > 0x7f80) return 0xffff;
    if ((raw & 0x7fff) == 0) raw = 0;
    return raw ^ ((raw & 0x8000) ? 0xffffu : 0x8000u);
}

template<int Width, int Chunk>
__device__ unsigned load_pair(const BF* row, int shard) {
    unsigned best = 0;
    for (int i=threadIdx.x; i<Chunk && shard*Chunk+i<Width; i+=blockDim.x)
        best=max(best,(order(row[shard*Chunk+i])<<16) | (0xffffu-i));
    return best;
}

__device__ unsigned warp_max(unsigned pair) {
    return __reduce_max_sync(0xffffffffu,pair);
}

__device__ unsigned cta_max(unsigned pair, unsigned* scratch) {
    const auto lane=threadIdx.x%32;
    if (lane==0) scratch[threadIdx.x/32]=pair;
    __syncthreads();
    return threadIdx.x<32 ? warp_max(lane<blockDim.x/32 ? scratch[lane] : 0u) : 0u;
}

template<int Chunk>
__device__ Pair global_pair(unsigned pair,int shard) {
    unsigned idx=shard*Chunk+0xffffu-(pair & 0xffffu);
    return (Pair(pair>>16)<<32) | (0xffffffffu-idx);
}

__device__ Pair warp_max64(Pair value) {
    for(int d=16;d;d>>=1) value=max(value,__shfl_down_sync(0xffffffffu,value,d));
    return value;
}

template<int Shards>
__device__ void merge_pairs(const Pair* table,int64_t* out,Pair* scratch) {
    Pair result=0;
    for(int i=threadIdx.x;i<Shards;i+=blockDim.x) result=max(result,table[i]);
    result=warp_max64(result);
    if (threadIdx.x%32==0) scratch[threadIdx.x/32]=result;
    __syncthreads();
    if (threadIdx.x<32) {
        result=warp_max64(threadIdx.x<blockDim.x/32 ? scratch[threadIdx.x] : 0ull);
        if(threadIdx.x==0) *out=0xffffffffu-static_cast<unsigned>(result);
    }
}

template<int Width>
__device__ void embedding(const int64_t* ids,const BF* weight,BF* dst) {
    const uint4* row=reinterpret_cast<const uint4*>(weight+ids[blockIdx.x]*Width);
    uint4* output=reinterpret_cast<uint4*>(dst+blockIdx.x*Width);
    for(int k=threadIdx.x;k<Width/8;k+=blockDim.x) output[k]=row[k];
}
} // namespace warp_inst
