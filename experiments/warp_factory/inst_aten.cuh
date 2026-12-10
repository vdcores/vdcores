#pragma once
#include <ATen/native/SharedReduceOps.h>
#include <math_constants.h>
#include "inst_misc.cuh"

namespace warp_inst {
// Keep ATen's original reduction and comparison at each lane. This physical
// representation can feed the same register, shared and global pair consumers.
template<int Width, int Chunk>
__device__ unsigned aten_load_pair(const BF* row,int shard) {
    using Ops=at::native::ArgMaxOps<float>;
    typename Ops::arg_t best(-CUDART_INF_F,INT64_MAX);
    for (int j=threadIdx.x;j<Chunk && shard*Chunk+j<Width;j+=blockDim.x) {
        best=Ops::reduce(best,__bfloat162float(row[shard*Chunk+j]),j);
    }
    if (best.second==INT64_MAX) return 0;
    return (order(__float2bfloat16_rn(best.first))<<16) |
           (0xffffu-static_cast<unsigned>(best.second));
}
} // namespace warp_inst
