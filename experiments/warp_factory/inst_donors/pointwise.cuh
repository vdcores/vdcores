// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_bf16.h>

namespace wf_inst {
using BF=__nv_bfloat16;

// vLLM scalar SiLU with alpha=1. See README for source and licensing.
__device__ __forceinline__ BF silu(BF x) {
    float a=float(x);
    return __float2bfloat16_rn(a/(1.f+expf(-a)));
}

// Explicit rounding at the published SSA instruction boundary prevents FMA
// contraction when a compiler moves the producer and consumer into one warp.
__device__ __forceinline__ BF mul(BF x,BF y) {return __hmul_rn(x,y);}
__device__ __forceinline__ BF residual_add(BF x,BF y) {return __hadd_rn(x,y);}
// An order-only consumer can make its producer's arithmetic otherwise dead.
// The checksum depends on all eight BF16 results. Volatile shared memory is
// observable to ptxas, with a separate word for every participating thread.
template<int Slot> __device__ __forceinline__ volatile unsigned* completion_words() {
    __shared__ volatile unsigned words[128];
    return words;
}
template<int Slot> __device__ __forceinline__ void publish_completion(const BF* values) {
    unsigned checksum=0;
#pragma unroll
    for(int i=0;i<8;i+=2) {
        unsigned lo=__bfloat16_as_ushort(values[i]);
        unsigned hi=__bfloat16_as_ushort(values[i+1]);
        checksum^=lo | (hi<<16);
    }
    completion_words<Slot>()[threadIdx.x]=checksum;
}
template<int Slot> __device__ __forceinline__ void await_completion(int producer_thread) {
    __syncwarp(__activemask());
    // A fused consumer must observe its publisher even if the numerical
    // operands are independent. The cross-warp case is released by m2c first.
    static_cast<void>(completion_words<Slot>()[producer_thread]);
}
}  // namespace wf_inst
