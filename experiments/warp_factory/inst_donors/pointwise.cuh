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
}  // namespace wf_inst
