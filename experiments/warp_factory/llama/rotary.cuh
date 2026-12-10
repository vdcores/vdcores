#pragma once
#include <cuda_bf16.h>

// Llama-3 split-half rotation. BF16 products and addition follow the original nvcc contraction
// behavior.
__device__ __forceinline__ __nv_bfloat16 wf_rotary_component(const __nv_bfloat16 *src,
                                                             const __nv_bfloat16 *cosine,
                                                             const __nv_bfloat16 *sine, int d) {
    __nv_bfloat16 rotated = src[(d + 64) % 128];
    if (d < 64)
        rotated = __hneg(rotated);
    return __hadd(__hmul(src[d], cosine[d]), __hmul(rotated, sine[d]));
}
