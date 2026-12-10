// Driver for the original Apache-2.0 FlashInfer RMSNormKernel. The generated
// include is its exact definition and copyright at the pinned upstream revision.
#include <flashinfer/math.cuh>
#include <flashinfer/utils.cuh>
#include <flashinfer/vec_dtypes.cuh>

namespace flashinfer::norm {
#include "rms_norm_upstream.inc"
}

extern "C" int wf_fi_norm(__nv_bfloat16* x, __nv_bfloat16* w, __nv_bfloat16* y,
                          int batch, float eps, int threads, cudaStream_t stream) {
    constexpr unsigned hidden = 4096, elements = 8;
    if (batch < 1 || batch > 8 || (threads != 256 && threads != 512)) return cudaErrorInvalidValue;
    unsigned warps = threads/32;
    flashinfer::norm::RMSNormKernel<elements><<<batch, dim3(32,warps), warps*sizeof(float), stream>>>(
        x, w, y, hidden, hidden, hidden, 0.f, eps);
    return cudaGetLastError();
}
