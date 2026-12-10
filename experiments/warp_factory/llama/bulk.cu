// Two shared-memory stages deliver the encoded MMA fragments through Hopper TMA.
// Each stage has one producer and a byte-counted completion barrier.
#include "packed.cuh"
#include <cuda_bf16.h>
#include <cute/arch/mma_sm80.hpp>

using BF = __nv_bfloat16;
using MMA = cute::SM80_16x8x16_F32BF16BF16F32_TN;

template<int Steps> struct alignas(128) Stage {
    uint2 low[Steps][32];
    unsigned codes[Steps][32];
};

__device__ unsigned smem(const void *ptr) { return __cvta_generic_to_shared(ptr); }

template<int Steps>
__device__ void load_stage(Stage<Steps> &stage, unsigned long long *bar,
                           packed::View weights, int first) {
    unsigned addr = smem(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(addr), "r"(unsigned(sizeof(stage))) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem(stage.low)), "l"(weights.low + first * 32),
                    "r"(unsigned(sizeof(stage.low))), "r"(addr) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem(stage.codes)), "l"(weights.codes + first * 32),
                    "r"(unsigned(sizeof(stage.codes))), "r"(addr) : "memory");
}

__device__ void wait_ready(unsigned long long *bar, int phase) {
    unsigned ready;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;"
                     "selp.u32 %0, 1, 0, p; }"
                     : "=r"(ready) : "r"(smem(bar)), "r"(phase) : "memory");
    } while (!ready);
}

template<int Warps, int Steps, bool Early, bool Loader>
__global__ void bulk_dot(packed::View weights, const unsigned *x, BF *out, float *partials,
                         const BF *residual, int rows, int cols, int batch) {
    __shared__ Stage<Steps> stages[2];
    __shared__ unsigned long long bar[2], empty[Loader ? 2 : 1];
    __shared__ float4 sums[Warps][32];
    int tile = blockIdx.x, split = blockIdx.y;
    int blocks_k = cols / 16, span = blocks_k / gridDim.y;
    int begin = split * span, first = tile * blocks_k + begin;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (threadIdx.x == 0) {
        for (int slot = 0; slot < 2; ++slot) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem(bar + slot)) : "memory");
            if constexpr (Loader)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem(empty + slot)), "r"(Warps) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if constexpr (!Loader) {
            load_stage(stages[0], bar, weights, first);
            if (span > Steps) load_stage(stages[1], bar + 1, weights, first + Steps);
        }
    }
    __syncthreads();
    float d[4]{};
    const unsigned *input = x + (lane / 4 < batch ? lane / 4 : 0) * (cols / 2) + lane % 4;
    if (Loader && warp == Warps) {
        if (!lane) {
            for (int kb = 0, step = 0; kb < span; kb += Steps, ++step) {
                int slot = step % 2;
                if (step >= 2) wait_ready(empty + slot, (step / 2 - 1) % 2);
                load_stage(stages[slot], bar + slot, weights, first + kb);
            }
        }
    } else {
        if constexpr (Early) cudaGridDependencySynchronize();
        for (int kb = 0, step = 0; kb < span; kb += Steps, ++step) {
            int slot = step % 2;
            wait_ready(bar + slot, (step / 2) % 2);
            #pragma unroll
            for (int w = 0; w < Steps / Warps; ++w) {
                int k = w * Warps + warp;
                int exception = weights.exceptions[first + kb + k];
                uint4 a;
                if (exception >= 0) a = __ldcg(weights.fallback + exception * 32 + lane);
                else a = packed::reconstruct(stages[slot].low[k][lane], stages[slot].codes[k][lane]);
                int offset = (begin + kb + k) * 8;
                MMA::fma(d[0],d[1],d[2],d[3],a.x,a.y,a.z,a.w,input[offset],input[offset+4],
                         d[0],d[1],d[2],d[3]);
            }
            if constexpr (Loader) {
                __syncwarp();
                if (!lane) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                                        :: "r"(smem(empty + slot)) : "memory");
            } else {
                __syncthreads();
                if (threadIdx.x == 0 && kb + 2 * Steps < span)
                    load_stage(stages[slot], bar + slot, weights, first + kb + 2 * Steps);
            }
        }
        sums[warp][lane] = make_float4(d[0],d[1],d[2],d[3]);
    }
    __syncthreads();
    if (warp) return;
    #pragma unroll
    for (int w = 1; w < Warps; ++w) {
        auto v = sums[w][lane]; d[0]+=v.x; d[1]+=v.y; d[2]+=v.z; d[3]+=v.w;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int b = (lane % 4) * 2 + i % 2;
        int r = tile * 16 + lane / 4 + (i / 2) * 8;
        if (b < batch) {
            int idx = b * rows + r;
            if (gridDim.y > 1) partials[(split * batch + b) * rows + r] = d[i];
            else {
                BF v = __float2bfloat16_rn(d[i]);
                out[idx] = residual ? __hadd(v, residual[idx]) : v;
            }
        }
    }
}

__global__ void sum_splits(const float *partial, BF *out, const BF *residual, int count, int splits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float sum = partial[i];
    for (int s = 1; s < splits; ++s) sum += partial[s * count + i];
    BF value = __float2bfloat16_rn(sum);
    out[i] = residual ? __hadd(value,residual[i]) : value;
}

extern "C" int wf_bulk(packed::View w, const unsigned *x, BF *out, float *partials, const BF *residual,
                       int rows, int cols, int batch, int warps, int splits, int steps, int flags, cudaStream_t stream) {
    if (splits<1 || rows%16 || steps<1 || cols%(16*splits*steps) || batch<1 || batch>8)
        return cudaErrorInvalidValue;
    if (flags < 0 || flags > 3) return cudaErrorInvalidValue;
    bool early = flags & 1, loader = flags & 2;
    dim3 grid(rows/16, splits);
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.stream = stream;
    cfg.gridDim = grid;
    cfg.blockDim = dim3(32 * (warps + int(loader)));
    cfg.numAttrs = early ? 1 : 0;
    cfg.attrs = early ? &attr : nullptr;
    cudaError_t e;
    #define LAUNCH(W,S) e = cudaLaunchKernelEx(&cfg, loader ? (early ? bulk_dot<W,S,true,true> : bulk_dot<W,S,false,true>) : \
                                       (early ? bulk_dot<W,S,true,false> : bulk_dot<W,S,false,false>), \
                                                w,x,out,partials,residual,rows,cols,batch)
    #define SELECT(W) if (steps==8) { LAUNCH(W,8); } else if (steps==16) { LAUNCH(W,16); } \
                      else if (steps==32) { LAUNCH(W,32); } else { return cudaErrorInvalidValue; }
    if (warps==4) { SELECT(4) } else if (warps==8) { SELECT(8) } else return cudaErrorInvalidValue;
    #undef SELECT
    #undef LAUNCH
    if (splits>1 && e==cudaSuccess) {
        int count = rows*batch;
        sum_splits<<<(count+255)/256,256,0,stream>>>(partials,out,residual,count,splits);
        e = cudaGetLastError();
    }
    return e;
}
