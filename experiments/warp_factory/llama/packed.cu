#include "packed.cuh"
#include <cooperative_groups.h>
#include <cuda_bf16.h>

namespace {
using BF = __nv_bfloat16;

__global__ void encode(const uint4 *input, uint2 *low, unsigned *codes, int *flags, int count,
                       bool interleaved) {
    int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        uint4 v = input[i];
        unsigned h0 = __byte_perm(v.x, v.y, 0x7531), h1 = __byte_perm(v.z, v.w, 0x7531);
        unsigned d0 = __vsub4(h0 & ~packed::signs, packed::base);
        unsigned d1 = __vsub4(h1 & ~packed::signs, packed::base);
        unsigned code = (d0 & packed::low3) | ((h0 & packed::signs) >> 4) |
                        ((d1 & packed::low3) << 4) | (h1 & packed::signs);
        bool outside = ((d0 | d1) & ~packed::low3) != 0 || code == 0xffffffffu;
        if (!__all_sync(0xffffffff, !outside)) {
            if (!lane)
                flags[i / 32] = 1;
        } else if (!lane)
            flags[i / 32] = 0;
        int low_i = interleaved ? i / 32 * 48 + lane : i;
        int code_i = interleaved ? i / 32 * 96 + lane : i;
        low[low_i] = make_uint2(__byte_perm(v.x, v.y, 0x6420), __byte_perm(v.z, v.w, 0x6420));
        codes[code_i] = code;
    }
}

__global__ void store_exceptions(const uint4 *input, const int *offsets, uint4 *fallback,
                                 uint2 *low, unsigned *codes, int count, bool interleaved) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        int group = offsets[i / 32];
        if (group >= 0) {
            int lane = i % 32;
            fallback[group * 32 + lane] = input[i];
            low[interleaved ? i / 32 * 48 + lane : i] = make_uint2(group, group);
            codes[interleaved ? i / 32 * 96 + lane : i] = 0xffffffffu;
        }
    }
}

template <int mode> __global__ void decode(packed::View w, uint4 *output, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x)
        if constexpr (mode == 3)
            output[i] = packed::vector_fragment(w, i / 32, i % 32);
        else if constexpr (mode == 0)
            output[i] = packed::fragment(w, i / 32, i % 32);
        else
            output[i] = packed::inline_fragment<mode == 2>(w, i / 32, i % 32);
}

// Keep the MMA reduction and output boundaries shared between both deliveries.
template <int mode>
__device__ __forceinline__ uint4 get_fragment(const uint4 *dense, packed::View w, int tile,
                                              int lane) {
    if constexpr (mode == 3)
        return packed::vector_fragment(w, tile, lane);
    else if constexpr (mode == 0)
        return packed::fragment(w, tile, lane);
    else if constexpr (mode > 0)
        return packed::inline_fragment<mode == 2>(w, tile, lane);
    else
        return __ldcg(dense + tile * 32 + lane);
}

template <int mode, int warps, int stages, bool stripe, bool cluster, bool packed_b>
__global__ void project(const uint4 *dense, packed::View w, const unsigned *x, BF *output,
                        float *partial, const BF *residual, int rows, int cols, int batch) {
    int tile = blockIdx.x, split = blockIdx.y, splits = gridDim.y;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int cols16 = cols / 16, begin = cols16 * split / splits, end = cols16 * (split + 1) / splits;
    float c[4] = {};
    int token = lane / 4;
    const unsigned *input = x + (token < batch ? token : 0) * (cols / 2) + lane % 4;
    int bwidth = batch == 1 ? 4 : 32;
    const uint2* packed_input=reinterpret_cast<const uint2*>(x)+(batch==1 ? lane%4:lane);
    for (int k = begin + warp; k < end; k += warps * stages) {
        uint4 a[stages];
        unsigned b0[stages], b1[stages];
#pragma unroll
        for (int j = 0; j < stages; ++j) {
            int step = k + j * warps;
            if (j == 0 || step < end) {
                int physical = stripe ? ((step / 8 * (rows / 16) + tile) * 8 + step % 8)
                                      : tile * cols16 + step;
                a[j] = get_fragment<mode>(dense, w, physical, lane);
                if constexpr(packed_b) {
                    uint2 b=packed_input[step*bwidth];
                    b0[j]=b.x; b1[j]=b.y;
                } else {
                    b0[j] = input[step * 8];
                    b1[j] = input[step * 8 + 4];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < stages; ++j) {
            if (j == 0 || k + j * warps < end) {
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(a[j].x), "r"(a[j].y), "r"(a[j].z), "r"(a[j].w), "r"(b0[j]), "r"(b1[j]));
            }
        }
    }
    __shared__ float4 sums[warps][32];
    sums[warp][lane] = make_float4(c[0], c[1], c[2], c[3]);
    __syncthreads();
    if (!warp) {
#pragma unroll
        for (int i = 1; i < warps; ++i) {
            float4 v = sums[i][lane];
            c[0] += v.x;
            c[1] += v.y;
            c[2] += v.z;
            c[3] += v.w;
        }
        if constexpr (cluster)
            sums[0][lane] = make_float4(c[0], c[1], c[2], c[3]);
    }
    if constexpr (cluster) {
        auto group = cooperative_groups::this_cluster();
        group.sync();
        if (!split && !warp) {
            for (int rank = 1; rank < splits; ++rank) {
                float4 v = *group.map_shared_rank(sums[0] + lane, rank);
                c[0] += v.x;
                c[1] += v.y;
                c[2] += v.z;
                c[3] += v.w;
            }
        }
        // Remote reads must retire before any CTA exits and releases its shared memory.
        group.sync();
        if (split)
            return;
    }
    if (warp)
        return;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        int row = tile * 16 + lane / 4 + 8 * (v / 2), b = (lane % 4) * 2 + v % 2;
        if (b < batch) {
            int index = b * rows + row;
            if (!cluster && splits > 1)
                partial[split * batch * rows + index] = c[v];
            else {
                BF y = __float2bfloat16_rn(c[v]);
                output[index] = residual ? __hadd(y, residual[index]) : y;
            }
        }
    }
}

__global__ void collect(const float *partial, BF *out, const BF *residual, int count, int splits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float x = partial[i];
    for (int s = 1; s < splits; ++s)
        x += partial[s * count + i];
    BF y = __float2bfloat16_rn(x);
    out[i] = residual ? __hadd(y, residual[i]) : y;
}

template <int mode, int warps, int stages, bool stripe, bool packed_b>
cudaError_t launch_project(dim3 grid, bool cluster, cudaStream_t stream, const uint4 *dense,
                           packed::View w, const unsigned *x, BF *y, float *partial,
                           const BF *residual, int rows, int cols, int batch) {
    if (cluster && grid.y > 1) {
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim = {1, grid.y, 1};
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = dim3(warps * 32);
        config.stream = stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
        return cudaLaunchKernelEx(&config, project<mode, warps, stages, stripe, true, packed_b>, dense, w, x,
                                  y, partial, residual, rows, cols, batch);
    }
    project<mode, warps, stages, stripe, false, packed_b>
        <<<grid, 32 * warps, 0, stream>>>(dense, w, x, y, partial, residual, rows, cols, batch);
    return cudaGetLastError();
}

int blocks(int count) { return min(4096, (count + 255) / 256); }
} // namespace

extern "C" int wf_packed_encode(const uint4 *input, uint2 *low, unsigned *codes, int *flags,
                                int count, int interleaved, cudaStream_t s) {
    encode<<<blocks(count), 256, 0, s>>>(input, low, codes, flags, count, interleaved);
    return cudaGetLastError();
}

extern "C" int wf_packed_store(const uint4 *input, const int *offsets, uint4 *fallback, uint2 *low,
                               unsigned *codes, int count, int interleaved, cudaStream_t s) {
    store_exceptions<<<blocks(count), 256, 0, s>>>(input, offsets, fallback, low, codes, count,
                                                   interleaved);
    return cudaGetLastError();
}

extern "C" int wf_packed_decode(packed::View w, uint4 *decoded, int count, int mode,
                                cudaStream_t s) {
    if (mode == 3)
        decode<3><<<blocks(count), 256, 0, s>>>(w, decoded, count);
    else if (mode == 2)
        decode<2><<<blocks(count), 256, 0, s>>>(w, decoded, count);
    else if (mode == 1)
        decode<1><<<blocks(count), 256, 0, s>>>(w, decoded, count);
    else
        decode<0><<<blocks(count), 256, 0, s>>>(w, decoded, count);
    return cudaGetLastError();
}

extern "C" int wf_packed_project(const uint4 *dense, packed::View w, const unsigned *x, BF *y,
                                 float *partial, const BF *residual, int rows, int cols, int batch,
                                 int warps, int splits, int stages, int mode, int stripe,
                                 int cluster, int defer_collect, int b_layout, cudaStream_t s) {
    if ((defer_collect && (splits <= 1 || cluster)) ||
        (warps != 4 && warps != 8 && (!dense || (warps != 1 && warps != 2))) ||
        (stages != 1 && stages != 4) || splits < 1 || batch < 1 || batch > 8 || rows <= 0 ||
        cols <= 0 || (rows % 16) || (cols % 16))
        return cudaErrorInvalidValue;
    dim3 grid(rows / 16, splits);
    cudaError_t error;
#define PK_LAUNCH(C,W,S,T,B) error=launch_project<C,W,S,T,B>(grid,cluster,s,dense,w,x,y,partial,residual,rows,cols,batch)
#define LAUNCH(C,W,S,T) if(b_layout) {PK_LAUNCH(C,W,S,T,true);} else {PK_LAUNCH(C,W,S,T,false);}
#define RUN(C, W, S)                                                                               \
    if (stripe) {                                                                                  \
        LAUNCH(C, W, S, true);                                                                     \
    } else {                                                                                       \
        LAUNCH(C, W, S, false);                                                                    \
    }
#define STAGES(C, W)                                                                               \
    if (stages == 1) {                                                                             \
        RUN(C, W, 1);                                                                              \
    } else {                                                                                       \
        RUN(C, W, 4);                                                                              \
    }
#define WARPS(C)                                                                                   \
    if (warps == 4) {                                                                              \
        STAGES(C, 4)                                                                               \
    } else {                                                                                       \
        STAGES(C, 8)                                                                               \
    }
    if (dense && warps == 1) {
        STAGES(-1, 1)
    } else if (dense && warps == 2) {
        STAGES(-1, 2)
    } else if (dense) {
        WARPS(-1)
    } else if (mode == 3) {
        WARPS(3)
    } else if (mode == 2) {
        WARPS(2)
    } else if (mode == 1) {
        WARPS(1)
    } else {
        WARPS(0)
    }
#undef WARPS
#undef STAGES
#undef RUN
#undef LAUNCH
#undef PK_LAUNCH
    if (error != cudaSuccess || splits == 1 || cluster || defer_collect)
        return error;
    int count = rows * batch;
    collect<<<(count + 255) / 256, 256, 0, s>>>(partial, y, residual, count, splits);
    return cudaGetLastError();
}
