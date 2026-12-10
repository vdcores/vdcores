#include "packed_packet.cuh"
#include <cuda_bf16.h>

namespace {
using BF = __nv_bfloat16;
template <int mode, int kw, int prefetch, bool b1>
__global__ void packet(const uint4 *stream, packed::View weights, const unsigned *input, BF *out,
                       float *partial, const BF *residual, int rows, int cols, int batch,
                       bool b_layout) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, tile = blockIdx.x;
    int packets = cols / (16 * 4 * kw), split = blockIdx.y, splits = gridDim.y;
    int first = packets * split / splits, end = packets * (split + 1) / splits;
    int b = lane / 4;
    const unsigned *x = input + lane % 4 + (b1 ? 0 : (b < batch ? b : 0) * (cols / 2));
    constexpr int width = b1 ? 4 : 32;
    const uint2 *bx = reinterpret_cast<const uint2 *>(input) + lane % width;
    float c[4] = {};
    for (int p = first; p < end; p += prefetch) {
        packed_packet::Quartet group[prefetch];
        uint4 av[prefetch][4];
        uint2 bv[prefetch][4];
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
            if (j == 0 || p + j < end) {
                int k = (p + j) * (4 * kw) + warp;
                if constexpr (mode == 2)
                    group[j] = packed_packet::load<kw>(stream, tile, packets, p + j, warp, lane);
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                    int step = k + z * kw, logical = tile * (cols / 16) + step;
                    if constexpr (mode == 0)
                        av[j][z] = __ldcg(stream + logical * 32 + lane);
                    if constexpr (mode == 1)
                        av[j][z] = packed::inline_fragment<false>(weights, logical, lane);
                    bv[j][z] =
                        b_layout ? bx[step * width] : make_uint2(x[step * 8], x[step * 8 + 4]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
            if (j == 0 || p + j < end) {
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                    uint4 a;
                    if constexpr (mode == 2)
                        a = packed_packet::fragment(group[j], weights.fallback, z, lane);
                    else
                        a = av[j][z];
                    uint2 v = bv[j][z];
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(v.x), "r"(v.y));
                }
            }
        }
    }
    __shared__ float4 sums[kw][32];
    sums[warp][lane] = make_float4(c[0], c[1], c[2], c[3]);
    __syncthreads();
    if (warp)
        return;
#pragma unroll
    for (int i = 1; i < kw; ++i) {
        float4 v = sums[i][lane];
        c[0] += v.x;
        c[1] += v.y;
        c[2] += v.z;
        c[3] += v.w;
    }
#pragma unroll
    for (int z = 0; z < 4; ++z) {
        int token = (lane % 4) * 2 + z % 2;
        if (b1 ? token == 0 : token < batch) {
            int idx = tile * 16 + lane / 4 + 8 * (z / 2) + (b1 ? 0 : token * rows);
            if (splits > 1)
                partial[split * rows * batch + idx] = c[z];
            else {
                BF y = __float2bfloat16_rn(c[z]);
                out[idx] = residual ? __hadd(y, residual[idx]) : y;
            }
        }
    }
}

__global__ void reduce(const float *part, BF *out, const BF *residual, int n, int splits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float v = part[i];
    for (int k = 1; k < splits; ++k)
        v += part[k * n + i];
    BF y = __float2bfloat16_rn(v);
    out[i] = residual ? __hadd(y, residual[i]) : y;
}
} // namespace

extern "C" int wf_packet(int mode, const uint4 *stream, packed::View w, const unsigned *x, BF *out,
                         float *part, const BF *residual, int rows, int cols, int batch, int kw,
                         int splits, int prefetch, int b_layout, int defer_collect,
                         cudaStream_t s) {
    if ((defer_collect && splits <= 1) || (kw != 2 && kw != 4 && kw != 8) || rows <= 0 ||
        rows % 16 || cols <= 0 || cols % (16 * 4 * kw) || splits < 1 ||
        splits > cols / (16 * 4 * kw) || batch < 1 || batch > 8 ||
        (prefetch != 1 && prefetch != 2) || mode < 0 || mode > 2)
        return cudaErrorInvalidValue;
    dim3 grid(rows / 16, splits);
#define LAUNCH(M, K, P, B)                                                                         \
    packet<M, K, P, B>                                                                             \
        <<<grid, K * 32, 0, s>>>(stream, w, x, out, part, residual, rows, cols, batch, b_layout)
#define BATCH(M, K, P)                                                                             \
    if (batch == 1) {                                                                              \
        LAUNCH(M, K, P, true);                                                                     \
    } else {                                                                                       \
        LAUNCH(M, K, P, false);                                                                    \
    }
#define DEPTH(M, K)                                                                                \
    if (prefetch == 1) {                                                                           \
        BATCH(M, K, 1)                                                                             \
    } else {                                                                                       \
        BATCH(M, K, 2)                                                                             \
    }
#define WARP(M)                                                                                    \
    switch (kw) {                                                                                  \
    case 2: {                                                                                      \
        DEPTH(M, 2)                                                                                \
    } break;                                                                                       \
    case 4: {                                                                                      \
        DEPTH(M, 4)                                                                                \
    } break;                                                                                       \
    case 8: {                                                                                      \
        DEPTH(M, 8)                                                                                \
    } break;                                                                                       \
    }
    switch (mode) {
    case 0: {
        WARP(0)
    } break;
    case 1: {
        WARP(1)
    } break;
    case 2: {
        WARP(2)
    } break;
    }
#undef WARP
#undef DEPTH
#undef BATCH
#undef LAUNCH
    auto error = cudaGetLastError();
    if (error != cudaSuccess || splits == 1 || defer_collect)
        return error;
    int n = rows * batch;
    reduce<<<(n + 255) / 256, 256, 0, s>>>(part, out, residual, n, splits);
    return cudaGetLastError();
}
