// Lossless m16n8k16 projections. A K partition owns 1, 2 or 4 output tiles.
// Compile separately so the benchmark can record resources for each shape.
#include "packed.cuh"
#include <cuda_bf16.h>

namespace {
using BF = __nv_bfloat16;
struct Encoded {
    uint2 low;
    unsigned code;
};

__device__ __forceinline__ void mma(float (&c)[4], uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

template <int M, int KW, int P, bool Stripe, int BWidth>
__device__ __forceinline__ void step(packed::View w, const unsigned *x, float (&c)[M][4], int base,
                                     int k, int lane) {
    Encoded a[P][M];
    uint2 b[P];
    // Gather all independent compressed payloads before the first decode/MMA.
#pragma unroll
    for (int j = 0; j < P; ++j) {
        int ki = k + j * KW;
        if constexpr (BWidth)
            b[j] = reinterpret_cast<const uint2 *>(x)[ki * BWidth];
        else
            b[j] = make_uint2(x[ki * 8], x[ki * 8 + 4]);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            int frag = base + (Stripe ? (ki / 8 * M + m) * 8 + ki % 8 : ki * M + m);
            int i = frag * 32 + lane;
            a[j][m].low = __ldcg(w.low + i);
            a[j][m].code = __ldcg(w.codes + i);
        }
    }
#pragma unroll
    for (int j = 0; j < P; ++j) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            auto z = a[j][m];
            uint4 v = z.code == 0xffffffffu ? __ldcg(w.fallback + z.low.x * 32 + lane)
                                            : packed::reconstruct(z.low, z.code);
            mma(c[m], v, b[j]);
        }
    }
}

template <int M, int KW, int P, bool B1, bool Stripe, bool BPacked>
__global__ void multi(packed::View w, const unsigned *input, BF *out, float *partial,
                      const BF *residual, int rows, int cols, int batch) {
    constexpr int groups_per_cta = KW >= 4 ? 1 : 4 / KW;
    constexpr int block_warps = groups_per_cta * KW;
    int rank = threadIdx.x / 32, lane = threadIdx.x % 32;
    int group = blockIdx.x * groups_per_cta + rank / KW, part = blockIdx.y, splits = gridDim.y;
    int cols16 = cols / 16, begin = cols16 * part / splits, end = cols16 * (part + 1) / splits;
    constexpr int bwidth = BPacked ? (B1 ? 4 : 32) : 0;
    auto x = BPacked ? input + 2 * (lane % (B1 ? 4 : 32)) : input + lane % 4;
    if constexpr (!B1 && !BPacked) {
        int b = lane / 4;
        x += (b < batch ? b : 0) * (cols / 2);
    }
    float c[M][4] = {};
    int k = begin + rank % KW, base = group * M * cols16;
    for (; k + (P - 1) * KW < end; k += P * KW)
        step<M, KW, P, Stripe, bwidth>(w, x, c, base, k, lane);
    if constexpr (P > 1)
        for (; k < end; k += KW)
            step<M, KW, 1, Stripe, bwidth>(w, x, c, base, k, lane);
    if constexpr (KW > 1) {
        __shared__ float4 sums[block_warps][M][32];
        if (rank % KW) {
#pragma unroll
            for (int m = 0; m < M; ++m)
                sums[rank][m][lane] = make_float4(c[m][0], c[m][1], c[m][2], c[m][3]);
        }
        __syncthreads();
        if (rank % KW)
            return;
#pragma unroll
        for (int r = 1; r < KW; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                auto v = sums[rank + r][m][lane];
                c[m][0] += v.x;
                c[m][1] += v.y;
                c[m][2] += v.z;
                c[m][3] += v.w;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            int b = lane % 4 * 2 + v % 2;
            if (B1 ? b == 0 : b < batch) {
                int row = (group * M + m) * 16 + lane / 4 + 8 * (v / 2),
                    idx = (B1 ? 0 : b * rows) + row;
                if (splits > 1)
                    partial[part * batch * rows + idx] = c[m][v];
                else {
                    BF y = __float2bfloat16_rn(c[m][v]);
                    out[idx] = residual ? __hadd(y, residual[idx]) : y;
                }
            }
        }
    }
}

__global__ void collect(const float *partial, BF *out, const BF *residual, int count, int splits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float v = partial[i];
    for (int split = 1; split < splits; ++split)
        v += partial[split * count + i];
    BF bf = __float2bfloat16_rn(v);
    out[i] = residual ? __hadd(bf, residual[i]) : bf;
}
__global__ void pack_b(const unsigned *input, uint2 *result, int cols, int batch) {
    int width = batch == 1 ? 4 : 32;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols / 16 * width)
        return;
    int k = i / width, lane = i % width;
    int b = lane / 4 < batch ? lane / 4 : 0;
    const unsigned *base = input + b * (cols / 2) + k * 8 + lane % 4;
    result[i] = make_uint2(base[0], base[4]);
}

} // namespace

extern "C" int wf_pack_b(const unsigned *x, uint2 *y, int cols, int batch, cudaStream_t stream) {
    if (cols <= 0 || cols % 16 || batch < 1 || batch > 8)
        return cudaErrorInvalidValue;
    int count = cols / 16 * (batch == 1 ? 4 : 32);
    pack_b<<<(count + 255) / 256, 256, 0, stream>>>(x, y, cols, batch);
    return cudaGetLastError();
}

extern "C" int wf_packed_multi(packed::View w, const unsigned *x, BF *out, float *partial,
                               const BF *res, int rows, int cols, int batch, int M, int KW,
                               int splits, int P, int stripe, int packed_b, cudaStream_t s) {
    if ((M != 1 && M != 2 && M != 4) || (KW != 1 && KW != 2 && KW != 4 && KW != 8))
        return cudaErrorInvalidValue;
    int groups_per_cta = KW >= 4 ? 1 : 4 / KW;
    if (rows <= 0 || cols <= 0 || rows % (16 * M * groups_per_cta) || cols % 128 || batch < 1 ||
        batch > 8 || (P != 1 && P != 2) || (stripe != 1 && stripe != 8) || splits < 1)
        return cudaErrorInvalidValue;
    dim3 grid(rows / (16 * M * groups_per_cta), splits);
#define CORE(MM, K, P, B, S, BP)                                                                   \
    multi<MM, K, P, B, S, BP>                                                                      \
        <<<grid, 32 * K * groups_per_cta, 0, s>>>(w, x, out, partial, res, rows, cols, batch)
#define RUN(MM, K, P, B, S)                                                                        \
    if (packed_b) {                                                                                \
        CORE(MM, K, P, B, S, true);                                                                \
    } else {                                                                                       \
        CORE(MM, K, P, B, S, false);                                                               \
    }
#define STRIPE(MM, K, P, B)                                                                        \
    if (stripe == 8) {                                                                             \
        RUN(MM, K, P, B, true);                                                                    \
    } else {                                                                                       \
        RUN(MM, K, P, B, false);                                                                   \
    }
#define BATCH(MM, K, P)                                                                            \
    if (batch == 1) {                                                                              \
        STRIPE(MM, K, P, true)                                                                     \
    } else {                                                                                       \
        STRIPE(MM, K, P, false)                                                                    \
    }
#define PREFETCH(MM, K)                                                                            \
    if (P == 2) {                                                                                  \
        BATCH(MM, K, 2)                                                                            \
    } else {                                                                                       \
        BATCH(MM, K, 1)                                                                            \
    }
#define WARPS(MM)                                                                                  \
    switch (KW) {                                                                                  \
    case 1: {                                                                                      \
        PREFETCH(MM, 1)                                                                            \
    } break;                                                                                       \
    case 2: {                                                                                      \
        PREFETCH(MM, 2)                                                                            \
    } break;                                                                                       \
    case 4: {                                                                                      \
        PREFETCH(MM, 4)                                                                            \
    } break;                                                                                       \
    case 8: {                                                                                      \
        PREFETCH(MM, 8)                                                                            \
    } break;                                                                                       \
    }
    switch (M) {
    case 1: {
        WARPS(1)
    } break;
    case 2: {
        WARPS(2)
    } break;
    case 4: {
        WARPS(4)
    } break;
    }
#undef WARPS
#undef PREFETCH
#undef BATCH
#undef STRIPE
#undef RUN
#undef CORE
    auto error = cudaGetLastError();
    if (error != cudaSuccess || splits == 1)
        return error;
    int count = rows * batch;
    collect<<<(count + 255) / 256, 256, 0, s>>>(partial, out, res, count, splits);
    return cudaGetLastError();
}
