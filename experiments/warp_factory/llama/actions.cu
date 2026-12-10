// WarpFactory decode actions for the Hopper Llama-3.1-8B checkpoint.
#include "dae/virtualcore.cuh"
// The queue uses thread-role macros from virtualcore.cuh.
#include "dae/queue.cuh"
#include "packed.cuh"
#include "packed_packet.cuh"
#include "rotary.cuh"
#include "task/rms_norm.cuh"
#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cute/arch/mma_sm80.hpp>
#include <cute/tensor.hpp>
#include <math_constants.h>
#include <vector>

using BF = __nv_bfloat16;
using MMA = cute::SM80_16x8x16_F32BF16BF16F32_TN;

namespace {
constexpr int H = 4096;
constexpr int D = 128;
constexpr int QH = 32;
constexpr int KV = 8;
constexpr unsigned mask = 0xffffffff;

// Lane layout of the A register fragment of m16n8k16.row.col. Store the
// four bfloat162 registers of each lane adjacently. All 32 loads coalesce.
__global__ void pack(const unsigned *w, uint4 *packed, int rows, int cols, int stripe) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * cols / 8;
         i += blockDim.x * gridDim.x) {
        int lane = i % 32;
        int k = (i / 32 % (cols / 16)) * 8 + lane % 4;
        int row = (i / (2 * cols)) * 16 + lane / 4;
        const unsigned *a = w + size_t(row) * (cols / 2) + k;
        int ki = i / 32 % (cols / 16), tile = i / (2 * cols);
        int destination =
            !stripe ? i : ((ki / stripe * (rows / 16) + tile) * stripe + ki % stripe) * 32 + lane;
        packed[destination] = make_uint4(a[0], a[8 * (cols / 2)], a[4], a[8 * (cols / 2) + 4]);
    }
}

template <bool Stream, bool Compressed = false, int Lead = 0>
__device__ __forceinline__ void dot_tile(const uint4 *weights, const unsigned *input, int k_begin,
                                         int k_end, int cols, int batch, int warps, float (&c)[4],
                                         int tile, int rows, packed::View compressed = {}) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    int b = lane / 4;
    const unsigned *x = input + (b < batch ? b : 0) * (cols / 2) + lane % 4;
    // Stream layout packs eight adjacent K fragments together, then consecutive
    // output tiles. Group independent global loads before the dependent MMAs.
    constexpr int Stripe = 8;

    auto weight = [&](int k) {
        int fragment = Stream ? (k / Stripe * (rows / 16) + tile) * Stripe + k % Stripe
                              : tile * (cols / 16) + k;
        if constexpr (Compressed)
            return packed::fragment(compressed, fragment, lane);
        else
            return __ldcg(weights + fragment * 32 + lane);
    };
    int k = k_begin + warp;
    // A dependent launch can execute immutable A operand delivery and exact
    // decoding before RMS publishes B. Register-live fragments are consumed once.
    if constexpr (Lead > 0) {
        uint4 early[Lead];
#pragma unroll
        for (int u = 0; u < Lead; ++u) {
            int ku = k + u * warps;
            if (ku < k_end)
                early[u] = weight(ku);
        }
        cudaGridDependencySynchronize();
#pragma unroll
        for (int u = 0; u < Lead; ++u) {
            int ku = k + u * warps;
            if (ku < k_end) {
                auto a = early[u];
                unsigned b0 = x[ku * 8], b1 = x[ku * 8 + 4];
                MMA::fma(c[0], c[1], c[2], c[3], a.x, a.y, a.z, a.w, b0, b1, c[0], c[1], c[2],
                         c[3]);
            }
        }
        k += Lead * warps;
    }
    if constexpr (Stream) {
        for (; k + 3 * warps < k_end; k += 4 * warps) {
            uint4 av[4];
            uint2 bv[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                int ku = k + u * warps;
                av[u] = weight(ku);
                bv[u] = make_uint2(x[ku * 8], x[ku * 8 + 4]);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const auto a = av[u];
                const auto b = bv[u];
                MMA::fma(c[0], c[1], c[2], c[3], a.x, a.y, a.z, a.w, b.x, b.y, c[0], c[1], c[2],
                         c[3]);
            }
        }
    }
    for (; k < k_end; k += warps) {
        uint4 a = weight(k);
        unsigned b0 = x[k * 8], b1 = x[k * 8 + 4];
        MMA::fma(c[0], c[1], c[2], c[3], a.x, a.y, a.z, a.w, b0, b1, c[0], c[1], c[2], c[3]);
    }
}

// The same dot_tile body drives inline and graph-edge epilogues. Each CTA
// owns 16 output rows and one rectangular K partition. The one-partition
// form retires BF16 outputs immediately. Other forms export FP32 partials.
template <int Warps, bool Stream = false, bool Compressed = false, int Lead = 0>
__device__ __forceinline__ void
project_registers(const uint4 *w, const unsigned *input, float (&c)[4], packed::View payload,
                  int rows, int cols, int batch, int tile, int part, int parts) {
    int k_tiles = cols / 16;
    int begin = k_tiles * part / parts;
    int end = k_tiles * (part + 1) / parts;
    dot_tile<Stream, Compressed, Lead>(w, input, begin, end, cols, batch, Warps, c, tile, rows,
                                       payload);
    __shared__ float4 warp_sums[Warps][32];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    warp_sums[warp][lane] = make_float4(c[0], c[1], c[2], c[3]);
    __syncthreads();
    if (warp)
        return;
#pragma unroll
    for (int i = 1; i < Warps; ++i) {
        float4 v = warp_sums[i][lane];
        c[0] += v.x;
        c[1] += v.y;
        c[2] += v.z;
        c[3] += v.w;
    }
}

template <int Warps, bool Partial, bool Residual, bool Stream = false, bool Compressed = false>
__device__ __forceinline__ void project_tile(const uint4 *w, const unsigned *input, BF *output,
                                             float *partial, const BF *residual, int rows, int cols,
                                             int batch, int tile, int part, int parts,
                                             packed::View payload = {}) {
    float c[4] = {};
    project_registers<Warps, Stream, Compressed>(w, input, c, payload, rows, cols, batch, tile,
                                                 part, parts);
    if (threadIdx.x >= 32)
        return;
    int lane = threadIdx.x;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        int row = tile * 16 + lane / 4 + 8 * (v / 2);
        int b = (lane % 4) * 2 + (v % 2);
        if (b < batch) {
            int index = b * rows + row;
            if constexpr (Partial) {
                partial[part * batch * rows + index] = c[v];
            } else {
                BF value = __float2bfloat16_rn(c[v]);
                if constexpr (Residual)
                    value = __hadd(value, residual[index]);
                output[index] = value;
            }
        }
    }
}

template <int Warps, bool Partial, bool Residual, bool Stream = false>
__global__ void project(const uint4 *w, const unsigned *input, BF *output, float *partial,
                        const BF *residual, int rows, int cols, int batch) {
    project_tile<Warps, Partial, Residual, Stream>(w, input, output, partial, residual, rows, cols,
                                                   batch, blockIdx.x, blockIdx.y, gridDim.y);
}

__device__ __forceinline__ void collect_one(const float *partial, BF *out, const BF *residual,
                                            int count, int splits, int i) {
    if (i >= count)
        return;
    float val = partial[i];
    for (int j = 1; j < splits; ++j)
        val += partial[j * count + i];
    BF rounded = __float2bfloat16_rn(val);
    out[i] = residual ? __hadd(rounded, residual[i]) : rounded;
}

__global__ void collect(const float *p, BF *y, const BF *r, int count, int splits) {
    collect_one(p, y, r, count, splits, blockIdx.x * blockDim.x + threadIdx.x);
}

template <bool Trigger> __global__ void norm(const BF *x, const BF *w, BF *y, float eps) {
    if constexpr (Trigger)
        cudaTriggerProgrammaticLaunchCompletion();
    __shared__ float sums[4];
    _rms_helper_one_row<H, 128>(w, x + blockIdx.x * H, y + blockIdx.x * H, sums,
                                __float2bfloat16_rn(eps));
}

__device__ __forceinline__ void rotate_head(const BF *qkv, const BF *cosine, const BF *sine, BF *q,
                                            BF *key, BF *value, int seq, int b, int head, int d) {
    const BF *source = qkv + b * ((QH + KV * 2) * D) + head * D;
    if (head < QH + KV) {
        BF *target =
            head < QH ? q + (b * QH + head) * D : key + ((b * KV + head - QH) * seq + seq - 1) * D;
        target[d] = wf_rotary_component(source, cosine, sine, d);
    } else {
        int kv = head - QH - KV;
        value[((b * KV + kv) * seq + seq - 1) * D + d] = source[d];
    }
}

__global__ void rope_cache(const BF *qkv, const BF *cos, const BF *sin, BF *q, BF *k, BF *v,
                           int seq) {
    rotate_head(qkv, cos, sin, q, k, v, seq, blockIdx.y, blockIdx.x, threadIdx.x);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        x += __shfl_down_sync(mask, x, i);
    return x;
}

__device__ __forceinline__ void attend_head(const BF *q, const BF *keys, const BF *values, BF *out,
                                            int seq, int b, int head, float *score) {
    int t = threadIdx.x;
    int lane = t % 32, warp = t / 32;
    q += (b * QH + head) * D;
    keys += (b * KV + head / 4) * seq * D;
    values += (b * KV + head / 4) * seq * D;
    __shared__ float maxima[8], sum;
    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        qv[j] = float(q[lane + j * 32]);
    for (int pos = warp; pos < seq; pos += 8) {
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            dot = fmaf(qv[j], float(keys[pos * D + lane + j * 32]), dot);
        dot = warp_sum(dot);
        if (!lane)
            score[pos] = dot * 0.12751743082480508f;
    }
    __syncthreads();
    float mx = -CUDART_INF_F;
    for (int pos = t; pos < seq; pos += 256)
        mx = fmaxf(mx, score[pos]);
    for (int offset = 16; offset; offset /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(mask, mx, offset));
    if (!lane)
        maxima[warp] = mx;
    __syncthreads();
    mx = maxima[0];
#pragma unroll
    for (int i = 1; i < 8; ++i)
        mx = fmaxf(mx, maxima[i]);
    // All warps must finish reading maxima before it stores the denominator.
    __syncthreads();
    float den = 0;
    for (int pos = t; pos < seq; pos += 256) {
        float p = exp2f(score[pos] - mx);
        score[pos] = float(__float2bfloat16_rn(p));
        den += p;
    }
    den = warp_sum(den);
    if (!lane)
        maxima[warp] = den;
    __syncthreads();
    if (!t) {
        float total = 0;
        for (int i = 0; i < 8; ++i)
            total += maxima[i];
        sum = total;
    }
    __syncthreads();
    if (t < D) {
        float acc = 0;
        for (int pos = 0; pos < seq; ++pos)
            acc = fmaf(score[pos], float(values[pos * D + t]), acc);
        out[(b * QH + head) * D + t] = __float2bfloat16_rn(acc / sum);
    }
}

__global__ void attention(const BF *q, const BF *keys, const BF *values, BF *out, int seq) {
    extern __shared__ float score[];
    attend_head(q, keys, values, out, seq, blockIdx.y, blockIdx.x, score);
}

__device__ __forceinline__ BF gate_value(BF gate, BF up) {
    float g = float(gate);
    return __float2bfloat16_rn(g / (1 + expf(-g)) * float(up));
}

__global__ void gated(const BF *packed, BF *output, int width) {
    int r = blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= width)
        return;
    packed += blockIdx.y * (2 * width);
    output[blockIdx.y * width + r] = gate_value(packed[r], packed[r + width]);
}
#include "gate_projection.cuh"
#include "fixed_gate.cuh"
#include "partitioned.cuh"
#include "argmax.cuh"
#include "persistent.cuh"
} // namespace

extern "C" int wf_pack(const void *src, void *dst, int rows, int cols, int stripe, cudaStream_t s) {
    int blocks = min(4096, (rows * cols / 8 + 255) / 256);
    pack<<<blocks, 256, 0, s>>>((const unsigned *)src, (uint4 *)dst, rows, cols, stripe);
    return cudaGetLastError();
}
extern "C" int wf_project(const void *w, const void *x, void *y, void *part, const void *res,
                          int rows, int cols, int batch, int warps, int splits, int stream_layout,
                          cudaStream_t s) {
    dim3 grid(rows / 16, splits);
#define PROJECT(W, S, R, L)                                                                        \
    project<W, S, R, L><<<grid, 32 * W, 0, s>>>((const uint4 *)w, (const unsigned *)x, (BF *)y,    \
                                                (float *)part, (const BF *)res, rows, cols, batch)
#define SELECT(W, L)                                                                               \
    if (splits > 1) {                                                                              \
        PROJECT(W, true, false, L);                                                                \
    } else if (res) {                                                                              \
        PROJECT(W, false, true, L);                                                                \
    } else {                                                                                       \
        PROJECT(W, false, false, L);                                                               \
    }
    if (warps == 4) {
        if (stream_layout) {
            SELECT(4, true)
        } else {
            SELECT(4, false)
        }
    } else if (warps == 8) {
        if (stream_layout) {
            SELECT(8, true)
        } else {
            SELECT(8, false)
        }
    } else {
        return cudaErrorInvalidValue;
    }
#undef SELECT
#undef PROJECT
    auto e = cudaGetLastError();
    if (e != cudaSuccess || splits == 1)
        return e;
    int count = batch * rows;
    collect<<<(count + 255) / 256, 256, 0, s>>>((const float *)part, (BF *)y, (const BF *)res,
                                                count, splits);
    return cudaGetLastError();
}
extern "C" int wf_norm(const void *x, const void *w, void *y, int batch, float eps, int trigger,
                       cudaStream_t s) {
    if (trigger)
        norm<true><<<batch, 128, 0, s>>>((const BF *)x, (const BF *)w, (BF *)y, eps);
    else
        norm<false><<<batch, 128, 0, s>>>((const BF *)x, (const BF *)w, (BF *)y, eps);
    return cudaGetLastError();
}
#include "rope_prefetch.cuh"

extern "C" int wf_rope(const void *qkv, const void *cos, const void *sin, void *q, void *k, void *v,
                       int batch, int seq, cudaStream_t s) {
    rope_cache<<<dim3(QH + 2 * KV, batch), D, 0, s>>>(
        (const BF *)qkv, (const BF *)cos, (const BF *)sin, (BF *)q, (BF *)k, (BF *)v, seq);
    return cudaGetLastError();
}
extern "C" int wf_attention(const void *q, const void *k, const void *v, void *out, int batch,
                            int seq, cudaStream_t s) {
    attention<<<dim3(QH, batch), 256, seq * sizeof(float), s>>>((const BF *)q, (const BF *)k,
                                                                (const BF *)v, (BF *)out, seq);
    return cudaGetLastError();
}
extern "C" int wf_gate(const void *x, void *y, int batch, int width, cudaStream_t s) {
    gated<<<dim3((width + 255) / 256, batch), 256, 0, s>>>((const BF *)x, (BF *)y, width);
    return cudaGetLastError();
}
extern "C" int wf_capacity(int seq, int compressed, int *result) {
    int active = 0, device = 0, sms = 0;
    cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, compressed ? persistent_decode<true> : persistent_decode<false>, 256,
        seq * sizeof(float));
    if (e != cudaSuccess)
        return e;
    if ((e = cudaGetDevice(&device)) != cudaSuccess)
        return e;
    if ((e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) != cudaSuccess)
        return e;
    *result = active * sms;
    return cudaSuccess;
}
extern "C" int wf_persistent(void *raw, int blocks, int compressed, cudaStream_t stream) {
    auto *p = static_cast<PersistentParams *>(raw);
    void *params[] = {p};
    return cudaLaunchCooperativeKernel(
        (void *)(compressed ? persistent_decode<true> : persistent_decode<false>), dim3(blocks),
        dim3(256), params, p->seq * sizeof(float), stream);
}
extern "C" int wf_gate_project(const void *w, packed::View packed_w, const void *x, void *z,
                               void *partial, int batch, int warps, int splits, int pdl, int lead,
                               int b_layout, cudaStream_t s) {
#define GATE(W, C)                                                                                 \
    launch_gate<W, C>(s, (const uint4 *)w, packed_w, (const unsigned *)x, (BF *)z,                 \
                      (float *)partial, batch, splits, pdl, lead, b_layout)
    if (warps == 8)
        return w ? GATE(8, false) : GATE(8, true);
    if (warps == 4)
        return w ? GATE(4, false) : GATE(4, true);
    return cudaErrorInvalidValue;
#undef GATE
}

extern "C" int wf_graph_pdl_edges(void *graph, int *count) {
    size_t n = 0;
    auto g = static_cast<cudaGraph_t>(graph);
    cudaError_t e = cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &n);
    if (e != cudaSuccess)
        return e;
    std::vector<cudaGraphNode_t> from(n), to(n);
    std::vector<cudaGraphEdgeData> edges(n);
    if ((e = cudaGraphGetEdges(g, from.data(), to.data(), edges.data(), &n)) != cudaSuccess)
        return e;
    *count = 0;
    for (auto edge : edges)
        *count += edge.type == cudaGraphDependencyTypeProgrammatic &&
                  edge.from_port == cudaGraphKernelNodePortProgrammatic;
    return cudaSuccess;
}

namespace {
struct WeightPlanes {
    const char *ptr[4];
    size_t bytes[4];
};
__global__ void prefetch_planes(WeightPlanes p) {
    for (int plane = 0; plane < 4; ++plane) {
        for (size_t offset = (blockIdx.x * blockDim.x + threadIdx.x) * 128ull;
             offset < p.bytes[plane]; offset += gridDim.x * blockDim.x * 128ull) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p.ptr[plane] + offset));
        }
    }
}
} // namespace
extern "C" int wf_prefetch(void *spec, int blocks, cudaStream_t stream) {
    prefetch_planes<<<blocks, 128, 0, stream>>>(*static_cast<WeightPlanes *>(spec));
    return cudaGetLastError();
}

extern "C" int wf_partitioned(void *raw, const void *x, void *y, void *partial, const void *res,
                              int rows, int cols, int batch, int warps, int splits, int stages,
                              int b_layout, int *counters, cudaStream_t s) {
    PartitionedView w = *static_cast<PartitionedView *>(raw);
    dim3 grid(rows / 16, splits);
#define LAUNCH_PART(W, S, B, LAST)                                                                 \
    partitioned_project<W, S, B, LAST><<<grid, 32 * W, 0, s>>>(                                    \
        w, (const unsigned *)x, (BF *)y, (float *)partial, (const BF *)res, rows, cols, batch, counters)
#define PROJECT_B(W, S, B)                                                                         \
    if (counters) { LAUNCH_PART(W, S, B, true); } else { LAUNCH_PART(W, S, B, false); }
#define RUN(W, S)                                                                                  \
    if (b_layout) {                                                                                \
        PROJECT_B(W, S, true);                                                                     \
    } else {                                                                                       \
        PROJECT_B(W, S, false);                                                                    \
    }
#define SELECT(W)                                                                                  \
    if (stages == 1) {                                                                             \
        RUN(W, 1);                                                                                 \
    } else {                                                                                       \
        RUN(W, 4);                                                                                 \
    }
    if (warps == 4) {
        SELECT(4)
    } else if (warps == 8) {
        SELECT(8)
    } else
        return cudaErrorInvalidValue;
#undef SELECT
#undef RUN
#undef PROJECT_B
#undef LAUNCH_PART
    auto e = cudaGetLastError();
    if (e != cudaSuccess || splits == 1 || counters)
        return e;
    int count = batch * rows;
    collect<<<(count + 255) / 256, 256, 0, s>>>((const float *)partial, (BF *)y, (const BF *)res,
                                                count, splits);
    return cudaGetLastError();
}
extern "C" int wf_partition_restore(void *v, void *out, int rows, int cols, int splits,
                                    cudaStream_t s) {
    partition_restore<<<rows / 16 * splits, 256, 0, s>>>(
        *static_cast<PartitionedView *>(v), static_cast<uint4 *>(out), cols / 16, splits);
    return cudaGetLastError();
}

namespace {
// Retire split-K partials, publish the residual row and normalize the same
// rounded values in CTA shared memory. The original RMS helper is unchanged.
template <bool Trigger>
__global__ void collect_normalize(const float *partial, const BF *residual, const BF *affine,
                                  BF *hidden, BF *normalized, int batch, int splits, float eps) {
    __builtin_assume(threadIdx.x < 128);
    if constexpr (Trigger)
        cudaTriggerProgrammaticLaunchCompletion();
    __shared__ __align__(16) BF row[H];
    __shared__ float sums[4];
    int b = blockIdx.x;
    auto rp = reinterpret_cast<const __nv_bfloat162 *>(residual + b * H);
    auto yp = reinterpret_cast<__nv_bfloat162 *>(hidden + b * H);
    auto sp = reinterpret_cast<__nv_bfloat162 *>(row);
    for (int i = threadIdx.x; i < H / 4; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4 *>(partial + b * H)[i];
        for (int j = 1; j < splits; ++j) {
            auto vj = reinterpret_cast<const float4 *>(partial + (j * batch + b) * H)[i];
            v.x += vj.x;
            v.y += vj.y;
            v.z += vj.z;
            v.w += vj.w;
        }
        __nv_bfloat162 a = __hadd2(__floats2bfloat162_rn(v.x, v.y), rp[i * 2]);
        __nv_bfloat162 c = __hadd2(__floats2bfloat162_rn(v.z, v.w), rp[i * 2 + 1]);
        sp[i * 2] = a;
        sp[i * 2 + 1] = c;
        yp[i * 2] = a;
        yp[i * 2 + 1] = c;
    }
    __syncthreads();
    _rms_helper_one_row<H, 128>(affine, row, normalized + b * H, sums, __float2bfloat16_rn(eps));
}
} // namespace
extern "C" int wf_collect_norm(const void *partial, const void *residual, const void *weight,
                               void *hidden, void *normalized, int batch, int splits, float eps,
                               int trigger, cudaStream_t s) {
#define RETIRE(T)                                                                                  \
    collect_normalize<T><<<batch, 128, 0, s>>>((const float *)partial, (const BF *)residual,       \
                                               (const BF *)weight, (BF *)hidden, (BF *)normalized, \
                                               batch, splits, eps)
    if (trigger) {
        RETIRE(true);
    } else {
        RETIRE(false);
    }
#undef RETIRE
    return cudaGetLastError();
}
namespace {
template <bool Trigger, bool Stage, bool PackedB=false>
__global__ __launch_bounds__(128) void fixed_norm(const BF *x, const BF *w, BF *y, float eps,int batch) {
    // This launch really is one fixed 128-thread CTA per row. Propagating the
    // bound lets nvcc fully unroll the original helper's 16 dependent BF16 FMAs.
    __builtin_assume(threadIdx.x < 128);
    if constexpr (Trigger)
        cudaTriggerProgrammaticLaunchCompletion();
    __shared__ float sums[4];
    int token = PackedB && blockIdx.x >= batch ? 0 : blockIdx.x;
    const BF *row = x + token * H;
    if constexpr (Stage) {
        __shared__ __align__(16) BF local_x[H], local_w[H];
#pragma unroll
        for (int j = 0; j < H / (8 * 128); ++j) {
            int i = 128 * j + threadIdx.x;
            reinterpret_cast<uint4 *>(local_x)[i] = reinterpret_cast<const uint4 *>(row)[i];
            reinterpret_cast<uint4 *>(local_w)[i] = reinterpret_cast<const uint4 *>(w)[i];
        }
        __syncthreads();
        BF* dest=PackedB ? local_x : y + blockIdx.x*H;
        _rms_helper_one_row<H, 128>(local_w, local_x, dest, sums, __float2bfloat16_rn(eps));
        if constexpr(PackedB) {
            __syncthreads();
            int width=gridDim.x==1 ? 4 : 32;
            auto words=reinterpret_cast<const unsigned*>(local_x);
            auto block=reinterpret_cast<uint2*>(y)+blockIdx.x*4;
#pragma unroll
            for(int j=0;j<H/(4*128);++j) {
                int i=threadIdx.x+j*128;
                int pair=i%4,k=i/4;
                block[k*width+pair]=make_uint2(words[k*8+pair],words[k*8+pair+4]);
            }
        }
    } else {
        _rms_helper_one_row<H, 128>(w, row, y + blockIdx.x * H, sums, __float2bfloat16_rn(eps));
    }
}
} // namespace
extern "C" int wf_fixed_norm(const void *x, const void *w, void *y, int batch, float eps,
                             int trigger, int stage, cudaStream_t s) {
#define NORM(T, S)                                                                                 \
    fixed_norm<T, S><<<batch, 128, 0, s>>>((const BF *)x, (const BF *)w, (BF *)y, eps,batch)
    if(stage==2) {
        int stored=batch==1 ? 1 : 8;
        if(trigger) fixed_norm<true,true,true><<<stored,128,0,s>>>((const BF*)x,(const BF*)w,(BF*)y,eps,batch);
        else fixed_norm<false,true,true><<<stored,128,0,s>>>((const BF*)x,(const BF*)w,(BF*)y,eps,batch);
        return cudaGetLastError();
    }
    if (trigger) {
        if (stage) {
            NORM(true, true);
        } else {
            NORM(true, false);
        }
    } else {
        if (stage) {
            NORM(false, true);
        } else {
            NORM(false, false);
        }
    }
#undef NORM
    return cudaGetLastError();
}

extern "C" int wf_fixed_gate(const uint4* packets,packed::View w,const unsigned* x,BF* y,int batch,int warps,
                             int depth,int pdl,int b_layout,cudaStream_t s) {
    cudaLaunchAttribute attr{};
    attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed=1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim=dim3(14336/8); cfg.blockDim=dim3(warps*32); cfg.stream=s;
    cfg.attrs=pdl ? &attr : nullptr; cfg.numAttrs=pdl ? 1 : 0;
#define RUN(W,D) return launch_fixed_gate<W,D>(&cfg,packets,w,x,y,batch,b_layout,pdl)
#define PACK(W,D) return launch_fixed_gate<W,D,true>(&cfg,packets,w,x,y,batch,b_layout,pdl)
    if(packets) {
        if(warps==4 && depth==4) {PACK(4,4);}
        if(warps==4 && depth==8) {PACK(4,8);}
        if(warps==8 && depth==4) {PACK(8,4);}
        if(warps==8 && depth==8) {PACK(8,8);}
        return cudaErrorInvalidValue;
    }
#undef PACK
#define DEPTH(W) switch(depth) { case 1: RUN(W,1); case 2: RUN(W,2); case 4: RUN(W,4); case 8: RUN(W,8); default: return cudaErrorInvalidValue; }
    switch(warps) { case 2: DEPTH(2); case 4: DEPTH(4); case 8: DEPTH(8); default: return cudaErrorInvalidValue; }
#undef DEPTH
#undef RUN
}

__global__ void argmax_finish(const unsigned long long *partials, int64_t *tokens, int tiles) {
    __shared__ unsigned long long scratch[8];
    unsigned long long best = 0;
    for (int i=threadIdx.x; i<tiles; i+=blockDim.x)
        best=max(best,partials[blockIdx.x*tiles+i]);
    best=reduce_max(best,scratch);
    if (!threadIdx.x) tokens[blockIdx.x]=0xffffffffu-static_cast<unsigned>(best);
}

extern "C" int wf_argmax(const BF *logits, unsigned long long *partials, int64_t *tokens,
                          int width, int batch, int chunk, cudaStream_t stream) {
    if (width<=0 || batch<=0 || chunk<256 || chunk>32768) return cudaErrorInvalidValue;
    int tiles=(width+chunk-1)/chunk;
    argmax_tiles<<<dim3(tiles,batch),256,0,stream>>>(logits,partials,width,chunk);
    auto err=cudaGetLastError();
    if (err!=cudaSuccess) return err;
    argmax_finish<<<batch,256,0,stream>>>(partials,tokens,tiles);
    return cudaGetLastError();
}
