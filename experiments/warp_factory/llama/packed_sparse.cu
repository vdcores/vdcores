// Lossless 11-bit quartet with warp masks and individually addressed BF16 repairs.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace {
using BF = __nv_bfloat16;
constexpr unsigned bytes = 0x01010101, sign_bits = 0x80808080, magnitude = 0x03030303;
struct Common {
    uint4 low01, low23;
    uint2 mag;
    unsigned signs;
};
__device__ uint4 unpack(uint2 low, unsigned hi0, unsigned hi1) {
    return make_uint4(__byte_perm(low.x, hi0, 0x5140), __byte_perm(low.x, hi0, 0x7362),
                      __byte_perm(low.y, hi1, 0x5140), __byte_perm(low.y, hi1, 0x7362));
}
__device__ unsigned rank_of(unsigned mask) {
    unsigned lt;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt));
    return __popc(lt & mask);
}
// count emits two counts per physical 16x16 fragment; write consumes their
// exclusive scans and stores two edit slots/lane. Three or more use both original high words.
template <bool write>
__global__ void encode(const uint4 *src, unsigned *payload, uint4 *meta, unsigned short *fix,
                       uint2 *overflow, int rows, int cols, int kw, unsigned base) {
    int lane = threadIdx.x % 32;
    int packets = rows / 16 * (cols / 64);
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < packets;
         i += blockDim.x / 32 * gridDim.x) {
        int tile = i / (cols / 64), part = i % (cols / 64), warp = part % kw;
        unsigned m0 = 0, m1 = 0, signs = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int t = tile * (cols / 16) + (part / kw) * (4 * kw) + j * kw + warp;
            uint4 v = src[t * 32 + lane];
            unsigned h0 = __byte_perm(v.x, v.y, 0x7531), h1 = __byte_perm(v.z, v.w, 0x7531);
            unsigned d0 = __vsub4(h0 & ~sign_bits, base * bytes);
            unsigned d1 = __vsub4(h1 & ~sign_bits, base * bytes);
            unsigned edits = 0, count = 0;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                unsigned h = ((s < 4 ? h0 : h1) >> (8 * (s % 4))) & 127;
                unsigned predicted = base + ((h - base) & 3);
                if (h != predicted) {
                    if (count < 2)
                        edits |= ((((h ^ predicted) >> 2) << 3) | s) << (8 * count);
                    ++count;
                }
            }
            unsigned dirty = __ballot_sync(0xffffffff, count > 0);
            unsigned large = __ballot_sync(0xffffffff, count > 2);
            if constexpr (!write) {
                if (!lane)
                    meta[t] = make_uint4(dirty, large, __popc(dirty), __popc(large));
            } else {
                if (count)
                    fix[meta[t].z + rank_of(dirty)] = edits;
                if (count > 2)
                    overflow[meta[t].w + rank_of(large)] = make_uint2(h0, h1);
                unsigned *dst = payload + i * 352 + lane * 4 + (j / 2) * 128;
                dst[2 * (j % 2)] = __byte_perm(v.x, v.y, 0x6420);
                dst[2 * (j % 2) + 1] = __byte_perm(v.z, v.w, 0x6420);
                m0 |= (d0 & magnitude) << (2 * j);
                m1 |= (d1 & magnitude) << (2 * j);
                signs |= ((h0 & sign_bits) >> (7 - j)) | ((h1 & sign_bits) >> (3 - j));
            }
        }
        if constexpr (write) {
            reinterpret_cast<uint2 *>(payload + i * 352 + 256)[lane] = make_uint2(m0, m1);
            payload[i * 352 + 320 + lane] = signs;
        }
    }
}
template <bool repair>
__device__ uint4 decode(Common q, int j, uint4 meta, const unsigned short *fix,
                        const uint2 *overflow, int lane, unsigned base) {
    unsigned hi0 = (((q.mag.x >> (2 * j)) & magnitude) + base) | ((q.signs << (7 - j)) & sign_bits);
    unsigned hi1 = (((q.mag.y >> (2 * j)) & magnitude) + base) | ((q.signs << (3 - j)) & sign_bits);
    if constexpr (repair) {
        if (meta.y & (1u << lane)) {
            uint2 h = __ldcg(overflow + meta.w + rank_of(meta.y));
            hi0 = h.x;
            hi1 = h.y;
        } else if (meta.x & (1u << lane)) {
            unsigned edits = __ldcg(fix + meta.z + rank_of(meta.x));
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                unsigned edit = (edits >> (8 * e)) & 255, s = edit & 7;
                unsigned delta = (edit >> 3) << (2 + (s % 4) * 8);
                if (s < 4)
                    hi0 ^= delta;
                else
                    hi1 ^= delta;
            }
        }
    }
    uint4 low = j < 2 ? q.low01 : q.low23;
    uint2 pair = (j & 1) ? make_uint2(low.z, low.w) : make_uint2(low.x, low.y);
    return unpack(pair, hi0, hi1);
}
template <bool repair, bool b1>
__global__ void projection(const unsigned *stream, const uint4 *meta, const unsigned short *fix,
                           const uint2 *overflow, const unsigned *x, BF *out, int rows, int cols,
                           int batch, unsigned base) {
    constexpr int kw = 8, prefetch = 2;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, tile = blockIdx.x;
    int packets = cols / (64 * kw), token = lane / 4;
    const unsigned *input = x + lane % 4 + (b1 ? 0 : (token < batch ? token : 0) * (cols / 2));
    float c[4]{};
    for (int p = 0; p < packets; p += prefetch) {
        Common q[prefetch];
        uint2 b[prefetch][4];
        uint4 desc[prefetch][4];
#pragma unroll
        for (int u = 0; u < prefetch; ++u) {
            int idx = ((tile * packets + p + u) * kw + warp) * 352;
            const unsigned *s = stream + idx;
            q[u] = {__ldcg(reinterpret_cast<const uint4 *>(s) + lane),
                    __ldcg(reinterpret_cast<const uint4 *>(s + 128) + lane),
                    __ldcg(reinterpret_cast<const uint2 *>(s + 256) + lane),
                    __ldcg(s + 320 + lane)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int k = (p + u) * 4 * kw + j * kw + warp;
                b[u][j] = make_uint2(input[k * 8], input[k * 8 + 4]);
                if constexpr (repair)
                    desc[u][j] = __ldg(meta + tile * (cols / 16) + k);
            }
        }
#pragma unroll
        for (int u = 0; u < prefetch; ++u) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 a = decode<repair>(q[u], j, repair ? desc[u][j] : uint4{}, fix, overflow,
                                         lane, base * bytes);
                uint2 v = b[u][j];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(v.x), "r"(v.y));
            }
        }
    }
    __shared__ float4 sums[kw][32];
    sums[warp][lane] = make_float4(c[0], c[1], c[2], c[3]);
    __syncthreads();
    if (warp)
        return;
#pragma unroll
    for (int u = 1; u < kw; ++u) {
        float4 v = sums[u][lane];
        c[0] += v.x;
        c[1] += v.y;
        c[2] += v.z;
        c[3] += v.w;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int t = (lane % 4) * 2 + j % 2;
        if (b1 ? t == 0 : t < batch)
            out[t * rows + tile * 16 + lane / 4 + (j / 2) * 8] = __float2bfloat16_rn(c[j]);
    }
}
} // namespace
extern "C" int wf_sparse_encode(const uint4 *src, unsigned *data, uint4 *meta, unsigned short *fix,
                                uint2 *overflow, int rows, int cols, int base, cudaStream_t s) {
    if (!src || !meta || rows <= 0 || rows % 16 || cols <= 0 || cols % 1024 || base < 0 ||
        base > 124)
        return cudaErrorInvalidValue;
    if (data)
        encode<true><<<512, 256, 0, s>>>(src, data, meta, fix, overflow, rows, cols, 8, base);
    else
        encode<false><<<512, 256, 0, s>>>(src, data, meta, fix, overflow, rows, cols, 8, base);
    return cudaGetLastError();
}
extern "C" int wf_sparse_dot(const unsigned *data, const uint4 *meta, const unsigned short *fix,
                             const uint2 *big, const unsigned *x, BF *out, int rows, int cols,
                             int batch, int base, int repair, cudaStream_t s) {
    if (rows <= 0 || rows % 16 || cols <= 0 || cols % 1024 || batch < 1 || batch > 8)
        return cudaErrorInvalidValue;
#define CALL(R, B)                                                                                 \
    projection<R, B>                                                                               \
        <<<rows / 16, 256, 0, s>>>(data, meta, fix, big, x, out, rows, cols, batch, base)
    if (repair) {
        if (batch == 1)
            CALL(true, true);
        else
            CALL(true, false);
    } else {
        if (batch == 1)
            CALL(false, true);
        else
            CALL(false, false);
    }
#undef CALL
    return cudaGetLastError();
}
namespace {
__global__ void check(const uint4 *dense, const unsigned *payload, const uint4 *meta,
                      const unsigned short *fix, const uint2 *big, unsigned *mismatch, int rows,
                      int cols, unsigned base) {
    int lane = threadIdx.x % 32;
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < rows / 16 * (cols / 64);
         i += gridDim.x * (blockDim.x / 32)) {
        const unsigned *p = payload + i * 352;
        Common q = {reinterpret_cast<const uint4 *>(p)[lane],
                    reinterpret_cast<const uint4 *>(p + 128)[lane],
                    reinterpret_cast<const uint2 *>(p + 256)[lane], p[320 + lane]};
        int tile = i / (cols / 64), part = i % (cols / 64);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int t = tile * (cols / 16) + part / 8 * 32 + j * 8 + part % 8;
            uint4 a = decode<true>(q, j, meta[t], fix, big, lane, base * bytes);
            uint4 v = dense[t * 32 + lane];
            if (a.x != v.x || a.y != v.y || a.z != v.z || a.w != v.w)
                atomicAdd(mismatch, 1u);
        }
    }
}
} // namespace
extern "C" int wf_sparse_check(const uint4 *dense, const unsigned *payload, const uint4 *meta,
                               const unsigned short *fix, const uint2 *big, unsigned *mismatch,
                               int rows, int cols, int base, cudaStream_t s) {
    check<<<512, 256, 0, s>>>(dense, payload, meta, fix, big, mismatch, rows, cols, base);
    return cudaGetLastError();
}
