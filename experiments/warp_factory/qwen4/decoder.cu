// Batch-one SM90 actions. Each kernel receives one immutable argument packet.
// Operand pointer order, launch shape and PDL edges come from the compiler.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
using B = __nv_bfloat16;
using U = unsigned;
using L = int64_t;
struct Args {
    void *p[12];
    int n, k, s, flags;
    template <class T = B> __device__ T *get(int i) const { return static_cast<T *>(p[i]); }
};
#define KERNEL(name) __global__ void name(Args a)
#define D __device__ __forceinline__
#define tid int(threadIdx.x)
#define lane (tid % 32)
#define warp (tid / 32)
#define cta int(blockIdx.x)
#define nt int(blockDim.x)
#define idx (cta * nt + tid)
D void start(Args a) {
    if (a.flags & 2)
        cudaTriggerProgrammaticLaunchCompletion();
}
D void wait_in(Args a) {
    if (a.flags & 1)
        cudaGridDependencySynchronize();
}
D float sig(float x) {
    return 1.f / (1.f + __expf(-x));
}
D float silu(float x) {
    return x * sig(x);
}
D float sq(float x) {
    return x * x;
}
D float sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}
D float blocksum(float x) {
    __shared__ float buf[32];
    x = sum(x);
    if (!lane)
        buf[warp] = x;
    __syncthreads();
    float result = sum(lane < nt / 32 ? buf[lane] : 0.f);
    __syncthreads();
    return result;
}
D float b(float x) {
    return float(B(x));
}
D uint4 load(const B *x) {
    return *reinterpret_cast<const uint4 *>(x);
}
D float dot8(uint4 u, uint4 v) {
    auto x = reinterpret_cast<const __nv_bfloat162 *>(&u);
    auto y = reinterpret_cast<const __nv_bfloat162 *>(&v);
    float s = 0, t = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 h = __bfloat1622float2(x[j]), g = __bfloat1622float2(y[j]);
        s = fmaf(h.x, g.x, s);
        t = fmaf(h.y, g.y, t);
    }
    return s + t;
}
// Independent warp reads followed by a fixed-order partial reduction.
// The partition along K is invariant under reassignment to fewer warps.
template <int K> D float inner(const B *w, const B *x) {
    constexpr int P = K / 256;
    uint4 lhs[P], rhs[P];
#pragma unroll
    for (int i = 0; i < P; i++) {
        lhs[i] = load(w + 8 * lane + 256 * i);
        rhs[i] = load(x + 8 * lane + 256 * i);
    }
    float s = 0;
#pragma unroll
    for (int i = 0; i < P; i++)
        s += dot8(lhs[i], rhs[i]);
    return sum(s);
}
D B epilogue(int k, int row, float out, int active) {
    if (k != 8192 || !active)
        return B(out);
    float z = b(out) * .25f;
    return B(row < 256 ? silu(z) : 2.f * sig(z));
}
D void update_streams(B *h, const B *coeff, int i, float y) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
        int j = i + r * 2048;
        h[j] = B(float(h[j]) + b(y * float(coeff[256 + r])));
    }
}
template <int K> D void store_row(Args a, int row, float out) {
    if constexpr (K == 4096) {
        if (a.s == 2) {
            update_streams(a.get(3), a.get(4), row, b(out));
            return;
        }
    }
    a.get(2)[row] = epilogue(K, row, out, a.s);
}
template <int K, int S> D void project(Args a) {
    start(a);
    constexpr int parts = K == 8192 ? 8 : K == 4096 ? 2 : 1;
    constexpr int size = K / parts;
    int row = (cta * (nt / 32) + warp) / S;
    const B *weights = a.get(0) + row * K;
    if ((a.flags & 4) && !lane && row < a.n)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(weights + warp % S * (K / S)),
                     "n"(2 * K / S)
                     : "memory");
    if constexpr (K == 2048) {
        if (a.flags & 16) {
            /* next_cta */
        }
        if (a.flags & 32) {
            /* next_sm */
        }
        if ((a.flags & 8) && !lane && row >= a.n - 260 && row < a.n) {
            const B *next = a.get(3) + (row - a.n + 260) * 8192;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(next), "n"(16384) : "memory");
        }
    }
    wait_in(a);
    const B *input = a.get(1);
    if constexpr (S == 1) {
        if (row >= a.n)
            return;
        float out = 0;
#pragma unroll
        for (int i = 0; i < parts; i++)
            out += inner<size>(weights + i * size, input + i * size);
        if (!lane)
            store_row<K>(a, row, out);
    } else {
        __shared__ float partial[32 * parts / S];
        int base = (warp / S) * parts;
#pragma unroll
        for (int p = 0; p < parts; p += S) {
            int i = p + warp % S;
            float x = row < a.n ? inner<size>(weights + i * size, input + i * size) : 0;
            if (!lane)
                partial[base + i] = x;
        }
        __syncthreads();
        if (row < a.n && !lane && warp % S == 0) {
            float out = 0;
#pragma unroll
            for (int i = 0; i < parts; i++)
                out += partial[base + i];
            store_row<K>(a, row, out);
        }
    }
}
// Each independent warp has 32 registers of immutable state available
// before the dynamic input is ready. The two-warp form rejoins in SMEM.
template <int S> D void early_projection(Args a) {
    start(a);
    int row = (cta * (nt / 32) + warp) / S;
    uint4 data[8];
    int offset = (warp % S) * 2048 + lane * 8;
#pragma unroll
    for (int j = 0; j < 8; j++)
        if (row < a.n)
            data[j] = load(a.get(0) + row * S * 2048 + offset + 256 * j);
    wait_in(a);
    if (row >= a.n)
        return;
    float out = 0;
#pragma unroll
    for (int j = 0; j < 8; j++)
        out += dot8(data[j], load(a.get(1) + offset + 256 * j));
    out = sum(out);
    if constexpr (S == 2) {
        // All split rows are complete teams and fill the grid exactly.
        __shared__ float partial[32];
        if (!lane)
            partial[warp] = out;
        __syncthreads();
        if (warp % 2)
            return;
        out = partial[warp] + partial[warp + 1];
    }
    if (!lane)
        store_row<S * 2048>(a, row, out);
}
KERNEL(mv2048_stage) {
    early_projection<1>(a);
}
KERNEL(mv4096_stage) {
    early_projection<2>(a);
}
KERNEL(mv256) {
    project<256, 1>(a);
}
KERNEL(mv512) {
    project<512, 1>(a);
}
KERNEL(mv2048) {
    project<2048, 1>(a);
}
KERNEL(mv4096) {
    project<4096, 1>(a);
}
KERNEL(mv4096x2) {
    project<4096, 2>(a);
}
KERNEL(mv8192) {
    project<8192, 1>(a);
}
KERNEL(mv8192x4) {
    project<8192, 4>(a);
}
KERNEL(mv8192x8) {
    project<8192, 8>(a);
}

KERNEL(embed) {
    auto history = a.get<int>(0);
    int pos = *a.get<int>(1);
    int tok = history[pos + 2];
    if (idx < 8192)
        a.get(3)[idx] = a.get(2)[tok * 2048 + idx % 2048];
    if (idx < 2048) {
        int head = idx / 128;
        auto meta = a.get<L>(4);
        int prev = history[pos + 1], prev2 = prev == 248044 ? 248044 : history[pos];
        L h = (tok * meta[0]) ^ (prev * meta[1]);
        if (head >= 8)
            h ^= prev2 * meta[2];
        L id = h % meta[3 + head] + meta[19 + head];
        auto table = a.get<__nv_fp8_e4m3>(5);
        a.get(7)[idx] = B(float(table[id * 128 + idx % 128]) * float(*a.get(6)));
    }
}
KERNEL(inject) {
    int i = idx;
    a.get(0)[i] = B(float(a.get(0)[i]) + b(float(a.get(1)[i % 2048]) * float(a.get(2)[256 + i / 2048])));
}
// Fuse residual injection, when selected, into the next group normalization.
template <bool Stage> D void group_norm(Args a) {
    start(a);
    float gamma[8];
    if constexpr (Stage) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            gamma[j] = float(a.get(1)[cta * 2048 + tid + j * 256]);
        wait_in(a);
    }
    int base = cta * 2048;
    float x[8], r = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i = base + tid + j * 256;
        x[j] = float(a.get(0)[i]);
        if (a.s) {
            x[j] = b(x[j] + b(float(a.get(3)[i % 2048]) * float(a.get(4)[256 + cta])));
            a.get(0)[i] = B(x[j]);
        }
        r += x[j] * x[j];
    }
    r = rsqrtf(blocksum(r) / 2048 + 1.e-6f);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i = base + tid + j * 256;
        a.get(2)[i] = B(x[j] * r * (1.f + (Stage ? gamma[j] : float(a.get(1)[i]))));
    }
}
KERNEL(rms) {
    group_norm<false>(a);
}
KERNEL(rms_stage) {
    group_norm<true>(a);
}
KERNEL(activate) {
    start(a);
    if (idx < a.n) {
        float t = float(a.get(0)[idx]) * .25f;
        a.get(0)[idx] = B(idx < 256 ? silu(t) : 2.f * sig(t));
    }
}
KERNEL(mix) {
    start(a);
    int i = idx;
    float v = 0;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        int j = i + c * 2048;
        v += b(float(a.get(0)[j]) * b(sig(float(a.get(1)[j]))));
    }
    a.get(2)[i] = B(v * .25f);
}
// Four warps cooperate on the same low-rank reconstruction. Each warp
// owns one residual stream and the four results meet in shared memory.
KERNEL(up_mix) {
    start(a);
    int i = (cta * nt / 32 + warp) / 4, stream = warp % 4;
    int j = stream * 2048 + i;
    uint4 w = load(a.get(0) + j * 256 + lane * 8);
    wait_in(a);
    float r = sum(dot8(w, load(a.get(1) + lane * 8)));
    __shared__ float vals[32];
    if (!lane)
        vals[warp] = b(float(a.get(2)[j]) * b(sig(b(r))));
    __syncthreads();
    if (!lane && !stream) {
        float s = 0;
#pragma unroll
        for (int k = 0; k < 4; k++)
            s += vals[warp + k];
        a.get(3)[i] = B(s * .25f);
    }
}
KERNEL(ple_gate) {
    int j = cta * 2048 + tid;
    float t = 0;
#pragma unroll
    for (int l = 0; l < 8; l++, j += 256)
        t += b(float(a.get(0)[j]) * float(a.get(1)[j]));
    float v = b(b(blocksum(t)) / sqrtf(2048.f));
    float g = b(sig(v == 0 ? 0.f : copysignf(b(sqrtf(fmaxf(fabsf(v), 1e-6f))), v)));
    for (j = tid; j < 2048; j += 256)
        a.get(3)[cta * 2048 + j] = B(g * float(a.get(2)[j]));
}
KERNEL(ple_add) {
    int i = idx, p = *a.get<int>(5);
    B *history = a.get(2);
    float s = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float v = j == 3 ? float(a.get(1)[i]) : float(history[((p + 3 * (j + 1)) % 12) * 8192 + i]);
        s += v * float(a.get(3)[4 * i + j]);
    }
    history[p % 12 * 8192 + i] = a.get(1)[i];
    a.get(4)[i] = B(float(a.get(4)[i]) + b(float(a.get(0)[i]) + b(silu(b(s)))));
}

// FlashInfer GDN pretranspose: [value head,value lane,128 keys]. The
// normalized vectors and decay factors can be cached separately from state.
KERNEL(conv) {
    start(a);
    const int h = (cta * nt / 32 + warp), base = h * 128;
    int p = *a.get<int>(3);
    if (h == 64) {
        int i = lane;
        float x = float(a.get(0)[12288 + i]) + float(a.get(7)[i]);
        float sp = x > 20 ? x : log1pf(__expf(x));
        a.get<float>(5)[i] = __expf(-__expf(float(a.get(6)[i])) * sp);
        a.get<float>(5)[32 + i] = b(sig(float(a.get(0)[12320 + i])));
    }
    if (h >= 64)
        return;
    B *ring = a.get(2);
    float y[4], r = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = base + 4 * lane + j;
        float t = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float u = k == 3 ? float(a.get(0)[i]) : float(ring[((p + k + 1) & 3) * 8192 + i]);
            t += u * float(a.get(1)[4 * i + k]);
        }
        ring[(p & 3) * 8192 + i] = a.get(0)[i];
        y[j] = b(silu(b(t)));
        r += sq(y[j]);
    }
    float scale = h < 32 ? rsqrtf(sum(r) + 1e-6f) * (h < 16 ? 0.08838834765f : 1.f) : 1.f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        a.get<float>(4)[base + 4 * lane + j] = y[j] * scale;
}
KERNEL(delta) {
    start(a);
    int i = cta * (nt / 32) + warp;
    int h = i / 128;
    float4 *state = a.get<float4>(0) + i * 32 + lane;
    float4 t = *state;
    wait_in(a);
    float4 q = a.get<float4>(1)[(h / 2) * 32 + lane];
    float4 k = a.get<float4>(1)[(16 + h / 2) * 32 + lane];
    float g = a.get<float>(2)[h];
    t.x *= g;
    t.y *= g;
    t.z *= g;
    t.w *= g;
    float dv = (a.get<float>(1)[4096 + i] - sum(t.x * k.x + t.y * k.y + t.z * k.z + t.w * k.w)) *
               a.get<float>(2)[32 + h];
    t.x += k.x * dv;
    t.y += k.y * dv;
    t.z += k.z * dv;
    t.w += k.w * dv;
    *state = t;
    float r = sum(t.x * q.x + t.y * q.y + t.z * q.z + t.w * q.w);
    if (!lane)
        a.get(3)[i] = B(r);
}
KERNEL(gate_stage) {
    start(a);
    float r = 0, v[4], weight[4], gate[4];
    int base = (cta * nt / 32 + warp) * 128;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int l = lane + 32 * j;
        weight[j] = float(a.get(1)[l]);
        gate[j] = sig(float(a.get(2)[8192 + base + l]));
    }
    wait_in(a);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        v[j] = float(a.get(0)[base + lane + 32 * j]);
        r += sq(v[j]);
    }
    r = rsqrtf(sum(r) / 128 + 1.e-6f);
#pragma unroll
    for (int j = 0; j < 4; j++)
        a.get(3)[base + lane + 32 * j] = B(b(b(r * v[j]) * weight[j]) * gate[j]);
}
KERNEL(gated_norm) {
    start(a);
    float r = 0, v[4];
    int base = (cta * nt / 32 + warp) * 128;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        v[j] = float(a.get(0)[base + lane + 32 * j]);
        r += sq(v[j]);
    }
    r = rsqrtf(sum(r) / 128 + 1.e-6f);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int l = lane + 32 * j, i = base + l;
        a.get(3)[i] = B(b(b(r * v[j]) * float(a.get(1)[l])) * sig(float(a.get(2)[8192 + i])));
    }
}
// A single CTA owns one Q/K head. Only the leading 64 channels rotate.
KERNEL(rope) {
    int p = *a.get<int>(5);
    int i = cta < 16 ? cta * 512 : 8192 + (cta - 16) * 256;
    float x = float(a.get(0)[i + tid]);
    float inv = rsqrtf(blocksum(sq(x)) / 256 + 1e-6f);
    __shared__ float normed[256];
    normed[tid] = b(x * inv * (1.f + float(a.get(cta < 16 ? 1 : 2)[tid])));
    __syncthreads();
    float y = normed[tid];
    if (tid < 64) {
        auto table = a.get(6) + p * 64;
        y = b(y * float(table[tid % 32])) +
            (tid < 32 ? -1.f : 1.f) * b(normed[tid ^ 32] * float(table[32 + tid % 32]));
    }
    if (cta < 16)
        a.get(3)[cta * 256 + tid] = B(y);
    else {
        int j = (cta - 16) * 256 + tid;
        a.get(4)[p * 1024 + j] = B(y);
        a.get(4)[p * 1024 + 512 + j] = a.get(0)[8704 + j];
    }
}
// QSA cache. First four rows keep raw keys, subsequent rows store
// normalized, rotated means of completed groups. No padded input tokens.
KERNEL(pool) {
    int p = *a.get<int>(4);
    auto cache = a.get(3);
    float x = float(a.get(0)[cta * 128 + tid]);
    if (cta == 4) {
        cache[p % 4 * 128 + tid] = B(x);
        if (p % 4 != 3)
            return;
        x = b((float(cache[tid]) + float(cache[128 + tid]) + float(cache[256 + tid]) + x) * .25f);
        p -= 3;
    }
    float inv = rsqrtf(blocksum(sq(x)) / 128 + 1e-6f);
    __shared__ float y[128];
    y[tid] = b(x * inv * (1.f + float(a.get(cta == 4 ? 2 : 1)[tid])));
    __syncthreads();
    float z = y[tid];
    if (tid < 64) {
        auto table = a.get(5) + p * 64;
        z = b(z * float(table[tid % 32])) +
            (tid < 32 ? -1.f : 1.f) * b(y[tid ^ 32] * float(table[32 + tid % 32]));
    }
    // Permute only completed keys and queries, after pooling and RoPE.
    int col = a.n ? (tid & ~31) + (__brev(tid) >> 27) : tid;
    if (cta == 4)
        cache[(4 + p / 4) * 128 + col] = B(z);
    else
        a.get(6)[cta * 128 + col] = B(z);
}
KERNEL(group_scores) {
    int i = idx / 32;
    if (i >= a.n)
        return;
    float score = -INFINITY;
    if (i < (*a.get<int>(2) + 1) / 4) {
        score = 0;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            float dot = 0;
#pragma unroll
            for (int j = lane; j < 128; j += 32)
                dot += float(a.get(0)[128 * h + j]) * float(a.get(1)[(4 + i) * 128 + j]);
            if (a.s) {
#pragma unroll
                for (int d = 1; d < 32; d *= 2)
                    dot += __shfl_xor_sync(~0u, dot, d);
            } else
                dot = sum(dot);
            score += fmaxf(0.f, dot);
        }
        score *= 0.08838834765f;
    }
    if (!lane)
        a.get<float>(3)[i] = score;
}
// One CTA selects the 512 completed groups. Scores are nonnegative, so
// their unsigned FP32 bit patterns have the same rank. Select one byte
// per pass, then compact strictly greater entries before boundary ties,
// preserving physical order within each (same as unsorted CUDA topk).
template <int Items> D void compact_groups(Args a) {
    const int groups = (*a.get<int>(1) + 1) / 4;
    if (groups <= 512)
        return;
    __shared__ int hist[256];
    U values[Items];
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int i = j * 512 + tid;
        values[j] = i < groups ? __float_as_uint(a.get<float>(0)[i]) : 0;
    }
    int rank = 512;
    U prefix = 0, mask = 0;
#pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256)
            hist[tid] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Items; j++) {
            U v = values[j];
            if (j * 512 + tid < groups && (v & mask) == prefix)
                atomicAdd(hist + ((v >> shift) & 255), 1);
        }
        __syncthreads();
        int local = 0, bins[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            bins[j] = hist[255 - lane * 8 - j];
            local += bins[j];
        }
        __syncthreads();
        int cumulative = local;
#pragma unroll
        for (int k = 1; k < 32; k *= 2) {
            int up = __shfl_up_sync(~0u, cumulative, k);
            if (lane >= k)
                cumulative += up;
        }
        int remaining = rank - (cumulative - local);
        int source = __ffs(__ballot_sync(~0u, remaining > 0 && rank <= cumulative)) - 1;
        int offset = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (offset == j && remaining > bins[j]) {
                remaining -= bins[j];
                ++offset;
            }
        }
        U byte = __shfl_sync(~0u, 255 - lane * 8 - offset, source);
        rank = __shfl_sync(~0u, remaining, source);
        prefix |= byte << shift;
        mask |= 255u << shift;
    }
    int better = 0, equal = 512 - rank;
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int i = 512 * j + tid;
        U high = __ballot_sync(~0u, i < groups && values[j] > prefix);
        U tie = __ballot_sync(~0u, i < groups && values[j] == prefix);
        // Two independent 16-warp exclusive scans in one packed word.
        int count = __popc(high) + (__popc(tie) << 16);
        if (!lane)
            hist[warp] = count;
        __syncthreads();
        int scan = lane < 16 ? hist[lane] : 0;
        __syncthreads();
#pragma unroll
        for (int k = 1; k < 16; k *= 2) {
            int up = __shfl_up_sync(~0u, scan, k);
            if (lane >= k)
                scan += up;
        }
        int before = __shfl_sync(~0u, scan, warp) - count;
        U earlier = (1u << lane) - 1;
        int dst = values[j] > prefix ? better + (before & 65535) + __popc(high & earlier)
                                     : equal + (before >> 16) + __popc(tie & earlier);
        if (i < groups && values[j] >= prefix && dst < 512)
            a.get<int>(2)[dst] = i;
        int total = __shfl_sync(~0u, scan, 15);
        better += total & 65535;
        equal += total >> 16;
    }
}
KERNEL(compact2) {
    compact_groups<2>(a);
}
KERNEL(compact4) {
    compact_groups<4>(a);
}
KERNEL(compact8) {
    compact_groups<8>(a);
}
KERNEL(compact16) {
    compact_groups<16>(a);
}

D int key_at(Args a, int i, int length) {
    if (length <= 2051)
        return i;
    return i < 2048 ? a.get<int>(6)[i / 4] * 4 + i % 4 : length / 4 * 4 + i - 2048;
}
KERNEL(scan) {
    int h = cta % 16;
    int p = *a.get<int>(3) + 1;
    int n = p <= 2051 ? p : 2048 + p % 4;
    int lo = (cta / 16) * n / a.s, hi = (cta / 16 + 1) * n / a.s;
    __shared__ float score[2052];
    __shared__ float maxima[32];
    uint4 q = load(a.get(0) + h * 256 + lane * 8);
    float mx = -INFINITY;
    for (int i = lo + warp; i < hi; i += nt / 32) {
        int t = key_at(a, i, p);
        float s = sum(dot8(q, load(a.get(1) + 1024 * t + h / 8 * 256 + lane * 8))) * 0.0625f;
        s = b(s);
        if (!lane)
            score[i - lo] = s;
        mx = fmaxf(mx, s);
    }
    if (!lane)
        maxima[warp] = mx;
    __syncthreads();
    mx = lane < nt / 32 ? maxima[lane] : -INFINITY;
#pragma unroll
    for (int i = 16; i; i >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, i));
    float l = 0;
    for (int i = tid; i < hi - lo; i += nt) {
        float v = __expf(score[i] - mx);
        score[i] = v;
        l += v;
    }
    l = blocksum(l);
    if (a.s == 1) {
        for (int i = tid; i < hi - lo; i += nt)
            score[i] = b(score[i] / l);
        __syncthreads();
    }
    for (int j = tid; j < 256; j += nt) {
        float out = 0;
#pragma unroll 8
        for (int i = lo; i < hi; i++) {
            int t = key_at(a, i, p);
            out += score[i - lo] * float(a.get(1)[1024 * t + 512 + h / 8 * 256 + j]);
        }
        if (a.s == 1)
            a.get(4)[h * 256 + j] = B(b(out) * b(sig(float(a.get(2)[h * 512 + 256 + j]))));
        else
            a.get<float>(5)[cta * 258 + j] = out;
    }
    if (a.s > 1 && !tid) {
        a.get<float>(5)[cta * 258 + 256] = mx;
        a.get<float>(5)[cta * 258 + 257] = l;
    }
}

// A cut after QK restores grid parallelism without changing summation order.
template <bool Pack> D void evaluate_scores(Args a) {
    int h = cta % 16, p = *a.get<int>(3) + 1, n = p <= 2051 ? p : 2048 + p % 4;
    if constexpr (Pack) {
        // Pack eight selected rows per vector while independent score
        // tiles are running. All eight query heads reuse each vector.
        if (cta >= a.n) {
            int i = (cta - a.n) * nt + tid, t = i / 512 * 8;
            if (t >= n)
                return;
            uint4 packet{};
            auto v = reinterpret_cast<B *>(&packet);
#pragma unroll
            for (int j = 0; j < 8; j++)
                if (t + j < n)
                    v[j] = a.get(1)[key_at(a, t + j, p) * 1024 + 512 + i % 512];
            a.get<uint4>(7)[i] = packet;
            return;
        }
    }
    uint4 q = load(a.get(0) + h * 256 + lane * 8);
    for (int i = cta / 16 * (nt / 32) + warp; i < n; i += (a.n / 16) * (nt / 32)) {
        int t = key_at(a, i, p);
        float s = sum(dot8(q, load(a.get(1) + 1024 * t + h / 8 * 256 + lane * 8))) * .0625f;
        if (!lane)
            a.get<float>(5)[h * 2052 + i] = b(s);
    }
}
KERNEL(scores) {
    evaluate_scores<false>(a);
}
KERNEL(scores_pack) {
    evaluate_scores<true>(a);
}
KERNEL(packed_values) {
    int h = idx / 256, j = idx % 256, p = *a.get<int>(3) + 1, n = p <= 2051 ? p : 2048 + p % 4;
    const float *score = a.get<float>(5) + h * 2052;
    const uint4 *values = a.get<uint4>(7) + h / 8 * 256 + j;
    float out = 0;
    int i = 0;
    for (; i + 31 < n; i += 32) {
        uint4 v[4];
        float4 s[8];
#pragma unroll
        for (int k = 0; k < 4; ++k)
            v[k] = values[(i / 8 + k) * 512];
#pragma unroll
        for (int k = 0; k < 8; ++k)
            s[k] = reinterpret_cast<const float4 *>(score + i)[k];
#pragma unroll
        for (int k = 0; k < 32; k++)
            out += reinterpret_cast<float *>(s)[k] * float(reinterpret_cast<B *>(v)[k]);
    }
    for (; i < n; i++)
        out += score[i] * float(reinterpret_cast<const B *>(values + i / 8 * 512)[i % 8]);
    a.get(4)[idx] = B(b(out) * b(sig(float(a.get(2)[h * 512 + 256 + j]))));
}
// The rounded softmax weights occupy a disjoint BF16 slice of partial.
// Each lane owns one output channel. Vector loads expose independent
// work without splitting the FP32 accumulator across threads.
constexpr int stride = 2176;
D B *probabilities(Args a, int h) {
    return a.get<B>(5) + 2 * 16 * 2052 + h * stride;
}
template <int Width> D void value_window(Args a) {
    int h = idx / 256, j = idx % 256, p = *a.get<int>(3) + 1, n = p <= 2051 ? p : 2048 + p % 4;
    auto score = reinterpret_cast<const uint4 *>(probabilities(a, h));
    auto values = a.get<uint4>(7) + h / 8 * 256 + j;
    float out = 0;
    for (int i = 0; i < n; i += Width) {
        uint4 v[Width / 8], s[Width / 8];
#pragma unroll
        for (int k = 0; k < Width / 8; k++)
            v[k] = (i + 8 * k < n) ? values[(i / 8 + k) * 512] : uint4{};
        if (i == 0)
            wait_in(a);
#pragma unroll
        for (int k = 0; k < Width / 8; k++)
            s[k] = score[i / 8 + k];
#pragma unroll
        for (int k = 0; k < Width; k++)
            out += float(reinterpret_cast<B *>(s)[k]) * float(reinterpret_cast<B *>(v)[k]);
    }
    a.get(4)[idx] = B(b(out) * b(sig(float(a.get(2)[h * 512 + 256 + j]))));
}
KERNEL(window32) {
    value_window<32>(a);
}
KERNEL(window64) {
    value_window<64>(a);
}
KERNEL(window128) {
    value_window<128>(a);
}

KERNEL(softmax) {
    start(a);
    int h = cta, p = *a.get<int>(3) + 1, n = p <= 2051 ? p : 2048 + p % 4;
    float *score = a.get<float>(5) + h * 2052;
    float mx = -INFINITY;
    for (int i = tid; i < n; i += nt)
        mx = fmaxf(mx, score[i]);
    for (int i = 16; i; i >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, i));
    __shared__ float maxima[32];
    if (!lane)
        maxima[warp] = mx;
    __syncthreads();
    mx = lane < nt / 32 ? maxima[lane] : -INFINITY;
    for (int i = 16; i; i >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, i));
    float l = 0;
    for (int i = tid; i < n; i += nt) {
        float x = __expf(score[i] - mx);
        score[i] = x;
        l += x;
    }
    l = blocksum(l);
    if (a.s) {
        int padded = ((n + a.s - 1) / a.s) * a.s;
        for (int i = tid; i < padded; i += nt)
            probabilities(a, h)[i] = i < n ? B(score[i] / l) : B(0.f);
    } else {
        for (int i = tid; i < n; i += nt)
            score[i] = b(score[i] / l);
    }
}
// Issue independent loads in groups. The sparse path obtains all group
// IDs before the KV loads. Both leave the serial FP32 reduction intact.
template <bool Indexed> D void batched_values(Args a) {
    int h = idx / 256, j = idx % 256, p = *a.get<int>(3) + 1;
    int n = p <= 2051 ? p : 2048 + p % 4;
    const float *score = a.get<float>(5) + h * 2052;
    const B *value = a.get(1) + 512 + (h / 8) * 256 + j;
    float out = 0;
    int i = 0;
    for (; i + 63 < n; i += 64) {
        float v[64], s[64];
        int ids[16];
        if constexpr (Indexed) {
#pragma unroll
            for (int k = 0; k < 16; k++)
                ids[k] = p <= 2051 ? i / 4 + k : a.get<int>(6)[i / 4 + k];
        }
#pragma unroll
        for (int k = 0; k < 64; k++) {
            int at = Indexed ? ids[k / 4] * 4 + k % 4 : i + k;
            v[k] = float(value[at * 1024]);
            s[k] = score[i + k];
        }
#pragma unroll
        for (int k = 0; k < 64; k++)
            out += v[k] * s[k];
    }
    for (; i < n; i++)
        out += float(value[key_at(a, i, p) * 1024]) * score[i];
    a.get(4)[idx] = B(b(out) * b(sig(float(a.get(2)[h * 512 + 256 + j]))));
}
KERNEL(dense_values) {
    batched_values<false>(a);
}
KERNEL(index_values) {
    batched_values<true>(a);
}
KERNEL(values) {
    int h = idx / 256, j = idx % 256, p = *a.get<int>(3) + 1, n = p <= 2051 ? p : 2048 + p % 4;
    const float *score = a.get<float>(5) + h * 2052;
    float out = 0;
#pragma unroll 16
    for (int i = 0; i < n; i++) {
        int t = key_at(a, i, p);
        out += score[i] * float(a.get(1)[t * 1024 + 512 + (h / 8) * 256 + j]);
    }
    a.get(4)[idx] = B(b(out) * b(sig(float(a.get(2)[h * 512 + 256 + j]))));
}
KERNEL(fold) {
    int h = cta;
    float m = -INFINITY, l = 0, out = 0;
    for (int i = 0; i < a.s; ++i) {
        float *v = a.get<float>(0) + (16 * i + h) * 258;
        if (!v[257])
            continue;
        float mx = fmaxf(m, v[256]), r = __expf(m - mx), w = __expf(v[256] - mx);
        l = l * r + w * v[257];
        out = out * r + w * v[tid];
        m = mx;
    }
    a.get(2)[h * 256 + tid] = B(b(out / l) * b(sig(float(a.get(1)[h * 512 + 256 + tid]))));
}

// Block dynamic activation quantization. Each lane produces four E4M3 bytes.
D void quant_impl(Args a, int g) {
    if (g >= a.n)
        return;
    float v[4], mx = 1.e-10f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = g * 128 + lane * 4 + j;
        if (a.s)
            i = i / 512 * 1024 + i % 512;
        float x = float(a.get(0)[i]);
        v[j] = a.s ? b(b(silu(x)) * float(a.get(0)[i + 512])) : x;
        mx = fmaxf(mx, fabsf(v[j]));
    }
    for (int i = 16; i; i >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, i));
    float sc = mx * (1.f / 448.f);
    if (!lane)
        a.get<float>(2)[g] = sc;
    U word = 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
        word |= U(__nv_cvt_float_to_fp8(v[j] / sc, __NV_SATFINITE, __NV_E4M3)) << (8 * j);
    a.get<U>(1)[32 * g + lane] = word;
}
KERNEL(quant) {
    start(a);
    quant_impl(a, cta * (nt / 32) + warp);
}
// One warp owns the nonzero column of a 16x128 by 128x8 tile. Keep
// fragment issue independent of the MMA, fold width and destination scope.
struct WarpDot {
    float u = 0, v = 0, z = 0, t = 0;
    D void step(uint4 w, U lo, U hi) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(u), "+f"(v), "+f"(z), "+f"(t)
                     : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(lo), "r"(hi));
    }
    D void finish(float f, float *partial) {
        if (!(lane % 4)) {
            partial[lane / 4] = u * f;
            partial[lane / 4 + 8] = z * f;
        }
    }
};

template <bool Early>
D void packet_mma(const uint4 *weights, const uint4 *prefetched, const U *in, const float *scale,
                  const float *xs, int g, float *partial) {
    WarpDot sum;
#pragma unroll
    for (int r = 0; r < 4; r++) {
        uint4 w = Early ? prefetched[r] : weights[(g * 4 + r) * 32 + lane];
        auto x = in + 32 * g + 8 * r + lane % 4;
        sum.step(w, x[0], x[4]);
    }
    sum.finish(scale[g] * xs[g], partial);
}
// One 16x128 weight block per warp. Rows are packed offline as uint4
// operands in PTX m16n8k32 register order. The live column is replicated.
template <int G, int S, bool Early = false> D void routed(Args a) {
    start(a);
    constexpr int R = G == 16 ? 1024 : 2048;
    // Independent BF16 and E4M3 tiles can be interleaved on a common grid.
    int block = cta;
    if constexpr (G == 16) {
        if (a.flags & 8) {
            constexpr int period = 1 + (512 * S) / 2048;
            if (cta % period == 0) {
                int i = (cta / period) * S + warp;
                float z = inner<512>(a.get(6) + i * 512, a.get(7));
                if (!lane)
                    a.get(8)[i] = B(z);
                return;
            }
            block = cta - 1 - cta / period;
        }
    }
    int batch = block / (R / 16), tile = block % (R / 16);
    int expert = a.get<int>(4)[batch];
    auto weights = a.get<uint4>(0) + (expert * (R / 16) + tile) * G * 128;
    auto scale = a.get<float>(1) + (expert * (R / 128) + tile / 8) * G;
    auto in = a.get<U>(2) + (G == 16 ? 0 : batch * G * 32);
    auto xs = a.get<float>(3) + (G == 16 ? 0 : batch * G);
    __shared__ float partial[G][16];
    if (a.flags & 4) {
        if (!tid)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(weights), "n"(G * 2048)
                         : "memory");
    }
    uint4 prefetched[G / S][4];
    if constexpr (Early) {
#pragma unroll
        for (int g = warp; g < G; g += S) {
#pragma unroll
            for (int r = 0; r < 4; r++)
                prefetched[g / S][r] = weights[(g * 4 + r) * 32 + lane];
        }
    }
    wait_in(a);
#pragma unroll
    for (int g = warp; g < G; g += S) {
        packet_mma<Early>(weights, prefetched[g / S], in, scale, xs, g, partial[g]);
    }
    __syncthreads();
    if (tid < 16) {
        float y = 0;
#pragma unroll
        for (int g = 0; g < G; g++)
            y += partial[g][tid];
        a.get(5)[batch * R + tile * 16 + tid] = B(y);
    }
}
KERNEL(gu2) {
    routed<16, 2>(a);
}
KERNEL(gu4) {
    routed<16, 4>(a);
}
KERNEL(gu8) {
    routed<16, 8>(a);
}
KERNEL(gu16) {
    routed<16, 16>(a);
}
KERNEL(early_dn1) {
    routed<4, 1, true>(a);
}
KERNEL(early_dn2) {
    routed<4, 2, true>(a);
}
KERNEL(early_dn4) {
    routed<4, 4, true>(a);
}
KERNEL(dn1) {
    routed<4, 1>(a);
}
KERNEL(dn2) {
    routed<4, 2>(a);
}
KERNEL(dn4) {
    routed<4, 4>(a);
}
D void route_impl(Args a) {
    __shared__ float top[8];
    float v[8], den = 0;
#pragma unroll
    for (int j = 0; j < 8; j++)
        v[j] = float(a.get(0)[32 * j + lane]);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float r = -INFINITY;
        int id = 0;
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (v[j] > r) {
                r = v[j];
                id = j;
            }
        float m = r;
        for (int j = 16; j; j >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, j));
        int chosen = __reduce_min_sync(0xffffffffu, r == m ? 32 * id + lane : 256);
        if (32 * id + lane == chosen)
            v[id] = -INFINITY;
        if (!lane) {
            a.get<int>(1)[i] = chosen;
            top[i] = m;
        }
    }
    __syncwarp();
    float p = lane < 8 ? __expf(top[lane] - top[0]) : 0;
    den = sum(p);
    if (lane < 8)
        a.get(2)[lane] = B(p / den);
    if (!lane)
        a.get(2)[8] = B(sig(float(a.get(0)[256])));
}
KERNEL(route) {
    route_impl(a);
}
KERNEL(dispatch) {
    // Independent warp actions steal the slack around the top-k selection.
    if (cta == 0) {
        if (!warp)
            route_impl(a);
    } else if (cta <= 4) {
        a.p[0] = a.p[3];
        a.p[1] = a.p[4];
        a.p[2] = a.p[5];
        a.n = 16;
        quant_impl(a, (cta - 1) * 4 + warp);
    } else {
        int i = (cta - 5) * 128 + tid;
        a.get(6)[i] = B(b(silu(float(a.get(0)[i + 257]))) * float(a.get(0)[i + 257 + 512]));
    }
}
KERNEL(shared_act) {
    a.get(1)[idx] = B(b(silu(float(a.get(0)[idx + 257]))) * float(a.get(0)[idx + 257 + 512]));
}
KERNEL(combine) {
    start(a);
    int i = idx;
    float s = 0;
#pragma unroll
    for (int j = 0; j < 8; j++)
        s += b(float(a.get(0)[j * 2048 + i]) * float(a.get(1)[j]));
    B y = B(b(s) + b(float(a.get(2)[i]) * float(a.get(1)[8])));
    if (a.s)
        update_streams(a.get(4), a.get(5), i, float(y));
    else
        a.get(3)[i] = y;
}
KERNEL(advance) {
    int p = *a.get<int>(0);
    if (p + 1 >= a.get<int>(0)[1])
        a.get<int>(1)[p + 3] = int(*a.get<L>(2));
    *a.get<int>(0) = p + 1;
}
