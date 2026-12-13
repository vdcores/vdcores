// Immutable initial operands (0=W,1=X,2=token,3=encoded,4=metadata)
// scratch 5=xq, 6=workspace, 7=score, 8=upper, 9=survivors
// No fixed-size shortlist. See greedy.py for the roundoff bound.
#ifndef WF_EXACT_TOP_ONE
#define WF_EXACT_TOP_ONE
namespace greedy {
using Ticket = unsigned long long;
struct State {
    Ticket best;
    int sx;
    float dx, nx, ex;
    Ticket result;
    int count[8], head[8];
    bool exhaustive;
};
static_assert(sizeof(State) <= 128);
template <int Op> D float fold(float t) {
    __shared__ float sh[32];
#pragma unroll
    for (int d = 16; d; d /= 2) {
        float y = __shfl_xor_sync(0xffffffff, t, d);
        t = Op ? fmaxf(t, y) : t + y;
    }
    if (!lane)
        sh[warp] = t;
    __syncthreads();
    t = lane < blockDim.x / 32 ? sh[lane] : 0;
    __syncthreads();
#pragma unroll
    for (int d = 16; d; d /= 2) {
        float y = __shfl_xor_sync(0xffffffff, t, d);
        t = Op ? fmaxf(t, y) : t + y;
    }
    return t;
}
template <int Mode, bool Signal> D void prep(Args a) {
    if constexpr (Signal)
        cudaTriggerProgrammaticLaunchCompletion();
    auto s = a.get<State>(6);
    uint4 tile = load(a.get(1) + tid * 8);
    float big = 1.e-14f, xx = 0;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        v[i] = float(reinterpret_cast<B *>(&tile)[i]);
        // An invalid or extreme activation disables all pruning for this step.
        if (!(fabsf(v[i]) <= 0x1p32f)) {
            big = INFINITY;
            v[i] = 0;
        }
        big = fmaxf(big, fabsf(v[i]));
        xx = fmaf(v[i], v[i], xx);
    }
    float peak = fold<1>(big);
    float dx = isfinite(peak) ? peak / (Mode == 1 ? 127.f : 16000.f) : 1.0f;
    int sx = 0;
    float ex = 0;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float t = v[j * 4 + i];
            constexpr int limit = Mode == 1 ? 127 : 16000;
            int q = max(-limit, min(limit, __float2int_rn(t / dx)));
            sx += q;
            float e = fmaf(-dx, float(q), t);
            ex = fmaf(e, e, ex);
            lo |= (q & (Mode == 1 ? 255 : 127)) << (8 * i);
            hi |= ((q >> 7) & 255) << (8 * i);
        }
        int index = (tid / 32 * 2 + j) * 32 + lane;
        a.get<int>(5)[index] = lo;
        if constexpr (Mode != 1)
            a.get<int>(5)[index + 512] = hi;
    }
    float nx = sqrtf(fold<0>(xx)), err = sqrtf(fold<0>(ex));
    __shared__ int ps[8];
#pragma unroll
    for (int j = 16; j; j /= 2)
        sx += __shfl_xor_sync(~0u, sx, j);
    if (!lane)
        ps[warp] = sx;
    __syncthreads();
    if (!tid) {
        int t = 0;
#pragma unroll
        for (int i = 0; i < 8; i++)
            t += ps[i];
        *s = {};
        s->sx = t;
        s->dx = dx;
        s->nx = nx;
        s->ex = err;
        s->exhaustive = !isfinite(peak);
    }
}
// Lanes with the same reduction position read adjacent 16-byte records.
// For three-bit codes the high bit planes follow a 128-bit low part.
template <int Bits, int Mode, int Read, int R, bool Wait> D void scores(Args a) {
    int g = blockIdx.x * (blockDim.x / 32) + warp;
    uint4 tile[2 * R];
    uint2 upper[R];
#pragma unroll
    for (int j = 0; j < R; j++) {
        auto row = a.get<uint4>(3) + (g * R + j) * (Bits * 16);
        if constexpr (Bits == 4) {
            tile[2 * j] = weight_packet<Read>(row + lane);
            tile[2 * j + 1] = weight_packet<Read>(row + lane + 32);
        } else {
            tile[j] = weight_packet<Read>(row + lane);
            auto high = reinterpret_cast<uint2 *>(row + 32) + lane;
            upper[j] = Read ? __ldcs(high) : *high;
        }
    }
    // Weight reads only depend on the immutable operand.
    if constexpr (Wait)
        cudaGridDependencySynchronize();
    auto s = a.get<State>(6);
    int sx = s->sx;
    float dx = s->dx, nx = s->nx, ex = s->ex;
    int x[16], z[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
        x[i] = a.get<int>(5)[32 * i + lane];
        if constexpr (Mode != 1)
            z[i] = a.get<int>(5)[512 + 32 * i + lane];
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        int row = g * R + r;
        auto m = a.get<float4>(4)[row];
        int low = 0, high = 0;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int c;
            if constexpr (Bits == 4)
                c = (reinterpret_cast<unsigned *>(tile)[8 * r + i / 2] >> ((i % 2) * 4)) & 0xf0f0f0f;
            else {
                auto l = reinterpret_cast<unsigned *>(tile)[4 * r + i / 4] >> ((i % 4) * 2);
                auto h = reinterpret_cast<unsigned *>(upper)[2 * r + i / 8] >> (i % 8);
                c = (l & 0x03030303) | ((h & 0x01010101) << 2);
            }
            low = __dp4a(c, x[i], low);
            if constexpr (Mode != 1)
                high = __dp4a(c, z[i], high);
        }
        int dot = __reduce_add_sync(0xffffffff, low + 128 * high);
        if (!lane) {
            // The centered odd-integer dot is exact before conversion to float.
            float estimate = float(2 * dot - ((1 << Bits) - 1) * sx) * dx * m.x;
            float margin = nx * m.y + ex * m.z + 1e-10f;
            a.get<float>(7)[row] = estimate;
            a.get<float>(8)[row] = s->exhaustive ? INFINITY : b(estimate + margin);
        }
    }
}
D unsigned order(float x) {
    if (isnan(x))
        return 0xffffffffu;
    if (x == 0)
        return 0x80000000u;
    unsigned bits = __float_as_uint(x);
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}
D Ticket key(float x, unsigned row) {
    return (Ticket(order(x)) << 32) | (~row);
}
D Ticket exact(Args a, int row) {
    float y = inner<2048>(a.get(0) + row * 2048, a.get(1));
    return key(b(y), row);
}
// A representative from each strided subset supplies an attainable score.
// More seeds trade exact rows for latency in the first reduction.
D void seed(Args a) {
    int i = tid + blockIdx.x * blockDim.x;
    float y = -INFINITY;
    int row = 0;
    for (; i < a.n; i += blockDim.x * gridDim.x) {
        float v = a.get<float>(7)[i];
        if (v > y)
            y = v, row = i;
    }
    float top = fold<1>(y);
    __shared__ int win;
    int mask = __ballot_sync(~0u, y == top);
    if (!warp && !lane)
        win = a.n;
    __syncthreads();
    if (y == top && lane == __ffs(mask) - 1)
        atomicMin(&win, row);
    __syncthreads();
    if (warp == 0) {
        auto k = exact(a, min(win, a.n - 1));
        if (!lane)
            atomicMax(&a.get<State>(6)->best, k);
    }
}

// The reference is immutable for the duration of refinement. Compare ordered
// pairs so that a BF16 tie with a smaller ID always remains in contention.
D bool live(Args a, int r) {
    auto s = a.get<State>(6);
    return r < a.n && (s->exhaustive || key(a.get<float>(8)[r], r) > s->best);
}
D void publish(Args a, Ticket value) {
    auto s = a.get<State>(6);
    if (!lane && value > s->best)
        atomicMax(&s->result, value);
}

// No global staging. A warp visits the pending rows of its own interval.
template <int N> D void finish(Args a) {
    int i = (blockIdx.x * (blockDim.x / 32) + warp) * N;
    Ticket k = 0;
#pragma unroll
    for (int j = 0; j < N; j += 32) {
        int t = i + j;
        unsigned mask = __ballot_sync(~0u, lane < N && live(a, t + lane));
        while (mask) {
            int row = t + __ffs(mask) - 1;
            k = max(k, exact(a, row));
            mask &= mask - 1;
        }
    }
    publish(a, k);
}

// Share work within the CTA. Publish only a warp's mask and carry the
// ordinal through the population counts to recover the original row.
template <int W> D void local(Args a) {
    __shared__ unsigned masks[W];
    const int base = blockIdx.x * W * 32;
    unsigned bits = __ballot_sync(~0u, live(a, base + tid));
    if (!lane)
        masks[warp] = bits;
    __syncthreads();
    Ticket k = 0;
    int ordinal = warp;
    for (int j = 0; j < W; j++) {
        unsigned mask = masks[j];
        int count = __popc(mask);
        while (ordinal < count) {
            int bit = __fns(mask, 0, ordinal + 1);
            k = max(k, exact(a, base + 32 * j + bit));
            ordinal += W;
        }
        ordinal -= count;
    }
    publish(a, k);
}

// Striped queues provide dynamic placement across CTAs. The producer counts
// exactly one entry per surviving row. The next grid sees completed queues.
template <int Q> D int *queue(Args a, int q) {
    return a.get<int>(9) + q * ((a.n + 32 * Q - 1) / (32 * Q)) * 32;
}
template <int Q> D void enqueue(Args a) {
    int i = blockIdx.x * blockDim.x + tid;
    int q = (i / 32) % Q;
    bool take = live(a, i);
    unsigned mask = __ballot_sync(~0u, take);
    if (!mask)
        return;
    int first = 0;
    if (!lane)
        first = atomicAdd(a.get<State>(6)->count + q, __popc(mask));
    first = __shfl_sync(~0u, first, 0);
    if (take)
        queue<Q>(a, q)[first + __popc(mask & ((1u << lane) - 1))] = i;
}
template <int Q, int Prefix> D void dequeue(Args a) {
    auto s = a.get<State>(6);
    int workers = gridDim.x * (blockDim.x / 32) / Q;
    int w = blockIdx.x * (blockDim.x / 32) + warp;
    int q = w % Q;
    int count = s->count[q];
    Ticket k = 0;
    for (int j = 0; j < Prefix; j++) {
        int i = w / Q + j * workers;
        if (i < count)
            k = max(k, exact(a, queue<Q>(a, q)[i]));
    }
    if (count > Prefix * workers) {
        while (true) {
            int i = 0;
            if (!lane)
                i = atomicAdd(s->head + q, 1);
            i = __shfl_sync(~0u, i, 0) + Prefix * workers;
            if (i >= count)
                break;
            k = max(k, exact(a, queue<Q>(a, q)[i]));
        }
    }
    publish(a, k);
}

template <bool Advance> D void commit(Args a) {
    if (tid)
        return;
    auto s = a.get<State>(6);
    auto id = ~unsigned(max(s->best, s->result));
    *a.get<L>(2) = id;
    if constexpr (Advance) {
        int p = *a.get<int>(10);
        if (p + 1 >= a.get<int>(10)[1])
            a.get<int>(11)[p + 3] = int(id);
        *a.get<int>(10) = p + 1;
    }
}
} // namespace greedy
#endif
