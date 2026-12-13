// Each warp owns the complete 128-value scale group. Its thirty-two
// FP8x4 words stay distributed across lanes until an MMA requests them.
// The absmax is nonnegative. Its bit patterns have integer order.
template <bool Gated = false> D unsigned rebuild_group(const B *ptr, float &sc) {
    uint2 x = *reinterpret_cast<const uint2 *>(ptr);
    uint2 y{};
    if constexpr (!Gated)
        y = *reinterpret_cast<const uint2 *>(ptr + 512);
    float v[4], mx = 1.e-10f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float a = float(reinterpret_cast<B *>(&x)[i]);
        float b0 = float(reinterpret_cast<B *>(&y)[i]);
        v[i] = Gated ? a : b(b(silu(a)) * b0);
        mx = fmaxf(mx, fabsf(v[i]));
    }
    mx = __int_as_float(__reduce_max_sync(~0u, __float_as_int(mx)));
    sc = mx * (1.f / 448.f);
    unsigned word = 0;
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
        float2 t = make_float2(v[i] / sc, v[i + 1] / sc);
        word |= U(__nv_cvt_float2_to_fp8x2(t, __NV_SATFINITE, __NV_E4M3)) << (i * 8);
    }
    return word;
}

// The requested rank alone is required to fetch a weight. A warp may
// stop as soon as that rank is known. Later ranks have no side effects.
template <int Encoding = 0, int Count = 0>
D int select_rank(const B *scores, int rank, int *published = nullptr) {
    __align__(16) U keys[8];
    if constexpr (Encoding == 2) {
        auto src = reinterpret_cast<const uint4 *>(scores) + 64;
#pragma unroll
        for (int i = 0; i < 2; i++)
            reinterpret_cast<uint4 *>(keys)[i] = src[lane * 2 + i];
    } else {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int id = 32 * j + lane;
            if constexpr (Encoding)
                keys[j] = reinterpret_cast<const U *>(scores)[256 + id];
            else
                keys[j] = rank_key(scores, id);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        U val = 0;
#pragma unroll
        for (int j = 0; j < 8; j++)
            val = max(val, keys[j]);
        U win = __reduce_max_sync(~0u, val);
        // A single traversal can publish any contiguous suffix of its
        // winners. Only lane zero writes the team's disjoint slots.
        if constexpr (Count)
            if (!lane && i > rank - Count)
                published[i] = 255 - (win & 255);
        if (i == rank)
            return 255 - (win & 255);
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (keys[j] == win)
                keys[j] = 0;
    }
    return -1;
}
template <int Route, int Encoding = 0> D int row_owner(Args a, int e) {
    if constexpr (Route == 2) {
        __shared__ int result;
        if (!warp) {
            int id = select_rank<Encoding>(a.get(9), e);
            if (!lane)
                result = id;
        }
        __syncthreads();
        return result;
    }
    if constexpr (Route == 1)
        return select_rank<Encoding>(a.get(9), e);
    return a.get<int>(4)[e];
}

// The two scale streams and input fragments can issue independently of
// the selected weight addresses. Keep the MMA and the 16-term fold fixed.
template <int G, int Way, int Mode, int K, int Route> D void issue_groups(Args a, int block) {
    constexpr int M = 16 / G;

    int e = (Way == 1) ? block % 8 : (Way == 2) ? (block % 64) / 8 : block / 64;
    int tile = (Way == 1) ? block / 8 : (Way == 2) ? (block % 8 + block / 64 * 8) : block % 64;

    int id = row_owner<Route>(a, e);
    auto W = a.get<uint4>(0) + (id * 64 + tile) * 2048;
    auto sc = a.get<float>(1) + (id * 8 + tile / 8) * 16;
    auto x = a.get<U>(2);
    auto xs = a.get<float>(3);
    uint4 data[M][4];
    U x0[M][8];
    float fx[M], fw[M];
    __shared__ float sh[16][16];
    if constexpr (Mode & 1) {
#pragma unroll
        for (int j = 0; j < M; j++) {
            int g = warp + j * G;
            fx[j] = xs[g];
#pragma unroll
            for (int r = 0; r < 8; r++)
                x0[j][r] = x[g * 32 + r * 4 + lane % 4];
        }
    }
#pragma unroll
    for (int j = 0; j < M; j++) {
        int g = warp + j * G;
#pragma unroll
        for (int r = 0; r < 4; r++) {
            int i = (g * 4 + r) * 32 + lane;
            if constexpr (K == 1)
                data[j][r] = __ldcg(W + i);
            else if constexpr (K == 2)
                data[j][r] = __ldcs(W + i);
            else
                data[j][r] = W[i];
        }
        if constexpr (Mode & 2)
            fw[j] = sc[g];
    }
#pragma unroll
    for (int j = 0; j < M; j++) {
        int g = warp + j * G;
        WarpDot dot;
#pragma unroll
        for (int r = 0; r < 4; r++) {
            uint4 w = data[j][r];
            U x1 = Mode & 1 ? x0[j][2 * r] : x[g * 32 + r * 8 + lane % 4],
              x2 = Mode & 1 ? x0[j][2 * r + 1] : x[g * 32 + r * 8 + 4 + lane % 4];
            dot.step(w, x1, x2);
        }
        dot.finish((Mode & 2 ? fw[j] : sc[g]) * (Mode & 1 ? fx[j] : xs[g]), sh[g]);
    }
    __syncthreads();
    if (tid < 16) {
        float y = 0;
#pragma unroll
        for (int j = 0; j < 16; j++)
            y += sh[j][tid];
        a.get(5)[(e * 64 + tile) * 16 + tid] = B(y);
    }
}

// A CTA consumes a stripe of value rows. Its four independent input
// jobs can occupy any consecutive warp range. Copies read only the three
// older ring slots. Exactly one CTA commits each current history vector.
// Acquire before triggering the next grid, which can also read the raw input.
struct NoMove {
    D void operator()(int) const {}
};
// Finish may leave the edge global (0), keep it in this CTA (1),
// elect the last writer of a tile (2), or gather using DSM (3).
template <int W, int N, bool Ahead, int Offset, int Finish = 0, int Owner = 0, bool Early = false,
          class Move = NoMove>
D void restate(Args a, Args d, Move move = {}, Args next = {}, unsigned *slots = nullptr) {
    constexpr int Rows = W * N, groups = 128 / Rows;
    int h = blockIdx.x / groups;
    int i = blockIdx.x * Rows;
    int p = *a.get<int>(3);
    auto ring = a.get(2);
    float4 state[N];
    if (warp < W) {
#pragma unroll
        for (int j = 0; j < N; j++)
            state[j] = d.get<float4>(0)[(i + j * W + warp) * 32 + lane];
    }
    move(1);
    int w = warp - Offset;
    int l = (w == 0 ? h / 2 : w == 1 ? h / 2 + 16 : 32 + h);
    int b0 = l * 128 + 4 * lane;
    float r[4] = {};
    uint4 coeff[2];
    uint2 u[3];
    float alpha, shift;
    if (w >= 0 && w < 3) {
#pragma unroll
        for (int t = 0; t < 3; t++)
            u[t] = *reinterpret_cast<uint2 *>(ring + ((p + t + 1) & 3) * 8192 + b0);
#pragma unroll
        for (int j = 0; j < 2; j++)
            coeff[j] = load(a.get(1) + 4 * b0 + 8 * j);
        if constexpr (Ahead) {
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int t = 0; t < 3; t++)
                    r[j] += float(reinterpret_cast<B *>(&u[t])[j]) *
                            float(reinterpret_cast<B *>(coeff)[j * 4 + t]);
        }
    }
    if (w == 3) {
        alpha = float(a.get(6)[h]);
        shift = float(a.get(7)[h]);
    }
    __shared__ __align__(16) float buf[386];
    wait_in(a);
    if constexpr (Finish)
        start(next);
    else
        start(d);
    float weights[4], gates[4];
    auto prepare = [&]() {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int pos = lane + 32 * j;
            weights[j] = float(next.get(1)[pos]);
            gates[j] = sig(float(next.get(2)[8192 + h * 128 + pos]));
        }
    };
    if constexpr (Finish && Early)
        if (warp == Owner)
            prepare();
    move(2);
    if (w >= 0 && w < 3) {
        uint2 z = *reinterpret_cast<uint2 *>(a.get(0) + b0);
        if (!(blockIdx.x % (w == 2 ? groups : 2 * groups)))
            *reinterpret_cast<uint2 *>(ring + (p & 3) * 8192 + b0) = z;
        float n = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if constexpr (!Ahead) {
#pragma unroll
                for (int t = 0; t < 3; t++)
                    r[j] += float(reinterpret_cast<B *>(&u[t])[j]) *
                            float(reinterpret_cast<B *>(coeff)[j * 4 + t]);
            }
            r[j] += float(reinterpret_cast<B *>(&z)[j]) * float(reinterpret_cast<B *>(coeff)[j * 4 + 3]);
            r[j] = b(silu(b(r[j])));
            n += sq(r[j]);
        }
        float scale = w < 2 ? rsqrtf(sum(n) + 1.e-6f) * (w ? 1.f : .08838834765f) : 1.f;
#pragma unroll
        for (int j = 0; j < 4; j++)
            buf[w * 128 + 4 * lane + j] = r[j] * scale;
    }
    if (w == 3 && lane == 0) {
        float x = float(a.get(0)[12288 + h]) + shift;
        float sp = x > 20 ? x : log1pf(__expf(x));
        buf[384] = __expf(-__expf(alpha) * sp);
        buf[385] = b(sig(float(a.get(0)[12320 + h])));
    }
    move(3);
    __syncthreads();
    if (warp >= W)
        return;
    __shared__ float tile[Rows];
    auto q = reinterpret_cast<float4 *>(buf)[lane];
    auto k = reinterpret_cast<float4 *>(buf)[32 + lane];
    float g = buf[384], beta = buf[385];
#pragma unroll
    for (int j = 0; j < N; j++) {
        int r0 = i + j * W + warp;
        float4 t = state[j];
        t.x *= g;
        t.y *= g;
        t.z *= g;
        t.w *= g;
        float dv = (buf[256 + r0 % 128] - sum(t.x * k.x + t.y * k.y + t.z * k.z + t.w * k.w)) * beta;
        t.x += k.x * dv;
        t.y += k.y * dv;
        t.z += k.z * dv;
        t.w += k.w * dv;
        d.get<float4>(0)[r0 * 32 + lane] = t;
        float value = sum(t.x * q.x + t.y * q.y + t.z * q.z + t.w * q.w);
        if (!lane) {
            if constexpr (Finish == 1 || Finish == 3)
                tile[j * W + warp] = b(value);
            else
                d.get(3)[r0] = B(value);
        }
    }
    if constexpr (Finish) {
        static_assert(Offset + 4 <= W && Owner < W);
        static_assert(Finish != 1 || groups == 1);
        bool owner = warp == Owner;
        if constexpr (Finish == 2) {
            // Only the last CTA continues. No peer waits for an unscheduled CTA.
            if (!publish_tile(slots + h, groups))
                return;
        } else if constexpr (Finish == 3) {
            cooperative_groups::this_cluster().sync();
            owner &= blockIdx.x % groups == 0;
        } else
            __syncthreads();

        float v[4];
        if (owner) {
            if constexpr (!Early)
                prepare();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int pos = lane + 32 * j;
                if constexpr (Finish == 2)
                    v[j] = float(next.get(0)[h * 128 + pos]);
                else if constexpr (Finish == 3)
                    v[j] = *cooperative_groups::this_cluster().map_shared_rank(tile + pos % Rows,
                                                                              pos / Rows);
                else
                    v[j] = tile[pos];
            }
        }
        // Every remote source must remain alive through the last DSM read.
        if constexpr (Finish == 3)
            cooperative_groups::this_cluster().sync();
        if (!owner)
            return;
        float norm = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            norm += sq(v[j]);
        float inv = rsqrtf(sum(norm) / 128 + 1.e-6f);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            next.get(3)[h * 128 + lane + 32 * j] = B(b(b(inv * v[j]) * weights[j]) * gates[j]);
    }
}

// Collapse high bits of each logical reduction into local work and use
// the freed lanes for other rows. Keep the original XOR tree and rounding.
template <int W, int V, int Stage, int Scope = 0, bool Transpose = false, int Send = 0>
D void squeeze(Args a) {
    announce<Send, 0>(a);
    constexpr int Group = 32 / V, Team = 4 / V;
    constexpr int Span = Scope ? Scope : W;
    static_assert(Span % Team == 0 && W % Span == 0 && W / Span <= 16);
    int i = (blockIdx.x * W + warp) / Team;
    int h = Transpose ? warp % Team + (lane / Group) * Team : (warp % Team) * V + lane / Group;
    int l = lane % Group;
    int row = i + 2048 * h;
    auto w = a.get(0) + row * 256 + l * 8;
    uint4 data[V];
#pragma unroll
    for (int k = 0; k < V; k++) {
        data[k] = load(w + k * Group * 8);
    }
    announce<Send, 1>(a);
    float b0;
    wait_in(a);
    announce<Send, 2>(a);
    if constexpr (Stage)
        b0 = float(a.get(2)[row]);
    float x[V];
#pragma unroll
    for (int j = 0; j < V; j++)
        x[j] = dot8(data[j], load(a.get(1) + l * 8 + j * Group * 8));
#pragma unroll
    for (int d = V / 2; d; d /= 2)
#pragma unroll
        for (int j = 0; j < d; j++)
            x[j] += x[j + d];
    announce<Send, 3>(a);
    float r = x[0];
#pragma unroll
    for (int d = Group / 2; d; d /= 2)
        r += __shfl_xor_sync(~0u, r, d);
    if constexpr (!Stage)
        b0 = float(a.get(2)[row]);
    float y = b(b0 * b(sig(b(r))));
    announce<Send, 4>(a);
    __shared__ float p[128];
    if constexpr (Team == 1) {
        float t = 0;
#pragma unroll
        for (int k = 0; k < 4; k++)
            t += __shfl_sync(~0u, y, k * Group);
        if (!lane)
            a.get(3)[i] = B(t * .25f);
    } else {
        if (!l)
            p[warp * V + lane / Group] = y;
        // Each contiguous subgroup publishes its own ordered fold.
        // No CTA-wide barrier occupies slot zero on this path.
        if constexpr (Scope)
            asm volatile("bar.sync %0, %1;" ::"r"(warp / Span), "n"(Span * 32) : "memory");
        else
            __syncthreads();
        int local = tid % (Span * 32);
        if (local < Span / Team) {
            int row = (warp / Span) * (Span / Team) + local;
            float out = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int slot = Transpose ? (j % Team) * V + j / Team : j;
                out += p[row * 4 + slot];
            }
            a.get(3)[blockIdx.x * (W / Team) + row] = B(out * .25f);
        }
    }
}

// One or several independent output tiles per 16-warp K reduction.
// Activation lanes can issue alongside the rank reduction. Two separated
// tiles place both inputs of the pointwise operation in one warp.
template <int Count, int Dist, int Phase, int Lane, int Index, int Layout, int Route, int Read = 0>
D void column_tiles(Args a, int block) {
    static_assert(Count == 1 || Count == 2 || Count == 4);
    static_assert(!Phase || (Count == 2 && !Layout));
    int tile = (Dist == 0 ? block / 8 : block % (64 / Count));
    int e = Dist == 0 ? block % 8 : block / (64 / Count);
    if (Dist == 2)
        e = 7 - e;
    __shared__ int id;
    unsigned act[8];
    float xs;
    if (Route == 2 && !warp) {
        int owner = select_rank<Index>(a.get(9), e);
        if (!lane)
            id = owner;
    }
    if constexpr (Lane == 1) {
        act[0] = a.get<unsigned>(2)[32 * warp + lane];
    } else {
#pragma unroll
        for (int j = 0; j < 8; j++)
            act[j] = a.get<unsigned>(2)[32 * warp + 4 * j + lane % 4];
    }
    xs = a.get<float>(3)[warp];
    int target;
    if constexpr (Route == 2) {
        __syncthreads();
        target = id;
    } else
        target = row_owner<Route, Index>(a, e);
    uint4 w[Count][4];
    float scales[Count];
    __shared__ float acc[Count][16][16];
#pragma unroll
    for (int k = 0; k < Count; k++) {
        int t = Layout == 0 ? tile + k * (64 / Count) : tile * Count + k;
        auto W = a.get<uint4>(0) + (target * 64 + t) * 2048 + warp * 128 + lane;
        scales[k] = a.get<float>(1)[(target * 8 + t / 8) * 16 + warp];
#pragma unroll
        for (int l = 0; l < 4; l++)
            w[k][l] = weight_packet<Read>(W + l * 32);
    }
    WarpDot d[Count];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        unsigned x = Lane == 1 ? __shfl_sync(~0u, act[0], 8 * i + lane % 4) : act[2 * i];
        unsigned y = Lane == 1 ? __shfl_sync(~0u, act[0], 8 * i + 4 + lane % 4) : act[2 * i + 1];
#pragma unroll
        for (int k = 0; k < Count; k++)
            d[k].step(w[k][i], x, y);
    }
#pragma unroll
    for (int k = 0; k < Count; k++)
        d[k].finish(xs * scales[k], acc[k][warp]);
    __syncthreads();
    if (tid < Count * 16) {
        int k = tid / 16, b0 = tid % 16;
        float y = 0;
#pragma unroll
        for (int j = 0; j < 16; j++)
            y += acc[k][j][b0];
        int t = Layout == 0 ? tile + k * (64 / Count) : tile * Count + k;
        if (Phase == 0)
            a.get(5)[(e * 64 + t) * 16 + b0] = B(y);
        else {
            float r = __shfl_xor_sync(~0u, b(y), 16);
            if (k == 0)
                a.get(5)[(e * 64 + t) * 16 + b0] = B(b(silu(b(y))) * r);
        }
    }
}
