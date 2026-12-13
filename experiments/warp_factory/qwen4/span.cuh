// A deferred row can run on the very warp that consumes the FP8 packet.
// The existing partial-sum barrier also publishes these BF16 values.
template <int N, int W> D void branch_tail(Args a, B *sh) {
    for (int r = warp; r < 16 - N; r += 8 * W) {
        int i = blockIdx.x * 16 + N + r;
        float y = inner<512>(a.get(6) + i * 512, a.get(7));
        if (!lane)
            sh[N + r] = B(y);
    }
}

// Local ownership of successive reductions. W lanes of the K axis
// (one warp each), all eight contributors and J output tiles per CTA.
// The two folds and their BF16 rounding points retain SSA order.
template <int W, int Early, int J, bool Direct, int N = 16, int Moment = 0>
D void reduce_experts(Args a, Args out_args) {
    static_assert(8 * W * J <= 32);
    start(out_args);
    constexpr int Groups = 4 / W;
    int e = warp / W % 8;
    int t = warp % W;
    int tile = blockIdx.x * J + warp / (8 * W);
    static_assert(N == 16 || J == 1);
    __shared__ B sh[16];
    if constexpr (N < 16 && Moment == 0)
        branch_tail<N, W>(a, sh);
    int expert = a.get<int>(4)[e];
    auto w = a.get<uint4>(0) + (expert * 128 + tile) * 512;
    auto scale = a.get<float>(1) + (expert * 16 + tile / 8) * 4;
    auto x = a.get<unsigned>(2) + e * 128;
    auto xs = a.get<float>(3) + e * 4;
    __shared__ float partial[J][8][4][16];
    __shared__ B raw[J][8][16];
    uint4 data[Groups][4];
    if constexpr (Early == 1) {
        if (!lane && !t)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0],8192;" ::"l"(w) : "memory");
    }
    if constexpr (Early == 2) {
#pragma unroll
        for (int i = 0; i < Groups; i++)
#pragma unroll
            for (int k = 0; k < 4; k++)
                data[i][k] = w[((t + i * W) * 4 + k) * 32 + lane];
    }
    if constexpr (N < 16 && Moment == 1)
        branch_tail<N, W>(a, sh);
    wait_in(a);
    if constexpr (N < 16 && Moment == 2)
        branch_tail<N, W>(a, sh);

#pragma unroll
    for (int i = 0; i < Groups; i++) {
        int g = t + i * W;
        packet_mma<Early == 2>(w, data[i], x, scale, xs, g, partial[tile % J][e][g]);
    }
    __syncthreads();
    if constexpr (!Direct) {
        if (tid < J * 8 * 16) {
            int j = tid / 128, h = tid % 128 / 16, c = tid % 16;
            float y = 0;
#pragma unroll
            for (int k = 0; k < 4; k++)
                y += partial[j][h][k][c];
            raw[j][h][c] = B(y);
        }
        __syncthreads();
    }
    if (tid < J * 16) {
        int j = tid / 16, c = tid % 16;
        float v = 0;
        int id = blockIdx.x * J * 16 + tid;
#pragma unroll
        for (int h = 0; h < 8; h++) {
            float y = 0;
            if constexpr (Direct) {
#pragma unroll
                for (int k = 0; k < 4; k++)
                    y += partial[j][h][k][c];
                y = float(B(y));
            } else
                y = float(raw[j][h][c]);
            v += b(y * float(out_args.get(1)[h]));
        }
        B side = N == 16 || tid < N ? out_args.get(2)[id] : sh[tid];
        float out = b(b(v) + b(float(side) * float(out_args.get(1)[8])));
        update_streams(out_args.get(4), out_args.get(5), id, out);
    }
}

// Map a side stream to its own CTAs (-1), the same warps (0), or
// disjoint warps in the same CTA (>0). Remap tiles independently of
// assignment. A named barrier in routed() covers only W active warps.
template <int W, int Layout, int Order, int FanIn, bool Prefetch>
D void interleave_tiles(Args a, Args c, unsigned *sync) {
    static_assert(Layout <= 0 || !FanIn);
    start(c);
    int block = blockIdx.x;
    if constexpr (Layout == -1) {
        constexpr int period = 1 + W / 4;
        if (block % period == 0) {
            int i = block / period * W + warp;
            float z = inner<512>(a.get(6) + i * 512, a.get(7));
            if (!lane)
                a.get(8)[i] = B(z);
            return;
        }
        block = block - 1 - block / period;
    }
    if constexpr (Layout > 0) {
        if (warp >= W) {
#pragma unroll
            for (int r = warp - W; r < 4; r += Layout) {
                int i = block * 4 + r;
                float z = inner<512>(a.get(6) + i * 512, a.get(7));
                if (!lane)
                    a.get(8)[i] = B(z);
            }
            return;
        }
    }
    int tile = block % 64;
    if constexpr (Order == 1)
        tile = tile / 16 * 8 + tile % 8 + (tile % 16 / 8) * 32;
    if constexpr (Order == 2)
        tile = tile / 2 + tile % 2 * 32;
    int e = block / 64;
    int g = e * 4 + (tile % 32) / 8;
    a.flags = (W * 32) << 8;
    a.k = e * 64 + tile;
    if constexpr (Layout == 0) {
        if (warp < 4) {
            int i = block * 4 + warp;
            float z = inner<512>(a.get(6) + i * 512, a.get(7));
            if (!lane)
                a.get(8)[i] = B(z);
        }
    }
    routed<16, W, Prefetch>(a);
    if constexpr (FanIn == 1) {
        if (publish_tile(sync + 32 + g, 16) && !warp)
            quant_impl(c, g);
    } else if (!warp) {
        // Only the first 16 lanes of warp zero wrote this output.
        // Publish after all writers have finished. Independent warps
        // need not execute a CTA barrier.
        __syncwarp();
        unsigned last = 0;
        if (!lane) {
            Counter cnt(sync[32 + g]);
            last = cnt.fetch_add(1, cuda::memory_order_acq_rel) == 15;
            if (last)
                cnt.store(0, cuda::memory_order_release);
        }
        if (__shfl_sync(~0u, last, 0))
            quant_impl(c, g);
    }
}

// The first three ring positions are independent of the incoming value.
// Delay any further programmatic trigger until the acquire so consumers
// of the projection bypass cannot observe stale data.
template <int W, bool Early, bool Advance, bool Reverse> D void conv_packets(Args a) {
    int h = blockIdx.x * W + warp;
    if constexpr (Reverse)
        if (h < 65)
            h = (h + 64) % 65;
    int start_row = h < 64 ? h * 128 + 4 * lane : lane * 4;
    auto ring = a.get(2);
    int p = *a.get<int>(3);
    if constexpr (!Early)
        start(a);
    uint2 u[3];
    uint4 coeff[2];
    float t[4] = {};
    if (h < 64) {
#pragma unroll
        for (int k = 0; k < 3; k++)
            u[k] = *reinterpret_cast<const uint2 *>(ring + ((p + k + 1) & 3) * 8192 + start_row);
#pragma unroll
        for (int j = 0; j < 2; j++)
            coeff[j] = load(a.get(1) + 4 * start_row + 8 * j);
        if constexpr (Advance) {
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int k = 0; k < 3; k++)
                    t[j] += float(reinterpret_cast<B *>(&u[k])[j]) *
                            float(reinterpret_cast<B *>(coeff)[j * 4 + k]);
        }
    }
    if constexpr (Early) {
        wait_in(a);
        start(a);
    }
    if (h == 64) {
        float x = float(a.get(0)[12288 + lane]) + float(a.get(7)[lane]);
        float sp = x > 20 ? x : log1pf(__expf(x));
        a.get<float>(5)[lane] = __expf(-__expf(float(a.get(6)[lane])) * sp);
        a.get<float>(5)[32 + lane] = b(sig(float(a.get(0)[12320 + lane])));
    }
    if (h >= 64)
        return;
    uint2 v = *reinterpret_cast<const uint2 *>(a.get(0) + start_row);
    float y[4], s = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        if constexpr (!Advance) {
#pragma unroll
            for (int k = 0; k < 3; k++)
                t[j] +=
                    float(reinterpret_cast<B *>(&u[k])[j]) * float(reinterpret_cast<B *>(coeff)[j * 4 + k]);
        }
        t[j] += float(reinterpret_cast<B *>(&v)[j]) * float(reinterpret_cast<B *>(coeff)[j * 4 + 3]);
        y[j] = b(silu(b(t[j])));
        s += sq(y[j]);
    }
    *reinterpret_cast<uint2 *>(ring + (p & 3) * 8192 + start_row) = v;
    float scale = h < 32 ? rsqrtf(sum(s) + 1.e-6f) * (h < 16 ? 0.08838834765f : 1.f) : 1.f;
    *reinterpret_cast<float4 *>(a.get<float>(4) + start_row) =
        make_float4(y[0] * scale, y[1] * scale, y[2] * scale, y[3] * scale);
}
