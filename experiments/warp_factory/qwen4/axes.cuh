// Regroup the original sequential products and the XOR reduction separately.
// Each participating lane owns Pack adjacent original positions. Extra
// copies only publish their own stripe after computing the common scale.
template <int Pack, int Split, bool Advance> D void rms_stripe(Args a) {
    start(a);
    // Each lane owns Pack original adjacent positions, Split copies of the FP32 fold.
    constexpr int Threads = 256 / Pack;
    using T = typename std::conditional<
        Pack == 1, B,
        typename std::conditional<Pack == 2, U,
                                  typename std::conditional<Pack == 4, uint2, uint4>::type>::type>::type;
    int group = blockIdx.x / Split;
    int base = group * 2048;
    int low = blockIdx.x % Split;
    T g[8 / Split];
    if constexpr (Advance) {
#pragma unroll
        for (int j = 0; j < 8 / Split; j++)
            g[j] = reinterpret_cast<T *>(a.get(1) + base)[tid + j * Threads * Split + low * Threads];
    }
    wait_in(a);
    float x[8][Pack], r[Pack] = {};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        T y = reinterpret_cast<T *>(a.get(0) + base)[tid + j * Threads];
#pragma unroll
        for (int k = 0; k < Pack; k++) {
            x[j][k] = float(reinterpret_cast<B *>(&y)[k]);
            r[k] += x[j][k] * x[j][k];
        }
    }
    constexpr int L = 32 / Pack;
#pragma unroll
    for (int d = L / 2; d; d /= 2)
#pragma unroll
        for (int k = 0; k < Pack; k++)
            r[k] += __shfl_xor_sync(~0u, r[k], d);
#pragma unroll
    for (int d = Pack / 2; d; d /= 2)
#pragma unroll
        for (int k = 0; k < d; k++)
            r[k] += r[k + d];
    __shared__ float buf[8];
    if (Pack != 8) {
        if (tid % L == 0)
            buf[tid / L] = r[0];
        __syncthreads();
    }
    float v;
    if constexpr (Pack == 8) {
        v = r[0];
#pragma unroll
        for (int d = 16; d >= L; d /= 2)
            v += __shfl_xor_sync(~0u, v, d);
    } else {
        v = lane < 8 ? buf[lane] : 0.f;
#pragma unroll
        for (int d = 4; d; d /= 2)
            v += __shfl_xor_sync(~0u, v, d);
        v = __shfl_sync(~0u, v, 0);
    }
    float gain = rsqrtf(v / 2048 + 1.e-6f);
#pragma unroll
    for (int j = 0; j < 8 / Split; j++) {
        int p = j * Split + low;
        if (!Advance)
            g[j] = reinterpret_cast<T *>(a.get(1) + base)[tid + p * Threads];
        T y;
#pragma unroll
        for (int k = 0; k < Pack; k++)
            reinterpret_cast<B *>(&y)[k] =
                B(x[p][k] * gain * (1.f + float(reinterpret_cast<B *>(&g[j])[k])));
        reinterpret_cast<T *>(a.get(2) + base)[tid + p * Threads] = y;
    }
}

// Split a four-chunk dot before its ordered add and warp reduction.
// Layout bit 0 interleaves the teams. Bit 1 interleaves the chunks.
// The first contributor can keep its local terms in registers.
template <int G, int W, bool Gather, int Layout, bool Keep> D void split_dot(Args a) {
    start(a);
    constexpr int P = 4 / G, T = 8 * G, Rows = W / T;
    int j = warp / T;
    int ix = warp % T;
    int part = Layout & 1 ? ix % 8 : ix / G;
    int split = Layout & 1 ? ix / 8 : ix % G;
    int row = blockIdx.x * Rows + j;
    uint4 data[P];
#pragma unroll
    for (int i = 0; i < P; i++) {
        int k = (Layout & 2) ? i * G + split : split * P + i;
        data[i] = load(a.get(0) + 8192 * row + 1024 * part + 256 * k + 8 * lane);
    }
    wait_in(a);
    uint4 x[P];
#pragma unroll
    for (int i = 0; i < P; i++) {
        int k = (Layout & 2) ? i * G + split : split * P + i;
        x[i] = load(a.get(1) + 1024 * part + 256 * k + 8 * lane);
    }
    __shared__ float buf[Rows][4][8][32];
    __shared__ float p[Rows][8];
    float sum0 = 0, score[P];
#pragma unroll
    for (int i = 0; i < P; i++) {
        int k = (Layout & 2) ? i * G + split : split * P + i;
        float y = dot8(data[i], x[i]);
        if (G > 1) {
            if (!Keep || split)
                buf[j][k][part][lane] = y;
            if (Keep)
                score[i] = y;
        } else
            sum0 += y;
    }
    if (G > 1) {
        __syncthreads();
        if (!split) {
#pragma unroll
            for (int k = 0; k < 4; k++)
                sum0 += Keep && ((Layout & 2) ? (k % G == 0) : (k < P))
                            ? score[(Layout & 2) ? k / G : k % P]
                            : buf[j][k][part][lane];
        }
    }
    if (!split) {
        float y = sum(sum0);
        if (!lane)
            p[j][part] = y;
    }
    __syncthreads();
    if (!Gather) {
        if (!ix && !lane) {
            float r = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t)
                r += p[j][t];
            store_row<8192>(a, row, r);
        }
    } else if (tid < Rows) {
        float r = 0;
#pragma unroll
        for (int t = 0; t < 8; t++)
            r += p[tid][t];
        store_row<8192>(a, blockIdx.x * Rows + tid, r);
    }
}

// Split one projection at its two different consumers. Pair the rows
// consumed by a pointwise gate and compute the gate in the same CTA.
// The other rows can feed a globally elected consumer, or remain
// available for private selection later in the schedule.
template <int Width, bool Flip, bool Late, bool Publish>
D void pair_rows(Args p, Args act, Args side, unsigned *sync) {
    constexpr int B0 = (273 + Width - 1) / Width;
    if ((Flip ? blockIdx.x < 1024 / Width : blockIdx.x >= B0)) {
        int i = (blockIdx.x - (Flip ? 0 : B0)) * Width + warp;
        int row = (i >> 1) + 257 + (i % 2) * 512;
        uint4 d[8];
#pragma unroll
        for (int j = 0; j < 8; j++)
            d[j] = load(p.get(0) + row * 2048 + 256 * j + 8 * lane);
        wait_in(p);
        float y = 0;
#pragma unroll
        for (int j = 0; j < 8; j++)
            y += dot8(d[j], load(p.get(1) + 256 * j + 8 * lane));
        y = b(sum(y));
        if (!Late && !(warp % 2))
            y = b(silu(y));
        __shared__ float a[Width];
        if (!lane)
            a[warp] = y;
        __syncthreads();
        if (tid < Width / 2) {
            float x = Late ? b(silu(a[tid * 2])) : a[tid * 2];
            side.get(6)[((blockIdx.x - (Flip ? 0 : B0)) * Width / 2) + tid] = B(x * a[tid * 2 + 1]);
        }
    } else {
        int i = (blockIdx.x - (Flip ? 1024 / Width : 0)) * Width + warp;
        if (i < 257) {
            p.flags = (32 << 8) | (p.flags & 1);
            p.k = i - warp;
            run_mv2048_stage(p);
        } else if (i < 273) {
            wait_in(p);
            act.flags = (32 << 8);
            act.k = i - 257 - warp;
            run_quant(act);
        }
        if constexpr (Publish) {
            if ((i - warp) < 257 && publish_tile(sync, 256 / Width + 1) && !warp)
                run_ordered(side);
        }
    }
}
