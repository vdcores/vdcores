// Regroup the original sequential products and the XOR reduction separately.
// Each participating lane owns Pack adjacent original positions. Extra
// copies only publish their own stripe after computing the common scale.
template <int Pack, int Split, bool Advance, bool Local = false, int Sync = 0, int Fold = 0>
D void rms_stripe(Args a, B *local = nullptr) {
    if constexpr (!Local)
        start(a);
    static_assert(!Local || Split == 1);
    // Each lane owns Pack original adjacent positions, Split copies of the FP32 fold.
    constexpr int Threads = 256 / Pack;
    using T = typename std::conditional<
        Pack == 1, B,
        typename std::conditional<Pack == 2, U,
                                  typename std::conditional<Pack == 4, uint2, uint4>::type>::type>::type;
    int group = Local ? tid / Threads : blockIdx.x / Split;
    int tab = Local ? tid % Threads : tid;
    int base = group * 2048;
    int low = blockIdx.x % Split;
    T g[8 / Split];
    if constexpr (Advance) {
#pragma unroll
        for (int j = 0; j < 8 / Split; j++)
            g[j] = reinterpret_cast<T *>(a.get(1) + base)[tab + j * Threads * Split + low * Threads];
    }
    wait_in(a);
    float x[8][Pack], r[Pack] = {};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        T y = reinterpret_cast<T *>(a.get(0) + base)[tab + j * Threads];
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
    __shared__ float buf[Local ? 32 : 8];
    if (Pack != 8) {
        if (tid % L == 0)
            buf[tid / L] = r[0];
        if constexpr (Sync & 1)
            asm volatile("bar.sync %0, %1;" ::"r"(group + 1), "n"(Threads) : "memory");
        else
            __syncthreads();
    }
    float v;
    if constexpr (Pack == 8) {
        v = r[0];
#pragma unroll
        for (int d = 16; d >= L; d /= 2)
            v += __shfl_xor_sync(~0u, v, d);
    } else if constexpr (Fold == 1) {
        auto t = buf + group * 8;
        v = ((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7]));
    } else if constexpr (Fold == 2) {
        auto t = buf + group * 8;
        v = t[lane % 4] + t[4 + lane % 4];
        v += __shfl_xor_sync(~0u, v, 2);
        v += __shfl_xor_sync(~0u, v, 1);
    } else {
        v = lane < 8 ? buf[lane + (Local ? group * 8 : 0)] : 0.f;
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
            g[j] = reinterpret_cast<T *>(a.get(1) + base)[tab + p * Threads];
        T y;
#pragma unroll
        for (int k = 0; k < Pack; k++)
            reinterpret_cast<B *>(&y)[k] =
                B(x[p][k] * gain * (1.f + float(reinterpret_cast<B *>(&g[j])[k])));
        if constexpr (Local)
            reinterpret_cast<T *>(local + base)[tab + p * Threads] = y;
        if (!Local || !blockIdx.x)
            reinterpret_cast<T *>(a.get(2) + base)[tab + p * Threads] = y;
    }
}

// Split a four-chunk dot before its ordered add and warp reduction.
// Layout bit 0 interleaves the teams. Bit 1 interleaves the chunks.
// The first contributor can keep its local terms in registers.
template <int G, int W, bool Gather, int Layout, bool Keep, int Pack = 0, bool Advance = false,
          int Sync = 0, int Fold = 0, bool Interleave = false, int Send = 0>
D void split_dot(Args a, Args norm = {}) {
    announce<Send, 0>(a);
    constexpr int P = 4 / G, T = 8 * G, Rows = W / T;
    int j = Interleave ? warp % Rows : warp / T;
    int ix = Interleave ? warp / Rows : warp % T;
    int part = Layout & 1 ? ix % 8 : ix / G;
    int split = Layout & 1 ? ix / 8 : ix % G;
    int row = blockIdx.x * Rows + j;
    uint4 data[P];
#pragma unroll
    for (int i = 0; i < P; i++) {
        int k = (Layout & 2) ? i * G + split : split * P + i;
        data[i] = load(a.get(0) + 8192 * row + 1024 * part + 256 * k + 8 * lane);
    }
    announce<Send, 1>(a);
    // Weight loads may cross the incoming acquire. Bind the local edge
    // to a subgroup only if every reader stays in its writer's team.
    const B *input = a.get(1);
    if constexpr (Pack) {
        static_assert(W * Pack == 32);
        static_assert(!(Sync & 2) || ((Rows == 1 || Interleave) && (G == 1 || !(Layout & 1))));
        __shared__ __align__(16) B local[8192];
        rms_stripe<Pack, 1, Advance, true, Sync, Fold>(norm, local);
        if constexpr (Sync & 2)
            asm volatile("bar.sync %0, %1;" ::"r"(5 + tid / (W * 8)), "n"(W * 8) : "memory");
        else
            __syncthreads();
        input = local;
    } else
        wait_in(a);
    announce<Send, 2>(a);
    uint4 x[P];
#pragma unroll
    for (int i = 0; i < P; i++) {
        int k = (Layout & 2) ? i * G + split : split * P + i;
        x[i] = load(input + 1024 * part + 256 * k + 8 * lane);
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
    announce<Send, 3>(a);
    if (!split) {
        float y = sum(sum0);
        if (!lane)
            p[j][part] = y;
    }
    __syncthreads();
    announce<Send, 4>(a);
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
template <int Width, bool Flip, bool Late, bool Publish, bool Encoded = false>
D void pair_rows(Args p, Args act, Args side, unsigned *sync) {
    start(p);
    auto project = [&](int row) {
        uint4 d[8];
#pragma unroll
        for (int j = 0; j < 8; j++)
            d[j] = load(p.get(0) + row * 2048 + 256 * j + 8 * lane);
        wait_in(p);
        float y = 0;
#pragma unroll
        for (int j = 0; j < 8; j++)
            y += dot8(d[j], load(p.get(1) + 256 * j + 8 * lane));
        return sum(y);
    };
    constexpr int B0 = (273 + Width - 1) / Width;
    if ((Flip ? blockIdx.x < 1024 / Width : blockIdx.x >= B0)) {
        int i = (blockIdx.x - (Flip ? 0 : B0)) * Width + warp;
        int row = (i >> 1) + 257 + (i % 2) * 512;
        float y = b(project(row));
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
            if constexpr (Encoded) {
                B value = B(project(i));
                if (!lane) {
                    if (i < 256)
                        p.get<U>(2)[256 + i] = rank_bits(value, i);
                    else
                        p.get(2)[i] = value;
                }
            } else {
                p.flags = (32 << 8) | (p.flags & 1);
                p.k = i - warp;
                run_mv2048_stage(p);
            }
        } else if (i < 273) {
            wait_in(p);
            act.flags = (32 << 8);
            act.k = i - 257 - warp;
            run_quant(act);
        }
        if constexpr (Publish) {
            if ((i - warp) < 257 && publish_tile(sync, 256 / Width + 1) && !warp)
                run_ordered<Encoded>(side);
        }
    }
}
