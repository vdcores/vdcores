// A warp retains nine strided FP32 fragments across both reductions.
// Copies have independent input reads and disjoint BF16 output stripes.
// The sum tree and probability rounding match the 256-thread fold.
template <bool Atomic, int Copies, int Width> D void register_norm(Args a) {
    start(a);
    int h = blockIdx.x / Copies, p = *a.get<int>(3) + 1, n = p <= 2051 ? p : 2048 + p % 4;
    float *score = a.get<float>(5) + h * 2052;
    float acc[9];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 9; i++) {
        int j = tid + 256 * i;
        acc[i] = j < n ? score[j] : -INFINITY;
        mx = fmaxf(mx, acc[i]);
    }
    __shared__ float partial[8];
    if constexpr (!Atomic) {
#pragma unroll
        for (int j = 16; j > 0; j /= 2)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, j));
        if (!lane)
            partial[warp] = mx;
    } else {
        __shared__ int maxima;
        if (!tid)
            maxima = -2147483647;
        __syncthreads();
        int x = __float_as_int(mx);
        // Order finite floats and -infinity as signed keys.
        int key = x ^ (x < 0 ? 0x7fffffff : 0);
        int r = __reduce_max_sync(0xffffffff, key);
        if (!lane)
            atomicMax(&maxima, r);
        __syncthreads();
        int ordered = maxima;
        mx = __int_as_float(ordered ^ (ordered < 0 ? 0x7fffffff : 0));
    }
    if constexpr (!Atomic) {
        __syncthreads();
        mx = lane < 8 ? partial[lane] : -INFINITY;
#pragma unroll
        for (int k = 4; k > 0; k /= 2)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, k));
        mx = __shfl_sync(0xffffffff, mx, 0);
    }
    float x = 0;
#pragma unroll
    for (int i = 0; i < 9; i++) {
        acc[i] = __expf(acc[i] - mx);
        x += acc[i];
    }
    x = sum(x);
    __shared__ float buf[8];
    if (!lane)
        buf[warp] = x;
    __syncthreads();
    x = sum(lane < 8 ? buf[lane] : 0.f);
    int end = ((n + Width - 1) / Width) * Width;
#pragma unroll
    for (int i = 0; i < 9; i++) {
        int j = tid + 256 * i;
        if (i % Copies == blockIdx.x % Copies && j < end)
            probabilities(a, h)[j] = j < n ? B(acc[i] / x) : B(0.f);
    }
}

// Independent Cartesian tile and transpose jobs. All H heads reuse one
// key, and each query survives T rows. A warp never crosses a KV group.
template <int H, int T, int W, bool Rev> D void key_tiles(Args a, int job) {
    constexpr int groups = 16 / H, scores = ((2051 + T - 1) / T) * groups;
    int p = *a.get<int>(3) + 1, n = p <= 2051 ? p : 2048 + p % 4;
    int rank = job * W + warp;
    if (rank >= scores + 4112)
        return;
    if constexpr (Rev)
        rank += rank < 4112 ? scores : -4112;
    if (rank >= scores) {
        int r = rank - scores, ix = r % 16 * 32 + lane, t = r / 16 * 8;
        if (t >= n)
            return;
        uint4 packet{};
        auto v = reinterpret_cast<B *>(&packet);
#pragma unroll
        for (int i = 0; i < 8; i++)
            if (t + i < n)
                v[i] = a.get(1)[key_at(a, t + i, p) * 1024 + 512 + ix];
        a.get<uint4>(7)[r * 32 + lane] = packet;
        return;
    }
    int h = rank % groups * H, t = rank / groups * T;
    if (t >= n)
        return;
    uint4 q[H], k[T];
#pragma unroll
    for (int u = 0; u < H; u++)
        q[u] = load(a.get(0) + (h + u) * 256 + lane * 8);
    int ids[T];
#pragma unroll
    for (int i = 0; i < T; i++)
        if (t + i < n)
            ids[i] = key_at(a, t + i, p);
#pragma unroll
    for (int i = 0; i < T; i++) {
        if (t + i < n) {
            k[i] = load(a.get(1) + ids[i] * 1024 + h / 8 * 256 + lane * 8);
        }
    }
#pragma unroll
    for (int i = 0; i < T; i++)
        if (t + i < n) {
#pragma unroll
            for (int u = 0; u < H; u++) {
                float y = sum(dot8(q[u], k[i])) * .0625f;
                if (!lane)
                    a.get<float>(5)[(h + u) * 2052 + t + i] = b(y);
            }
        }
}

// Place N out of every 16 side outputs on this side of the cut. Spread
// them over the grid by counting the side jobs before each logical rank.
template <int G, int N, bool Rebuild, int Load, int Cache, int Order, int Route>
D void issue_stripe(Args a, Args c, unsigned *sync, int job) {
    constexpr int side = 128 * N / G, total = 512 + side;
    int before = (job * side + total - 1) / total;
    if constexpr (N > 0) {
        if ((job + 1) * side > before * total) {
            int rank = before * G + warp;
            int i = (rank / N) * 16 + rank % N;
            float z = inner<512>(a.get(6) + i * 512, a.get(7));
            if (!lane)
                a.get(8)[i] = B(z);
            return;
        }
    }
    int block = job - before;
    if constexpr (Load >= 0) {
        issue_groups<G, Order, Load, Cache, Route>(a, block);
    } else {
        a.k = block;
        a.flags = (G * 32) << 8;
        routed<16, G>(a);
    }
    if constexpr (!Rebuild) {
        int e = Order == 1 ? block % 8 : Order == 2 ? (block % 64) / 8 : block / 64;
        int tile = Order == 1 ? block / 8 : Order == 2 ? block % 8 + block / 64 * 8 : block % 64;
        int g = e * 4 + tile % 32 / 8;
        if (publish_tile(sync + 32 + g, 16) && !warp)
            quant_impl(c, g);
    }
}
