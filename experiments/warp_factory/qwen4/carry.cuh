// Strip-mine the serial FP32 fold into contiguous segments. The G warps
// can issue their operands independently. Only the accumulator is carried.
// Barrier i has two participants, the previous warp and warp i. The first
// warp seeds the cycle without waiting. No grid residency assumption.
template <int G, int W, bool Convert, bool Broadcast, bool Atomic>
D void ordered_fold(Args a) {
    static_assert(G >= 2 && G <= 16 && (W == 32 || W == 64 || W == 128));
    int id = blockIdx.x * 32 + lane;
    int h = id / 256, j = id % 256, p = *a.get<int>(3) + 1;
    int n = p <= 2051 ? p : 2048 + p % 4;
    auto score = reinterpret_cast<const uint4 *>(probabilities(a, h));
    auto values = a.get<uint4>(7) + h / 8 * 256 + j;
    __shared__ float carry[32];
    __shared__ unsigned epochs[G];
    using Signal = cuda::atomic_ref<unsigned, cuda::thread_scope_block>;
    if constexpr (Atomic) {
        if (tid < G)
            epochs[tid] = 0;
        __syncthreads();
    }
    float total = 0;
    int end = min(n, 2048);
    for (int block = 0; block < end; block += G * W) {
        int offset = block + warp * W;
        uint4 v[W / 8], s[W / 8];
        unsigned words[(W + 63) / 64];
#pragma unroll
        for (int t = 0; t < W / 8; t++)
            v[t] = offset + 8 * t < end ? values[(offset / 8 + t) * 512] : uint4{};
        if (!block)
            wait_in(a);
        if constexpr (Broadcast) {
#pragma unroll
            for (int t = 0; t < (W + 63) / 64; ++t)
                words[t] = offset + 64 * t + 2 * lane < end
                               ? reinterpret_cast<const unsigned *>(score)[offset / 2 + 32 * t + lane]
                               : 0;
        } else {
#pragma unroll
            for (int t = 0; t < W / 8; ++t)
                s[t] = offset + 8 * t < end ? score[offset / 8 + t] : uint4{};
        }
        float vs[W], ss[W];
        if constexpr (Convert) {
#pragma unroll
            for (int k = 0; k < W; ++k) {
                vs[k] = float(reinterpret_cast<B *>(v)[k]);
                if constexpr (!Broadcast)
                    ss[k] = float(reinterpret_cast<B *>(s)[k]);
            }
        }
        if (warp || block) {
            if constexpr (Atomic) {
                unsigned turn = 1 + block / (G * W);
                if (!lane)
                    while (Signal(epochs[warp]).load(cuda::memory_order_acquire) != turn)
                        __nanosleep(32);
                __syncwarp();
            } else
                asm volatile("barrier.sync %0,64;" :: "r"(warp) : "memory");
            total = carry[lane];
        }
        if constexpr (Broadcast) {
#pragma unroll
            for (int k = 0; k < W; k += 2) {
                unsigned word = __shfl_sync(0xffffffff, words[k / 64], (k % 64) / 2);
                auto x = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 *>(&word));
                total += (Convert ? vs[k] : float(reinterpret_cast<B *>(v)[k])) * x.x;
                total += (Convert ? vs[k + 1] : float(reinterpret_cast<B *>(v)[k + 1])) * x.y;
            }
        } else {
#pragma unroll
            for (int k = 0; k < W; ++k)
                if constexpr (Convert)
                    total += vs[k] * ss[k];
                else
                    total += float(reinterpret_cast<B *>(v)[k]) * float(reinterpret_cast<B *>(s)[k]);
        }
        if (warp < G - 1 || block + G * W < end) {
            carry[lane] = total;
            if constexpr (Atomic) {
                __syncwarp();
                unsigned turn = 1 + block / (G * W) + (warp == G - 1);
                if (!lane)
                    Signal(epochs[(warp + 1) % G]).store(turn, cuda::memory_order_release);
            } else
                asm volatile("barrier.arrive %0,64;" :: "r"((warp + 1) % G) : "memory");
        }
    }
    if (warp != G - 1)
        return;
    // Handle at most three unpooled keys without another full circulation.
    if (n > 2048) {
        uint4 v = values[256 * 512], s = score[256];
#pragma unroll
        for (int i = 0; i < 3; ++i)
            if (2048 + i < n)
                total += float(reinterpret_cast<B *>(&s)[i]) * float(reinterpret_cast<B *>(&v)[i]);
    }
    a.get(4)[id] = B(b(total) * b(sig(float(a.get(2)[h * 512 + 256 + j]))));
}
