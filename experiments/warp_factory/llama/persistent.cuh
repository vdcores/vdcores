// Included inside actions.cu to bind the same inlined tile actions to a
// cooperative grid. Projection tile claims may be static or drawn from a per-phase GPU queue.
namespace cg = cooperative_groups;

struct PersistentParams {
    const unsigned long long *weights;
    const BF *embed, *norm_w;
    const uint4 *head_w;
    const BF *cosine, *sine;
    const int64_t *ids;
    BF *keys, *values, *hidden, *normalized, *qkv, *q, *attn, *gateup, *gated, *logits;
    int64_t *tokens;
    float *partial;
    unsigned long long *maxima;
    int batch, seq;
    float eps;
    int splits[5];
    int *cursors;
    int queue_mask, chunk;
};

template <int Rows, int Cols, bool Residual, bool Compressed>
__device__ void dense_phase(cg::grid_group grid, const uint4 *w, const BF *x, BF *y, int parts,
                            const PersistentParams &p, int phase, int role) {
    packed::View payload{};
    if constexpr (Compressed)
        payload = *reinterpret_cast<const packed::View *>(w);
    int tiles = Rows / 16;
    auto run_job = [&](int job) {
        int tile = job % tiles, part = job / tiles;
        if (parts == 1) {
            project_tile<8, false, Residual, false, Compressed>(
                w, (const unsigned *)x, y, nullptr, y, Rows, Cols, p.batch, tile, 0, 1, payload);
        } else {
            project_tile<8, true, false, false, Compressed>(w, (const unsigned *)x, y, p.partial,
                                                            nullptr, Rows, Cols, p.batch, tile,
                                                            part, parts, payload);
        }
        __syncthreads(); // close shared partial reads before this CTA takes another job
    };
    if (p.queue_mask & (1 << role)) {
        __shared__ int first;
        for (;;) {
            if (threadIdx.x == 0)
                first = atomicAdd(p.cursors + phase, p.chunk);
            __syncthreads();
            int begin = first;
            if (begin >= tiles * parts)
                break;
            int end = min(begin + p.chunk, tiles * parts);
            for (int job = begin; job < end; ++job)
                run_job(job);
        }
    } else {
        for (int job = blockIdx.x; job < tiles * parts; job += gridDim.x)
            run_job(job);
    }
    grid.sync();
    if (parts > 1) {
        for (int i = grid.thread_rank(); i < Rows * p.batch; i += grid.size())
            collect_one(p.partial, y, Residual ? y : nullptr, Rows * p.batch, parts, i);
        grid.sync();
    }
}

__device__ __forceinline__ void norm_phase(cg::grid_group grid, const BF *weight,
                                           const PersistentParams &p, float *sums) {
    if (int(blockIdx.x) < p.batch && threadIdx.x < 128) {
        _rms_helper_one_row<H, 128>(weight, p.hidden + blockIdx.x * H,
                                    p.normalized + blockIdx.x * H, sums,
                                    __float2bfloat16_rn(p.eps));
    }
    grid.sync();
}

// Positive and negative BF16 finite values sort as unsigned values after this
// standard floating radix transform. The low word selects the first tied ID.
__device__ __forceinline__ unsigned long long ranked(BF value, int idx) {
    unsigned raw = __bfloat16_as_ushort(value);
    if ((raw & 0x7fff) == 0)
        raw = 0;
    unsigned order = raw ^ ((raw & 0x8000) ? 0xffff : 0x8000);
    return (static_cast<unsigned long long>(order) << 32) | (0xffffffffu - idx);
}
__device__ __forceinline__ unsigned long long reduce_max(unsigned long long value,
                                                         unsigned long long *scratch) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int d = 16; d; d /= 2)
        value = max(value, __shfl_down_sync(mask, value, d));
    if (!lane)
        scratch[warp] = value;
    __syncthreads();
    if (!warp) {
        value = lane < 8 ? scratch[lane] : 0;
        for (int d = 16; d; d /= 2)
            value = max(value, __shfl_down_sync(mask, value, d));
    }
    return value;
}

template <bool Compressed>
__global__ __launch_bounds__(256, 2) void persistent_decode(PersistentParams p) {
    cg::grid_group grid = cg::this_grid();
    constexpr int F = 14336, Voc = 128256, Parts = 128;
    __shared__ float sums[4];
    __shared__ unsigned long long max_scratch[8];
    extern __shared__ float scores[];
    if (p.queue_mask && grid.thread_rank() < 129)
        p.cursors[grid.thread_rank()] = 0;
    for (int i = grid.thread_rank(); i < p.batch * H; i += grid.size())
        p.hidden[i] = p.embed[size_t(p.ids[i / H]) * H + i % H];
    grid.sync();
    for (int l = 0; l < 32; ++l) {
        const auto *w = p.weights + l * 6;
        BF *key = p.keys + size_t(l) * p.batch * KV * p.seq * D;
        BF *value = p.values + size_t(l) * p.batch * KV * p.seq * D;
        norm_phase(grid, (const BF *)w[0], p, sums);
        dense_phase<6144, H, false, Compressed>(grid, (const uint4 *)w[1], p.normalized, p.qkv,
                                                p.splits[0], p, 4 * l + 0, 0);
        for (int i = grid.thread_rank(); i < p.batch * (QH + 2 * KV) * D; i += grid.size())
            rotate_head(p.qkv, p.cosine, p.sine, p.q, key, value, p.seq, i / ((QH + 2 * KV) * D),
                        i / D % (QH + 2 * KV), i % D);
        grid.sync();
        for (int h = blockIdx.x; h < p.batch * QH; h += gridDim.x) {
            attend_head(p.q, key, value, p.attn, p.seq, h / QH, h % QH, scores);
            __syncthreads();
        }
        grid.sync();
        dense_phase<H, H, true, Compressed>(grid, (const uint4 *)w[2], p.attn, p.hidden,
                                            p.splits[1], p, 4 * l + 1, 1);
        norm_phase(grid, (const BF *)w[3], p, sums);
        dense_phase<2 * F, H, false, Compressed>(grid, (const uint4 *)w[4], p.normalized, p.gateup,
                                                 p.splits[2], p, 4 * l + 2, 2);
        for (int i = grid.thread_rank(); i < p.batch * F; i += grid.size()) {
            int offset = (i / F) * 2 * F + i % F;
            p.gated[i] = gate_value(p.gateup[offset], p.gateup[offset + F]);
        }
        grid.sync();
        dense_phase<H, F, true, Compressed>(grid, (const uint4 *)w[5], p.gated, p.hidden,
                                            p.splits[3], p, 4 * l + 3, 3);
    }
    norm_phase(grid, p.norm_w, p, sums);
    dense_phase<Voc, H, false, Compressed>(grid, p.head_w, p.normalized, p.logits, p.splits[4], p,
                                           128, 4);
    for (int job = blockIdx.x; job < p.batch * Parts; job += gridDim.x) {
        int b = job / Parts, part = job % Parts;
        unsigned long long best = 0;
        for (int i = part * 256 + threadIdx.x; i < Voc; i += Parts * 256)
            best = max(best, ranked(p.logits[b * Voc + i], i));
        best = reduce_max(best, max_scratch);
        if (threadIdx.x == 0)
            p.maxima[job] = best;
        __syncthreads();
    }
    grid.sync();
    if (int(blockIdx.x) < p.batch) {
        unsigned long long best =
            threadIdx.x < Parts ? p.maxima[blockIdx.x * Parts + threadIdx.x] : 0;
        best = reduce_max(best, max_scratch);
        if (threadIdx.x == 0)
            p.tokens[blockIdx.x] = 0xffffffffu - static_cast<unsigned>(best);
    }
}
