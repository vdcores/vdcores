// Move the rare/raw-fragment decision to weight preparation. Each output
// tile visits a compact span and a raw span, with explicit logical K indices.
struct PartitionedView {
    const uint2 *low;
    const unsigned *codes;
    const uint4 *dense;
    const uint16_t *compact_k, *dense_k;
    const int4 *spans;
};

template <int Warps, int Stages, bool Compact, bool BLayout>
__device__ __forceinline__ void partition_span(PartitionedView v, const unsigned *x, int begin,
                                               int count, float (&c)[4], const uint2 *bx,
                                               int bwidth) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const uint16_t *mapping = Compact ? v.compact_k : v.dense_k;
    for (int i = warp; i < count; i += Warps * Stages) {
        uint4 av[Stages];
        uint2 xv[Stages];
#pragma unroll
        for (int j = 0; j < Stages; ++j) {
            int id = i + j * Warps;
            if (j == 0 || id < count) {
                int fragment = begin + id;
                int k = mapping[fragment];
                int p = fragment * 32 + lane;
                if constexpr (Compact) {
                    av[j] = packed::reconstruct(__ldcg(v.low + p), __ldcg(v.codes + p));
                } else {
                    av[j] = __ldcg(v.dense + p);
                }
                if constexpr (BLayout)
                    xv[j] = bx[k * bwidth];
                else
                    xv[j] = make_uint2(x[k * 8], x[k * 8 + 4]);
            }
        }
#pragma unroll
        for (int j = 0; j < Stages; ++j) {
            if (j == 0 || i + j * Warps < count) {
                auto a = av[j];
                auto b = xv[j];
                MMA::fma(c[0], c[1], c[2], c[3], a.x, a.y, a.z, a.w, b.x, b.y, c[0], c[1], c[2],
                         c[3]);
            }
        }
    }
}

template <int Warps, int Stages, bool BLayout, bool Last>
__global__ void partitioned_project(PartitionedView w, const unsigned *input, BF *out,
                                    float *partial, const BF *residual, int rows, int cols,
                                    int batch, int *counters) {
    int tile = blockIdx.x, part = blockIdx.y, parts = gridDim.y;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned *x = input + (lane / 4 < batch ? lane / 4 : 0) * (cols / 2) + lane % 4;
    int4 bounds = w.spans[tile * parts + part];
    float c[4] = {};
    int bwidth = batch == 1 ? 4 : 32;
    const uint2 *bx = reinterpret_cast<const uint2 *>(input) + (batch == 1 ? lane % 4 : lane);
    partition_span<Warps, Stages, true, BLayout>(w, x, bounds.x, bounds.z, c, bx, bwidth);
    partition_span<Warps, Stages, false, BLayout>(w, x, bounds.y, bounds.w, c, bx, bwidth);
    __shared__ float4 sums[Warps][32];
    sums[warp][lane] = make_float4(c[0], c[1], c[2], c[3]);
    __syncthreads();
    if (warp)
        return;
#pragma unroll
    for (int i = 1; i < Warps; ++i) {
        auto f = sums[i][lane];
        c[0] += f.x;
        c[1] += f.y;
        c[2] += f.z;
        c[3] += f.w;
    }
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        int b = (lane % 4) * 2 + v % 2;
        if (b >= batch)
            continue;
        int row = tile * 16 + lane / 4 + 8 * (v / 2), offset = b * rows + row;
        if (parts > 1)
            partial[part * batch * rows + offset] = c[v];
        else {
            BF y = __float2bfloat16_rn(c[v]);
            out[offset] = residual ? __hadd(y, residual[offset]) : y;
        }
    }
    if constexpr (Last) {
        // Warp zero published the complete 16-row tile for this K split.
        // Only the final participant collects. Earlier CTAs release their SM.
        __syncwarp();
        int finish = 0;
        if (lane == 0) {
            cuda::atomic_ref<int,cuda::thread_scope_device> count(counters[tile]);
            finish = count.fetch_add(1,cuda::std::memory_order_acq_rel) == parts-1;
            if (finish) count.store(0,cuda::std::memory_order_relaxed);
        }
        finish = __shfl_sync(0xffffffff,finish,0);
        if (finish) {
            __syncwarp();
            for (int i=lane; i<batch*16; i+=32)
                collect_one(partial,out,residual,rows*batch,parts,(i/16)*rows+tile*16+i%16);
        }
    }
}

// Qualification only. Independently scatter both encoded streams back into
// the dense warp fragment layout, checking every original BF16 word.
__global__ void partition_restore(PartitionedView v, uint4 *out, int ktiles, int splits) {
    int owner = blockIdx.x, tile = owner / splits;
    int4 bounds = v.spans[owner];
    for (int u = threadIdx.x; u < bounds.z * 32; u += blockDim.x) {
        int f = bounds.x + u / 32, lane = u % 32;
        int k = v.compact_k[f];
        out[(tile * ktiles + k) * 32 + lane] =
            packed::reconstruct(v.low[f * 32 + lane], v.codes[f * 32 + lane]);
    }
    for (int u = threadIdx.x; u < bounds.w * 32; u += blockDim.x) {
        int f = bounds.y + u / 32, lane = u % 32;
        int k = v.dense_k[f];
        out[(tile * ktiles + k) * 32 + lane] = v.dense[f * 32 + lane];
    }
}
