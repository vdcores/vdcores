// Hierarchical sparse-index selection. Scores are nonnegative FP32.
// The high-byte histogram only discards groups strictly below the kth bin.
// Keep the exact threshold and order of ties in the final pass.
#include <cuda/atomic>

D int coarse(U u) {
    return max(0, min(511, int(u >> 18) - 119 * 32));
}
D int inclusive(int x) {
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
        int v = __shfl_up_sync(~0u, x, i);
        if (lane >= i)
            x += v;
    }
    return x;
}

template <int W> using Band = typename std::conditional<
        W == 1, unsigned short,
        typename std::conditional<W == 2, U,
                                  typename std::conditional<W == 4, uint2, uint4>::type>::type>::type;
template <int W, bool Stream = false> D void read_band(float (&dst)[W], const B *src) {
    using V = Band<W>;
    auto p = reinterpret_cast<const V *>(src);
    V packet = Stream ? __ldcs(p) : *p;
#pragma unroll
    for (int j = 0; j < W; ++j)
        dst[j] = float(reinterpret_cast<B *>(&packet)[j]);
}

// One logical instruction covers Rows adjacent keys. Each lane owns W columns.
// Expand only the independent axis so even the last partial tile retains
// the single-row FMA, shuffle and head order.
template <int Width, bool Reverse = false, int Rows = 1, bool Private = false, int Read = 0>
D void issue_scores(Args a) {
    constexpr int W = 32 / Width;
    int total = (*a.get<int>(2) + 1) / 4;
    if (total <= 512)
        return;
    const B *q = a.get(0);
    auto cache = a.get(1) + 512;
    int pos = (lane % Width) * W;
    U mask = unsigned(0xffffffffu >> (32 - Width)) << (lane / Width * Width);
    // Hoist an invariant operand across trips of the assigned row stream.
    // Keep it packed until use to bound the additional live registers.
    Band<W> held[4][4];
    if constexpr (Read & 4) {
#pragma unroll
        for (int h = 0; h < 4; h++)
#pragma unroll
            for (int j = 0; j < 4; j++)
                held[h][j] = *reinterpret_cast<const Band<W> *>(q + 128 * h + j * 32 + pos);
    }
    // Privatize the reduction independently of the number of score
    // fragments per lane. Idle warps must join both CTA barriers.
    __shared__ int bins[512];
    if constexpr (Private) {
        for (int i = tid; i < 512; i += nt)
            bins[i] = 0;
        __syncthreads();
    }
    for (int base = idx / Width * Rows; base < total; base += gridDim.x * nt / Width * Rows) {
        // Strip-mined rows belong to this same warp on the next trip.
        // A hint never replaces the actual data read or crosses the live prefix.
        if constexpr (Read & 2) {
            int next = base + gridDim.x * nt / Width * Rows;
            if (next < total && !(lane % Width))
                asm volatile("cp.async.bulk.prefetch.L2.global [%0],256;" ::"l"(cache + next * 128)
                             : "memory");
        }
        float key[Rows][4][W] = {};
#pragma unroll
        for (int t = 0; t < Rows; t++)
            if ((Read & 4) || !t || base + t < total) {
                // An inactive slot may repeat a live read. Its store and
                // count update below must remain predicated.
                int row = (Read & 4) && base + t >= total ? base : base + t;
#pragma unroll
                for (int j = 0; j < 4; j++)
                    read_band<W, Read & 1>(key[t][j], cache + 128 * row + j * 32 + pos);
            }
        float score[Rows] = {};
#pragma unroll
        for (int h = 0; h < 4; h++) {
            float sums[Rows][W] = {};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float query[W];
                if constexpr (Read & 4) {
#pragma unroll
                    for (int e = 0; e < W; e++)
                        query[e] = float(reinterpret_cast<B *>(&held[h][j])[e]);
                } else
                    read_band<W>(query, q + 128 * h + j * 32 + pos);
#pragma unroll
                for (int e = 0; e < W; e++)
#pragma unroll
                    for (int t = 0; t < Rows; t++)
                        sums[t][e] += query[e] * key[t][j][e];
            }
#pragma unroll
            for (int t = 0; t < Rows; t++) {
                auto &r = sums[t];
                if constexpr (Reverse) {
                    // The original high-bit-first fold now starts inside each
                    // register fragment. Exchange only one sum per lane.
#pragma unroll
                    for (int step = 1; step < W; step *= 2)
#pragma unroll
                        for (int e = 0; e < W; e += 2 * step)
                            r[e] += r[e + step];
#pragma unroll
                    for (int d = 1; d < Width; d *= 2)
                        r[0] += __shfl_xor_sync(mask, r[0], d, Width);
                } else {
#pragma unroll
                    for (int d = Width / 2; d > 0; d /= 2)
#pragma unroll
                        for (int e = 0; e < W; e++)
                            r[e] += __shfl_xor_sync(mask, r[e], d, Width);
#pragma unroll
                    for (int d = W / 2; d > 0; d /= 2)
#pragma unroll
                        for (int e = 0; e < d; e++)
                            r[e] += r[e + d];
                }

                score[t] += fmaxf(0.f, r[0]);
            }
        }
        if (!(lane % Width)) {
#pragma unroll
            for (int t = 0; t < Rows; t++) {
                if (!t || base + t < total) {
                    float v = score[t] * 0.08838834765f;
                    a.get<float>(3)[base + t] = v;
                    if (total > a.s && (Private || !a.flags))
                        atomicAdd((Private ? bins : a.get<int>(4)) + coarse(__float_as_uint(v)), 1);
                }
            }
        }
    }
    if constexpr (Private) {
        __syncthreads();
        for (int i = tid; i < 512; i += nt) {
            int count = bins[i];
            if (count)
                atomicAdd(a.get<int>(4) + i, count);
        }
    }
}
template <bool Redux = false> D int block_prefix(int v) {
    __shared__ int totals[16];
    int x = inclusive(v);
    if (lane == 31)
        totals[warp] = x;
    __syncthreads();
    if constexpr (Redux) {
        // Each warp needs just the sum of earlier warps, not the
        // inclusive scan of every warp total.
        int shift = __reduce_add_sync(~0u, lane < warp ? totals[lane] : 0);
        __syncthreads();
        return x + shift;
    }
    int t = inclusive(lane < 16 ? totals[lane] : 0);
    int prior = __shfl_sync(~0u, t, max(0, warp - 1));
    __syncthreads();
    return x + (warp ? prior : 0);
}

// The overflow path handles arbitrary distributions, including all-equal
// inputs. It never truncates a histogram bin, even at maximum capacity.
D void overflow_select(const U *score, int n, int *out) {
    __shared__ int counts[256];
    __shared__ U key;
    __shared__ int rank;
    if (!tid) {
        key = 0;
        rank = 512;
    }
    __syncthreads();
    U mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256)
            counts[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += 512) {
            U x = score[i];
            if ((x & mask) == key)
                atomicAdd(counts + ((x >> shift) & 255), 1);
        }
        __syncthreads();
        int v = tid < 256 ? counts[255 - tid] : 0;
        int s = block_prefix(v);
        bool pick = s >= rank && s - v < rank;
        __syncthreads();
        if (pick) {
            rank -= s - v;
            key |= U(255 - tid) << shift;
        }
        __syncthreads();
        mask |= 255u << shift;
    }
    int greater = 0, equal = 512 - rank;
    for (int i = 0; i < n; i += 512) {
        int j = i + tid;
        U x = j < n ? score[j] : 0;
        int v = j >= n ? 0 : x > key ? 1 : x == key ? 65536 : 0;
        int s = block_prefix(v);
        int dst = x > key ? greater + (s & 65535) - 1 : equal + (s >> 16) - 1;
        if (v && dst < 512)
            out[dst] = j;
        __shared__ int count;
        if (tid == 511)
            count = s;
        __syncthreads();
        greater += count & 65535;
        equal += count >> 16;
        __syncthreads();
        if (greater == 512 - rank && equal >= 512)
            break;
    }
}

// Both a local tile and a last-arrival CTA can resume from a known
// prefix. Cache the previous key and rank before the shared prefix scan.
// Its barriers let each reader clear its own bin before publication.
template <bool Redux, int Items>
D void rank_digits(const U (&value)[Items], int n, int first, U mask, U &key, int &needed, int *hist) {
    for (int shift = first; shift >= 0; shift -= 9) {
        U prefix = key;
        int target = needed;
#pragma unroll
        for (int j = 0; j < Items; j++) {
            U v = value[j];
            if ((v & mask) == prefix && j * 512 + tid < n)
                atomicAdd(hist + ((v >> shift) & 511), 1);
        }
        __syncthreads();
        int count = hist[511 - tid];
        int scan = block_prefix<Redux>(count);
        hist[511 - tid] = 0;
        if (scan >= target && scan - count < target) {
            key = prefix | (U(511 - tid) << shift);
            needed = target - scan + count;
        }
        __syncthreads();
        mask = ~0u << shift;
    }
}

// Each thread owns Items scores. All 16 warps publish their ballots
// together and scan the counts once across both items and warps.
// Histograms cover all bits, including zero and identical scores.
template <int Items, bool Refine = false> D void compact_stripes(Args a, int n) {
    U value[Items];
    __shared__ int hist[512], needed;
    __shared__ U key;
    if (!tid) {
        key = 0;
        needed = 512;
    }
    hist[tid] = 0;
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int i = 512 * j + tid;
        value[j] = i < n ? a.get<U>(0)[i] : 0;
    }
    __syncthreads();
    U mask = 0;
    if constexpr (Refine) {
        // The rank can often be determined by a shorter prefix. The
        // saturated end bins contain multiple prefixes, so retain the
        // full pass for those bins.
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (value[j])
                atomicAdd(hist + coarse(value[j]), 1);
        __syncthreads();
        int bin = 511 - tid;
        int count = hist[bin];
        int scan = block_prefix<true>(count);
        hist[bin] = 0;
        if (scan >= 512 && scan - count < 512 && bin > 0 && bin < 511) {
            key = U(bin + 119 * 32) << 18;
            needed = 512 - scan + count;
        }
        // All positive entries and the first (512 - scan) zeroes win.
        // A negative count marks a complete key of zero.
        if (tid == 511 && scan < 512)
            needed = scan - 512;
        __syncthreads();
        if (key)
            mask = ~0u << 18;
    }
    int first = Refine && needed < 0 ? -1 : (mask ? 9 : 27);
    rank_digits<Refine>(value, n, first, mask, key, needed, hist);
    // Strictly greater values precede the threshold ties. The low
    // and high halves each count at most 8192 entries.
    U high[Items], equal[Items];
#pragma unroll
    for (int j = 0; j < Items; j++) {
        high[j] = __ballot_sync(~0u, value[j] > key);
        equal[j] = __ballot_sync(~0u, value[j] == key && j * 512 + tid < n);
        if (!lane)
            hist[j * 16 + warp] = __popc(high[j]) + (__popc(equal[j]) << 16);
    }
    __syncthreads();
    if (Items == 2 && (a.flags & 8)) {
        if (!warp) {
            int count = hist[lane];
            hist[lane] = inclusive(count) - count;
        }
    } else {
        int count = tid < Items * 16 ? hist[tid] : 0;
        hist[tid] = block_prefix<Refine>(count) - count;
    }
    __syncthreads();
    U prior = (1u << lane) - 1;
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int start = hist[j * 16 + warp];
        int dst = value[j] > key ? (start & 65535) + __popc(high[j] & prior)
                                 : 512 - abs(needed) + (start >> 16) + __popc(equal[j] & prior);
        int i = j * 512 + tid;
        if (dst < 512 && i < n && value[j] >= key)
            a.get<int>(2)[dst] = i;
    }
}

template <int Items, int Batch> D void select_short(Args a, int n) {
    if (a.flags & 4)
        compact_stripes<Items, true>(a, n);
    else if constexpr (Batch)
        compact_stripes<Items>(a, n);
    else
        compact_groups<Items>(a);
}

// Let a warp publish its hits directly. Each 512-key tile has its own
// 512-record slice, so even a full bin can never overwrite a neighbor.
// The consumer doesn't touch the payload until the global acquire.
template <int Tiles>
D void publish_pairs(int *scratch, U (&cached)[Tiles], U limit, int n, int blocks, int worker) {
    __shared__ int counts[Tiles][16];
    auto dense = reinterpret_cast<uint2 *>(scratch + 1536);
    U mask[Tiles];
#pragma unroll
    for (int j = 0; j < Tiles; j++) {
        int block = worker * Tiles + j;
        mask[j] = __ballot_sync(~0u, block * 512 + tid < n && cached[j] >= limit);
        if (!lane)
            counts[j][warp] = __popc(mask[j]);
    }
    __syncthreads();
    if (tid < Tiles * 16) {
        int block = worker * Tiles + tid / 16;
        int v = counts[tid / 16][tid % 16];
        int x = v;
#pragma unroll
        for (int k = 1; k < 16; k *= 2) {
            int y = __shfl_up_sync(Tiles == 1 ? 0xffffu : ~0u, x, k, 16);
            if (lane % 16 >= k)
                x += y;
        }
        counts[tid / 16][tid % 16] = x - v;
        if (lane % 16 == 15 && block < blocks)
            scratch[513 + block] = x;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Tiles; j++) {
        if (mask[j] & (1u << lane)) {
            int block = worker * Tiles + j;
            int pos = counts[j][warp] + __popc(mask[j] & ((1u << lane) - 1));
            dense[block * 512 + pos] = make_uint2(block * 512 + tid, cached[j]);
        }
    }
}

// Invert the prefix scan. Assign up to two contiguous output slots per
// thread even when most of the candidates come from a single input tile.
D void gather_pairs(const int *scratch, int end, int hits, int len, int *ids, U *keys) {
    auto dense = reinterpret_cast<const uint2 *>(scratch + 1536);
    __shared__ int lower[512], upper[512];
    lower[tid] = end - hits;
    upper[tid] = end;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int i = tid + 512 * j;
        if (i < len) {
            int l = 0;
#pragma unroll
            for (int k = 256; k; k /= 2)
                if (upper[l + k - 1] <= i)
                    l += k;
            auto item = dense[l * 512 + i - lower[l]];
            ids[i] = item.x;
            keys[i] = item.y;
        }
    }
}

// One warp scans the counts for both 512-item stripes. The two fields
// hold at most 1024 entries apiece. Preserve input order within each
// class, with every strictly greater entry before the threshold ties.
D void write_ballots(Args a, const U (&val)[2], U key, int missing, const int *ids) {
    __shared__ int prior[32];
    U high[2], equal[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        high[j] = __ballot_sync(~0u, val[j] > key);
        equal[j] = __ballot_sync(~0u, val[j] == key);
        if (!lane)
            prior[warp + j * 16] = __popc(high[j]) + 65536 * __popc(equal[j]);
    }
    __syncthreads();
    if (!warp) {
        int v = prior[lane];
        prior[lane] = inclusive(v) - v;
    }
    __syncthreads();
    U lower = (1u << lane) - 1;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int off = prior[warp + j * 16];
        int dst = val[j] > key ? (off & 65535) + __popc(high[j] & lower)
                               : 512 - missing + (off >> 16) + __popc(equal[j] & lower);
        if (val[j] >= key && dst < 512)
            a.get<int>(2)[dst] = ids[j * 512 + tid];
    }
}

// Batch consecutive mask tiles per CTA. Keep the logical mask layout
// unchanged for the last arrival, including a partially populated CTA.
template <int Batch, bool Redux, bool Pairs = false, bool Vote = false> D void select_masks(Args a) {
    constexpr int Tiles = Batch ? Batch : 1;
    int n = (*a.get<int>(1) + 1) / 4;
    int blocks = (n + 511) / 512;
    int workers = (blocks + Tiles - 1) / Tiles;
    if (n <= 512 || cta >= workers)
        return;
    if (n <= a.s) {
        if (!cta) {
            if (n <= 1024)
                select_short<2, Batch>(a, n);
            else if (n <= 2048)
                select_short<4, Batch>(a, n);
            else if (n <= 4096)
                select_short<8, Batch>(a, n);
            else
                select_short<16, Batch>(a, n);
        }
        return;
    }
    // Transpose a linear array of warp ballots. Use all 512 readers
    // when the full grid is live, even across a region boundary.
    int shift = !Pairs && Redux && blocks <= 32 * a.n ? __ffs(a.n) - 1 : 4;
    int columns = 1 << shift;
    auto slot = [=](int w, int block) {
        int r = block * 16 + w;
        return 1024 + 512 * (r & (columns - 1)) + (r >> shift);
    };
    auto scratch = a.get<int>(3);
    auto score = a.get<U>(0);
    U cached[Tiles];
    if constexpr (Batch) {
#pragma unroll
        for (int j = 0; j < Tiles; j++) {
            int i = (cta * Tiles + j) * 512 + tid;
            cached[j] = i < n ? score[i] : 0;
        }
    }
    int c = scratch[511 - tid];
    int s = block_prefix<Redux>(c);
    __shared__ int cut, missing;
    if (s >= 512 && s - c < 512) {
        cut = 511 - tid;
        missing = 512 - s + c;
    }
    __syncthreads();
    if constexpr (Batch) {
        U limit = cut ? U(cut + 119 * 32) << 18 : 0;
        if constexpr (Pairs)
            publish_pairs(scratch, cached, limit, n, blocks, cta);
        else {
#pragma unroll
            for (int j = 0; j < Tiles; j++) {
                int block = cta * Tiles + j;
                U mask = __ballot_sync(~0u, block * 512 + tid < n && cached[j] >= limit);
                if (!lane && block < blocks)
                    scratch[slot(warp, block)] = mask;
            }
        }
    } else {
        int i = cta * 512 + tid;
        U mask = __ballot_sync(~0u, i < n && coarse(score[i]) >= cut);
        if (!lane)
            scratch[slot(warp, cta)] = mask;
    }
    __shared__ int last;
    __syncthreads();
    if (!tid) {
        cuda::atomic_ref<int, cuda::thread_scope_device> done(scratch[512]);
        last = done.fetch_add(1, cuda::memory_order_acq_rel) + 1 == workers;
    }
    __syncthreads();
    if (!last)
        return;
    scratch[tid] = 0;
    if (!tid)
        scratch[512] = 0;
    U masks[16];
    int hits = 0;
    if constexpr (Pairs)
        hits = tid < blocks ? scratch[513 + tid] : 0;
    else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            masks[j] =
                j < columns && tid * columns + j < blocks * 16 ? U(scratch[1024 + j * 512 + tid]) : 0;
            hits += __popc(masks[j]);
        }
    }
    int end = block_prefix<Redux>(hits);
    __shared__ int len, position;
    __shared__ int ids[1024], chosen[512];
    __shared__ U keys[1024];
    if (tid == 511) {
        len = end;
        position = 4 * end - 1;
    }
    __syncthreads();
    if (len > 1024) {
        overflow_select(score, n, a.get<int>(2));
        return;
    }
    if constexpr (Pairs)
        gather_pairs(scratch, end, hits, len, ids, keys);
    else if (hits) {
        int dst = end - hits;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            U bits = masks[j];
            while (bits) {
                ids[dst++] = (tid * columns + j) * 32 + __ffs(bits) - 1;
                bits &= bits - 1;
            }
        }
    }
    __syncthreads();
    // Gather is stable in physical group order. The live list contains
    // every possible winner, including all ties at the boundary.
    if (len == 512) {
        // compact_groups skips the all-live case. Include a low sentinel.
        if (!tid) {
            position = 4 * 513 - 1;
            keys[512] = 0;
        }
    }
    if constexpr (!Pairs)
        for (int j = tid; j < len; j += 512)
            keys[j] = score[ids[j]];
    __syncthreads();

    // The unclamped bin fixes the high bits of the winning key. Only
    // its low 18 bits remain. Two 9-bit passes suffice. Compact all
    // scores above the exact key in input order, followed by ties.
    if (cut > 0 && cut < 511) {
        __shared__ U key;
        if (!tid)
            key = U(cut + 119 * 32) << 18;
        __syncthreads();
        U val[2] = {keys[tid], tid + 512 < len ? keys[tid + 512] : 0};
        if (a.flags & 16) {
            chosen[tid] = 0;
            __syncthreads();
            rank_digits<Redux>(val, len, 9, ~0u << 18, key, missing, chosen);
        } else {
            for (int shift = 9; shift >= 0; shift -= 9) {
                chosen[tid] = 0;
                __syncthreads();
                for (int j = 0; j < 2; j++)
                    if ((val[j] >> (shift + 9)) == (key >> (shift + 9)))
                        atomicAdd(chosen + ((val[j] >> shift) & 511), 1);
                __syncthreads();
                int v = chosen[511 - tid];
                int rank = block_prefix<Redux>(v);
                bool pick = rank >= missing && rank - v < missing;
                __syncthreads();
                if (pick) {
                    key |= U(511 - tid) << shift;
                    missing -= rank - v;
                }
                __syncthreads();
            }
        }
        if constexpr (Vote) {
            write_ballots(a, val, key, missing, ids);
            return;
        }
        int base = 512 - missing, offset = 0;
        __shared__ int count;
        for (int j = 0; j < 2; j++) {
            int v = val[j] > key ? 1 : val[j] == key ? 65536 : 0;
            int rank = block_prefix<Redux>(v);
            if (!j && tid == 511)
                count = rank;
            __syncthreads();
            rank += offset;
            int dst = val[j] > key ? (rank & 65535) - 1 : base + (rank >> 16) - 1;
            if (v && dst < 512)
                a.get<int>(2)[dst] = ids[j * 512 + tid];
            offset = count;
        }
        return;
    }
    Args b = a;
    b.p[0] = keys;
    b.p[1] = &position;
    b.p[2] = chosen;
    compact_groups<2>(b);
    __syncthreads();
    a.get<int>(2)[tid] = ids[chosen[tid]];
}

template <int Batch> D void select_tiles(Args a) {
    if (a.n)
        select_masks<Batch, true>(a);
    else
        select_masks<Batch, false>(a);
}
KERNEL(select_live) {
    select_tiles<0>(a);
}
KERNEL(select_live1) {
    select_tiles<1>(a);
}
KERNEL(select_live2) {
    select_tiles<2>(a);
}
KERNEL(select_live4) {
    select_tiles<4>(a);
}
KERNEL(select_live8) {
    select_tiles<8>(a);
}
KERNEL(select_live16) {
    select_tiles<16>(a);
}

KERNEL(select_live1pairs) {
    select_masks<1, true, true>(a);
}
KERNEL(select_live2pairs) {
    select_masks<2, true, true>(a);
}
KERNEL(select_live4pairs) {
    select_masks<4, true, true>(a);
}
KERNEL(select_live8pairs) {
    select_masks<8, true, true>(a);
}
KERNEL(select_live16pairs) {
    select_masks<16, true, true>(a);
}
KERNEL(select_livescan) {
    select_masks<0, true, false, true>(a);
}
KERNEL(select_live1scan) {
    select_masks<1, true, false, true>(a);
}
KERNEL(select_live2scan) {
    select_masks<2, true, false, true>(a);
}
KERNEL(select_live4scan) {
    select_masks<4, true, false, true>(a);
}
KERNEL(select_live8scan) {
    select_masks<8, true, false, true>(a);
}
KERNEL(select_live16scan) {
    select_masks<16, true, false, true>(a);
}
KERNEL(select_live1votes) {
    select_masks<1, true, true, true>(a);
}
KERNEL(select_live2votes) {
    select_masks<2, true, true, true>(a);
}
KERNEL(select_live4votes) {
    select_masks<4, true, true, true>(a);
}
KERNEL(select_live8votes) {
    select_masks<8, true, true, true>(a);
}
KERNEL(select_live16votes) {
    select_masks<16, true, true, true>(a);
}

KERNEL(histogram) {
    int n = (*a.get<int>(1) + 1) / 4;
    if (n <= max(512, a.s))
        return;
    __shared__ int h[512];
    h[tid] = 0;
    __syncthreads();
    for (int i = idx; i < n; i += gridDim.x * nt) {
        int bucket = coarse(a.get<U>(0)[i]);
        atomicAdd(h + bucket, 1);
    }
    __syncthreads();
    if (h[tid])
        atomicAdd(a.get<int>(2) + tid, h[tid]);
}
