// Instructions used by the Qwen4 flow emitter. Each worker owns a physical CTA.
// Single-use counters are private to one phase of one stream-ordered launch.
#include <cooperative_groups.h>
#include <cuda/atomic>
using Counter = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;

// A PDL announcement permits the next grid to start its independent work.
// Only the existing wait_in() makes a dependent input readable. Retiming
// never moves a wait or advances the original announcement.
template <int Slot, int Here> D void announce(Args a) {
    static_assert(Slot >= 0 && Slot <= 4);
    if constexpr (Slot == Here)
        start(a);
}

D void rendezvous(unsigned *arrival) {
    __syncthreads();
    if (!threadIdx.x) {
        Counter a(*arrival);
        if (a.fetch_add(1, cuda::memory_order_acq_rel) + 1 == gridDim.x)
            a.store(0, cuda::memory_order_release);
        else
            while (a.load(cuda::memory_order_acquire))
                __nanosleep(32);
    }
    __syncthreads();
}

D bool last_arrival(unsigned *arrival) {
    __shared__ int last;
    __syncthreads();
    if (!threadIdx.x) {
        Counter a(*arrival);
        last = a.fetch_add(1, cuda::memory_order_acq_rel) + 1 == gridDim.x;
        if (last)
            a.store(0, cuda::memory_order_release);
    }
    __syncthreads();
    return last;
}

// A separate live cursor per ready range. Each participating CTA takes one
// terminal ticket. The final terminal ticket resets the queue for later replay.
D int claim(unsigned *cursor, int chunks, int workers) {
    __shared__ int ticket;
    __syncthreads();
    if (!threadIdx.x) {
        Counter c(*cursor);
        ticket = c.fetch_add(1, cuda::memory_order_relaxed);
        if (ticket + 1 == chunks + workers)
            c.store(0, cuda::memory_order_relaxed);
    }
    __syncthreads();
    return ticket;
}

// Each fragment is a collection of 256-column warp packets. The scheduler
// controls issue independently from dot and reduction, including across cuts.
template <int Columns, int Streams = 1> struct Fragments {
    uint4 w[Streams][Columns / 256];
    D void issue(const B *weights, int row, int pitch) {
#pragma unroll
        for (int c = 0; c < Streams; ++c)
#pragma unroll
            for (int j = 0; j < Columns / 256; ++j)
                w[c][j] = load(weights + (row + c * pitch) * Columns + lane * 8 + j * 256);
    }
    D float dot(const B *x, int c = 0) const {
        float r = 0;
#pragma unroll
        for (int j = 0; j < Columns / 256; ++j)
            r += dot8(w[c][j], load(x + lane * 8 + j * 256));
        return sum(r);
    }
};

// Vary stream ownership independently from reduction width. No floating
// point reassociation, including the final four-stream accumulation.
template <int S> D void mix_dot(Args a, const Fragments<256, S> &f, int rank) {
    constexpr int teams = 4 / S;
    int i = rank / teams;
    int row = (rank % teams) * S * 2048 + i;
    __shared__ float partial[128];
    float v = 0;
#pragma unroll
    for (int c = 0; c < S; ++c) {
        float r = f.dot(a.get(1), c);
        if (!lane) {
            float z = b(float(a.get(2)[row + 2048 * c]) * b(sig(b(r))));
            if constexpr (teams == 1)
                v += z;
            else
                partial[warp * S + c] = z;
        }
    }
    if constexpr (teams > 1) {
        asm volatile("bar.sync 1, %0;" ::"r"(a.flags >> 8) : "memory");
        if (!lane && !(warp % teams)) {
#pragma unroll
            for (int c = 0; c < 4; ++c)
                v += partial[warp * S + c];
        }
    }
    if (!lane && !(warp % teams))
        a.get(3)[i] = B(v * .25f);
}

template <int Cols, int Parts> D void split_dot(Args a, const Fragments<Cols> &f, int rank) {
    int row = rank / Parts;
    float x = f.dot(a.get(1) + (rank % Parts) * Cols);
    if constexpr (Parts > 1) {
        __shared__ float v[32];
        if (!lane)
            v[warp] = x;
        asm volatile("bar.sync 1, %0;" ::"r"(a.flags >> 8) : "memory");
        if (!lane && !(warp % Parts)) {
            float z = 0;
#pragma unroll
            for (int i = 0; i < Parts; ++i)
                z += v[warp + i];
            store_row<Cols * Parts>(a, row, z);
        }
    } else if (!lane)
        store_row<Cols>(a, row, x);
}

// All producer threads release their tile before the leader contributes.
// Only the final arriving CTA executes the successor. No CTA spins here.
D bool publish_tile(unsigned *counter, int fanin) {
    __shared__ int ready;
    __syncthreads();
    if (!threadIdx.x) {
        Counter arrived(*counter);
        ready = arrived.fetch_add(1, cuda::memory_order_acq_rel) + 1 == fanin;
        if (ready)
            arrived.store(0, cuda::memory_order_release);
    }
    __syncthreads();
    return ready;
}

// The existing packet codec covers four 8-BF16 loads. Here the rank is
// the low bit of a K step. Row-major indexing preserves the scalar dot tree.
template <unsigned Base>
D uint4 restore_fragment(const packed_packet::Quartet &v, const uint4 *repairs, int part) {
    uint4 lo = part < 2 ? v.low01 : v.low23;
    uint2 d = part & 1 ? make_uint2(lo.z, lo.w) : make_uint2(lo.x, lo.y);
    unsigned c = part == 0 ? v.codes.x : part == 1 ? v.codes.y : part == 2 ? v.codes.z : v.codes.w;
    if (c == 0xffffffffu)
        return __ldcg(repairs + d.x * 32 + lane);
    auto hi0 = ((c & packed::low3) + Base) | ((c << 4) & packed::signs);
    auto hi1 = (((c >> 4) & packed::low3) + Base) | (c & packed::signs);
    return make_uint4(__byte_perm(d.x, hi0, 0x5140), __byte_perm(d.x, hi0, 0x7362),
                      __byte_perm(d.y, hi1, 0x5140), __byte_perm(d.y, hi1, 0x7362));
}

template <int Read> D uint4 weight_packet(const uint4 *p) {
    if constexpr (Read == 1)
        return __ldcs(p);
    if constexpr (Read == 2) {
        uint4 v;
        asm("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
        return v;
    }
    return *p;
}

template <int Parts, unsigned Base, bool Early, int Stage = 0, int Span = 0, int Map = 0, int Read = 0,
          int Send = 0>
D void packet_dot(Args a, int rank = blockIdx.x * (blockDim.x / 32) + warp) {
    // Two streams are independent of the incoming activation. Limit
    // their register lifetimes separately, including across a launch.
    // Distribute the scalar tail separately from the producing matrix rows.
    // Each Span-warp team owns Span/2 rows with four residual streams each.
    constexpr int Rows = Span ? Span / 2 : 1;
    int local = Span ? tid % (Rows * 64) : 0;
    int base = Span ? warp / (2 * Rows) * Rows : 0;
    int channel = Map == 0 ? local / Rows : Map == 1 ? local % 4 : (warp % 2) * 2 + lane;
    int row = base + (Map == 0 ? local % Rows : Map == 1 ? local / 4 : warp / 2 % Rows);
    int index = rank / 2 - warp / 2 + row + 2048 * channel;
    bool take = Map == 2 ? lane < 2 : local < Rows * 4;
    float old_value, factor;
    B h[4], coeff[4];
    if constexpr (Span) {
        if (take) {
            if constexpr (Stage & 1)
                old_value = float(a.get(3)[index]);
            if constexpr (Stage & 2)
                factor = float(a.get(4)[256 + channel]);
        }
    } else if constexpr (Stage) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
            if constexpr (Stage & 1)
                h[r] = a.get(3)[rank / 2 + 2048 * r];
            if constexpr (Stage & 2)
                coeff[r] = a.get(4)[256 + r];
        }
    }
    announce<Send, 1>(a);
    packed_packet::Quartet parts[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
        if constexpr (!Read)
            parts[i] = packed_packet::load<2>(a.get<uint4>(9), rank, 1, 0, i, lane);
        else {
            auto ptr = a.get<uint4>(9) + (rank * 2 + i) * 96 + lane;
            parts[i] = {weight_packet<Read>(ptr), weight_packet<Read>(ptr + 32),
                        weight_packet<Read>(ptr + 64)};
        }
    announce<Send, 2>(a);
    // The issue-to-consume dependency can be placed on either side of
    // unpacking. All escapes address immutable weight records.
    if constexpr (!Early)
        wait_in(a);
    uint4 w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        w[i] = restore_fragment<Base>(parts[i % 2], a.get<uint4>(10), i / 2);
    if constexpr (Early)
        wait_in(a);
    announce<Send, 3>(a);
    const B *input = a.get(1) + (rank % Parts) * 2048;
    float x = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x += dot8(w[i], load(input + lane * 8 + i * 256));
    }
    announce<Send, 4>(a);
    x = sum(x);
    if constexpr (Parts == 2) {
        __shared__ float partial[32];
        if (!lane)
            partial[warp] = x;
        if constexpr (Span) {
            if (Span == blockDim.x / 32)
                __syncthreads();
            else
                asm volatile("bar.sync %0, %1;" ::"r"(warp / Span), "n"(Span * 32) : "memory");
            if (take) {
                float y = b(partial[2 * row] + partial[2 * row + 1]);
                if constexpr (!(Stage & 1))
                    old_value = float(a.get(3)[index]);
                if constexpr (!(Stage & 2))
                    factor = float(a.get(4)[256 + channel]);
                a.get(3)[index] = B(old_value + b(y * factor));
            }
            return;
        }
        __syncthreads();
        if (!lane && !(warp % 2)) {
            float out = partial[warp] + partial[warp + 1];
            if constexpr (Stage) {
                float y = b(out);
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    int j = rank / 2 + 2048 * r;
                    float old = float((Stage & 1) ? h[r] : a.get(3)[j]);
                    float f = float((Stage & 2) ? coeff[r] : a.get(4)[256 + r]);
                    a.get(3)[j] = B(old + b(y * f));
                }
            } else
                store_row<4096>(a, rank / 2, out);
        }
    } else if (!lane)
        store_row<2048>(a, rank, x);
}

// Duplicate cheap producers across residual streams to eliminate a global
// materialization. Thread i owns channels i+256j in the norm reduction.
D void local_reduce(Args a, Args norm) {
    start(norm);
    float x[8], r = 0;
    int group = blockIdx.x, base = group * 2048;
    float scale = float(a.get(5)[256 + group]);
#pragma unroll
    for (int z = 0; z < 8; ++z) {
        int i = tid + 256 * z;
        float s = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            s += b(float(a.get(0)[j * 2048 + i]) * float(a.get(1)[j]));
        float y = b(b(s) + b(float(a.get(2)[i]) * float(a.get(1)[8])));
        x[z] = b(float(a.get(4)[base + i]) + b(y * scale));
        a.get(4)[base + i] = B(x[z]);
        r += x[z] * x[z];
    }
    r = rsqrtf(blocksum(norm, r) / 2048 + 1.e-6f);
#pragma unroll
    for (int z = 0; z < 8; ++z) {
        int i = base + tid + 256 * z;
        norm.get(2)[i] = B(x[z] * r * (1.f + float(norm.get(1)[i])));
    }
}

// Lexicographic (BF16, -id) reduction. Preserve ascending ids for ties,
// including a pair of differently signed zeros.
D U rank_bits(B score, int id) {
    U x = __bfloat16_as_ushort(score);
    if (x == 32768)
        x = 0;
    x ^= (x & 32768) ? 65535 : 32768;
    return (x << 8) | (255 - id);
}
D U rank_key(const B *scores, int id) {
    return rank_bits(scores[id], id);
}
// A private projection can expose rank bits directly in the vacated
// high rows, retaining the original scalar needed for the side weight.
template <bool Encoded = false> D void run_ordered(Args a) {
    U keys[8];
    __shared__ float selected[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int id = i * 32 + lane;
        keys[i] = Encoded ? a.get<U>(0)[256 + id] : rank_key(a.get(0), id);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        U val = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            val = max(val, keys[j]);
        U win = __reduce_max_sync(~0u, val);
        if (!lane) {
            a.get<int>(1)[i] = 255 - (win & 255);
            U x = win >> 8;
            selected[i] = float(__ushort_as_bfloat16(x ^ ((x & 32768) ? 32768 : 65535)));
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (keys[j] == win)
                keys[j] = 0;
    }
    __syncwarp();
    float p = lane < 8 ? __expf(selected[lane] - selected[0]) : 0;
    float den = sum(p);
    if (lane < 8)
        a.get(2)[lane] = B(p / den);
    if (!lane)
        a.get(2)[8] = B(sig(float(a.get(0)[256])));
}

D void run_ordered_join(Args a) {
    if (!a.k) {
        if (!warp)
            run_ordered(a);
    } else
        run_dispatch(a);
}

// Virtual warp runs are independent of load ownership. A warp can issue
// loads only, compute only, or do both. A slot stays live until every read
// from it has completed. The split-K reduction order is fixed.
template <int Cols, int Parts, int Compute, int Load, int Offset, int Slots, int Rounds>
D void run_staged(Args a) {
    constexpr int chunks = Cols / 256;
    __shared__ uint4 stage[Slots][Compute][chunks][32];
    __shared__ float partial[Compute];
    start(a);
    auto enqueue = [&](int r) {
        if (warp >= Offset && warp < Offset + Load) {
#pragma unroll
            for (int i = warp - Offset; i < Compute * chunks; i += Load) {
                int row = blockIdx.x * Compute + r * gridDim.x * Compute + i / chunks;
                auto src = a.get(0) + row * Cols + i % chunks * 256 + lane * 8;
                U dst = __cvta_generic_to_shared(&stage[r % Slots][i / chunks][i % chunks][lane]);
                asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::"r"(dst), "l"(src) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    };
#pragma unroll
    for (int r = 0; r < Slots; r++)
        enqueue(r);
    wait_in(a);
#pragma unroll
    for (int r = 0; r < Rounds; r++) {
        if (warp >= Offset && warp < Offset + Load) {
            if constexpr (Slots == 1)
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            else if (r + 1 < Rounds)
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            else
                asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        int row = blockIdx.x * Compute + r * gridDim.x * Compute + warp;
        if (warp < Compute) {
            Fragments<Cols> frag;
#pragma unroll
            for (int j = 0; j < chunks; j++)
                frag.w[0][j] = stage[r % Slots][warp][j][lane];
            float v = frag.dot(a.get(1) + (warp % Parts) * Cols);
            if (!lane) {
                if constexpr (Parts == 1)
                    store_row<Cols>(a, row, v);
                else
                    partial[warp] = v;
            }
        }
        __syncthreads();
        if constexpr (Parts > 1) {
            if (warp < Compute && warp % Parts == 0 && !lane) {
                float v = 0;
#pragma unroll
                for (int j = 0; j < Parts; j++)
                    v += partial[warp + j];
                store_row<Parts * Cols>(a, row / Parts, v);
            }
        }
        if (r + Slots < Rounds)
            enqueue(r + Slots);
    }
}
