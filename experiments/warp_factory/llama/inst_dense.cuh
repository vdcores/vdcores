#pragma once
#include "packed_packet.cuh"
#include <cuda_bf16.h>
#include <cooperative_groups.h>

namespace inst_dense {
using BF = __nv_bfloat16;
struct BF4 {
    BF v[4];
};
struct BF2 {
    BF v[2];
};

template <int Tiles, int Packets>
__device__ __forceinline__ int packet_address(int tile, int packet) {
    return (tile / Tiles * Packets + packet) * Tiles + tile % Tiles;
}
// Each stored stripe contains four successive MMA fragments. Fewer compute
// groups visit a packet in several waves while retaining its offline layout.
template <int Stripes, int Groups>
struct StripePlacement {
    static_assert(Groups > 0 && Stripes % Groups == 0);
    static constexpr int waves = Stripes / Groups;
    __device__ static int packet(int wave) { return wave / waves; }
    __device__ static int rank(int wave, int group) { return wave % waves * Groups + group; }
    __device__ static int k_tile(int wave, int group, int fragment) {
        return (packet(wave) * 4 + fragment) * Stripes + rank(wave, group);
    }
};
template <int Warps, int Tiles, int Packets>
__device__ __forceinline__ packed_packet::Quartet load_packet(const uint4 *weights, int tile,
                                                              int packet, int warp, int lane) {
    const uint4 *p =
        weights + (packet_address<Tiles, Packets>(tile, packet) * Warps + warp) * 96 + lane;
    return {__ldcg(p), __ldcg(p + 32), __ldcg(p + 64)};
}

// A volatile vector load places the immutable packet in the consuming warp's
// registers before its grid-dependency wait. The MMA subsequently reuses it.
__device__ __forceinline__ uint4 early_vector(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];"
                 : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(ptr) : "memory");
    return v;
}
template<int Warps,int Tiles,int Packets>
__device__ __forceinline__ packed_packet::Quartet early_packet(const uint4* weights,int tile,
                                                               int packet,int warp,int lane) {
    const uint4* p=weights+(packet_address<Tiles,Packets>(tile,packet)*Warps+warp)*96+lane;
    return {early_vector(p), early_vector(p+32), early_vector(p+64)};
}
template<int Warps>
__device__ __forceinline__ float4 reduce_column(float4 first,const float2 (&sm)[Warps][8],int lane) {
    float x=first.x, z=first.z;
#pragma unroll
    for(int i=1;i<Warps;++i) {
        float2 v=sm[i][lane/4];
        x+=v.x;
        z+=v.y;
    }
    return make_float4(x,0,z,0);
}

// Four adjacent lanes consume disjoint K-warp partials for one output row.
template<int Warps>
__device__ __forceinline__ float4 reduce_four_lanes(const float2 (&sm)[Warps][8],int lane) {
    float x=0.f, z=0.f;
#pragma unroll
    for (int i=lane%4; i<Warps; i+=4) {
        float2 v=sm[i][lane/4];
        x+=v.x;
        z+=v.y;
    }
    for (int offset=2; offset; offset/=2) {
        x+=__shfl_down_sync(0xffffffff,x,offset,4);
        z+=__shfl_down_sync(0xffffffff,z,offset,4);
    }
    return make_float4(x,0,z,0);
}

template <int Cols, int Batch, bool Fragments>
__device__ __forceinline__ uint2 load_b(const BF *activation, int k, int lane) {
    if constexpr (Fragments) {
        constexpr int lanes = Batch == 1 ? 4 : 32;
        return reinterpret_cast<const uint2 *>(activation)[k * lanes + lane % lanes];
    } else {
        int token = lane / 4;
        const unsigned *x = reinterpret_cast<const unsigned *>(activation) +
                            (token < Batch ? token : 0) * (Cols / 2) + lane % 4;
        return make_uint2(x[k * 8], x[k * 8 + 4]);
    }
}

__device__ __forceinline__ float4 mma(float4 c, uint4 a, uint2 b) {
    // MMA is a warp collective even when only one output column is live.
    // Keep it at the uniform issue site across divergent sparse-weight repairs.
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    return c;
}

__device__ __forceinline__ float4 add(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

template <int Warps>
__device__ __forceinline__ float4 reduce_warps(float4 v, const float4 (&shared)[Warps][32],
                                               int lane) {
#pragma unroll
    for (int i = 1; i < Warps; ++i)
        v = add(v, shared[i][lane]);
    return v;
}

template <typename T>
__device__ __forceinline__ T get4(const T *src, int row, int token, int width, int batch) {
    return token < batch ? src[token * width + row] : T{};
}

template <int Rows, int Batch>
__device__ __forceinline__ BF4 load_round(const BF *tiles, int tile, int lane) {
    int row = tile * 16 + lane / 4, token = (lane % 4) * 2;
    return {{get4(tiles, row, token, Rows, Batch), get4(tiles, row, token + 1, Rows, Batch),
             get4(tiles, row + 8, token, Rows, Batch),
             get4(tiles, row + 8, token + 1, Rows, Batch)}};
}
template <int Rows, int Batch>
__device__ __forceinline__ float4 load_partial(const float *partial, int split, int tile,
                                               int lane) {
    const float *src = partial + split * Rows * Batch;
    int row = tile * 16 + lane / 4, token = (lane % 4) * 2;
    return make_float4(get4(src, row, token, Rows, Batch), get4(src, row, token + 1, Rows, Batch),
                       get4(src, row + 8, token, Rows, Batch),
                       get4(src, row + 8, token + 1, Rows, Batch));
}

template <int Rows, int Batch>
__device__ __forceinline__ void store_partial(float *partial, float4 v, int split, int tile,
                                              int lane) {
    int row = tile * 16 + lane / 4, token = (lane % 4) * 2;
    float *base = partial + split * Rows * Batch + row;
    if (token < Batch) {
        base[token * Rows] = v.x;
        base[token * Rows + 8] = v.z;
    }
    if (token + 1 < Batch) {
        base[(token + 1) * Rows] = v.y;
        base[(token + 1) * Rows + 8] = v.w;
    }
}

__device__ __forceinline__ BF4 round4(float4 v) {
    return {{__float2bfloat16_rn(v.x), __float2bfloat16_rn(v.y), __float2bfloat16_rn(v.z),
             __float2bfloat16_rn(v.w)}};
}

template <int Rows, int Batch>
__device__ __forceinline__ BF4 add_residual(BF4 a, const BF *src, int tile, int lane) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int token = 2 * (lane % 4) + j % 2;
        if (token < Batch)
            a.v[j] = __hadd(a.v[j], src[token * Rows + 16 * tile + lane / 4 + 8 * (j / 2)]);
    }
    return a;
}

__device__ __forceinline__ float2 silu(BF4 values) {
    float x = float(values.v[0]), y = float(values.v[1]);
    return make_float2(x / (1 + expf(-x)), y / (1 + expf(-y)));
}

__device__ __forceinline__ BF2 gate_mul(float2 activated, BF4 values) {
    return {{__float2bfloat16_rn(activated.x * float(values.v[2])),
             __float2bfloat16_rn(activated.y * float(values.v[3]))}};
}

template <int Width, int Batch, bool Fragments>
__device__ __forceinline__ void store_word(BF *dst, int token, int row, BF value) {
    if constexpr (Fragments) {
        if (Batch == 1 && token != 0)
            return;
        constexpr int lanes = Batch == 1 ? 4 : 32;
        int k = ((row / 16 * lanes + token * 4 + row % 8 / 2) * 4 + 2 * ((row % 16) / 8) + row % 2);
        dst[k] = token < Batch ? value : __float2bfloat16_rn(0);
    } else if (token < Batch)
        dst[token * Width + row] = value;
}

template <int Rows, int Batch, bool Fragments>
__device__ __forceinline__ void store(BF *dst, BF4 values, int tile, int lane) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
        store_word<Rows, Batch, Fragments>(dst, (lane % 4) * 2 + j % 2,
                                           tile * 16 + lane / 4 + 8 * (j / 2), values.v[j]);
}

template <int Rows, int Batch, bool Fragments>
__device__ __forceinline__ void store(BF *dst, BF2 values, int tile, int lane) {
#pragma unroll
    for (int j = 0; j < 2; ++j)
        store_word<Rows / 2, Batch, Fragments>(dst, (lane % 4) * 2 + j, tile * 8 + lane / 4,
                                               values.v[j]);
}
} // namespace inst_dense
