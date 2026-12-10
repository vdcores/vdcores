#pragma once
#include "../inst_misc.cuh"
#include "inst_dense.cuh"

namespace inst_dense {
// One lane has two token columns for each of its top/bottom register rows.
// Ordering matches the separate ATen-style argmax instruction exactly.
template <int Width> __device__ __forceinline__ uint2 argmax_load(BF4 v, int tile, int lane) {
    unsigned pair[2]{};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned local = lane / 4 + (j / 2) * 8;
        if (tile * 16 + local < Width) {
            unsigned code = (warp_inst::order(v.v[j]) << 16) | (0xffffu - local);
            pair[j % 2] = max(pair[j % 2], code);
        }
    }
    return make_uint2(pair[0], pair[1]);
}
__device__ __forceinline__ uint2 argmax_rows(uint2 v) {
#pragma unroll
    for (int offset = 16; offset >= 4; offset /= 2) {
        v.x = max(v.x, __shfl_down_sync(0xffffffff, v.x, offset));
        v.y = max(v.y, __shfl_down_sync(0xffffffff, v.y, offset));
    }
    return v;
}
template <int Tiles, int Batch, int Width>
__device__ __forceinline__ void argmax_publish(uint2 v, unsigned long long *dst, int tile,
                                               int lane) {
    if (lane >= 4)
        return;
    int token = 2 * lane;
    if (token < Batch)
        dst[token * Tiles + tile] = tile*16 < Width ? warp_inst::global_pair<16>(v.x, tile) : 0;
    if (token + 1 < Batch)
        dst[(token + 1) * Tiles + tile] = tile*16 < Width ? warp_inst::global_pair<16>(v.y, tile) : 0;
}
} // namespace inst_dense
