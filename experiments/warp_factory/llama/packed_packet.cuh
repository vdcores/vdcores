#pragma once
#include "packed.cuh"

namespace packed_packet {
struct Quartet {
    uint4 low01;
    uint4 low23;
    uint4 codes;
};

// tile is the 16-row output tile. Logical K fragment k of its warp has
// packet=k/(4*kw), rank=k%kw, sub=(k/kw)%4. Each K fragment covers 16 values.
template <int kw>
__device__ __forceinline__ Quartet load(const uint4 *stream, int tile, int packets_per_tile,
                                        int packet, int rank, int lane) {
    int i = ((tile * packets_per_tile + packet) * kw + rank) * 96 + lane;
    return {__ldcg(stream + i), __ldcg(stream + i + 32), __ldcg(stream + i + 64)};
}

// Keep sub compile-time constant via an unrolled four-step consumer.
__device__ __forceinline__ uint4 fragment(const Quartet &v, const uint4 *fallback, int sub,
                                          int lane) {
    uint4 lo = sub < 2 ? v.low01 : v.low23;
    uint2 data = (sub & 1) ? make_uint2(lo.z, lo.w) : make_uint2(lo.x, lo.y);
    unsigned code = sub == 0 ? v.codes.x : sub == 1 ? v.codes.y : sub == 2 ? v.codes.z : v.codes.w;
    return code == 0xffffffffu ? __ldcg(fallback + data.x * 32 + lane)
                               : packed::reconstruct(data, code);
}
} // namespace packed_packet
