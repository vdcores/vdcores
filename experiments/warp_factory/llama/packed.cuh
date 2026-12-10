#pragma once

#include <cuda_runtime.h>

namespace packed {

// One fragment holds 16 output rows x 16 input features in the lane order of
// m16n8k16.row.col. Each lane receives four BF162 registers. Common fragments
// cover magnitudes with BF16 exponents 108..123. Exceptional fragments are
// stored verbatim. The main planes have fixed addresses independent of flags.
struct View {
    const uint2 *low;
    const unsigned *codes;
    const int *exceptions;
    const uint4 *fallback;
};

constexpr unsigned base = 0x36363636u;
constexpr unsigned low3 = 0x07070707u;
constexpr unsigned signs = 0x80808080u;

__device__ __forceinline__ uint4 reconstruct(uint2 low, unsigned codes) {
    unsigned hi0 = ((codes & low3) + base) | ((codes << 4) & signs);
    unsigned hi1 = (((codes >> 4) & low3) + base) | (codes & signs);
    return make_uint4(__byte_perm(low.x, hi0, 0x5140), __byte_perm(low.x, hi0, 0x7362),
                      __byte_perm(low.y, hi1, 0x5140), __byte_perm(low.y, hi1, 0x7362));
}

__device__ __forceinline__ uint4 fragment(View weights, int tile, int lane) {
    int exception = weights.exceptions[tile];
    if (exception >= 0)
        return __ldcg(weights.fallback + exception * 32 + lane);
    int i = 32 * tile + lane;
    return reconstruct(__ldcg(weights.low + i), __ldcg(weights.codes + i));
}

// Each exceptional fragment carries the same in-band tag in all 32 lanes.
// Every compact tag collision is sent to verbatim fallback by the encoder.
template <bool interleaved>
__device__ __forceinline__ uint4 inline_fragment(View w, int tile, int lane) {
    int low_idx = tile * (interleaved ? 48 : 32) + lane;
    int code_idx = tile * (interleaved ? 96 : 32) + lane;
    uint2 low = __ldcg(w.low + low_idx);
    unsigned code = __ldcg(w.codes + code_idx);
    if (code == 0xffffffffu)
        return __ldcg(w.fallback + low.x * 32 + lane);
    return reconstruct(low, code);
}
} // namespace packed
