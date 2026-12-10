#pragma once
#include "../inst_donors/norm.cuh"

// Each quad owns four BF16 values per lane of a K16 MMA-B tile. Quads
// distribute successive tiles. One warp retains all its B operands through
// RMS reduction, affine scaling, BF16 rounding and the GEMM mainloop.
namespace inst_dense {
template <int Warps, int Steps> struct RegisterRow {
  static constexpr int banks = (Steps + 7) / 8;
  uint2 x[banks], gamma[banks], normalized[banks];

  __device__ void load(uint2 (&regs)[banks], const BF *src, int warp,
                       int lane) {
#pragma unroll
    for (int bank = 0; bank < banks; ++bank) {
      int step = bank * 8 + lane / 4;
      const auto *pairs = reinterpret_cast<const unsigned *>(src);
      int index = (step * Warps + warp) * 8 + lane % 4;
      regs[bank] =
          step < Steps ? make_uint2(pairs[index], pairs[index + 4]) : uint2{};
    }
  }

  __device__ static __nv_bfloat162 unpack(unsigned word) {
    return __halves2bfloat162(__ushort_as_bfloat16(word),
                              __ushort_as_bfloat16(word >> 16));
  }
  __device__ static unsigned pack(__nv_bfloat162 pair) {
    return unsigned(__bfloat16_as_ushort(pair.x)) |
           (unsigned(__bfloat16_as_ushort(pair.y)) << 16);
  }

  __device__ float sumsq() const {
    float sum = 0.f;
#pragma unroll
    for (int bank = 0; bank < banks; ++bank) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        auto pair = unpack(half ? x[bank].y : x[bank].x);
        float2 v = __bfloat1622float2(pair);
        sum = fmaf(v.x, v.x, sum);
        sum = fmaf(v.y, v.y, sum);
      }
    }
#pragma unroll
    for (int offset = 16; offset; offset /= 2)
      sum += flashinfer::math::shfl_xor_sync(sum, offset);
    return sum;
  }

  template <bool Round>
  __device__ static unsigned affine(unsigned x, unsigned gamma, float inv) {
    auto weight = unpack(gamma);
    float2 v = __bfloat1622float2(unpack(x));
    if constexpr (Round) {
      return pack(__hmul2(__floats2bfloat162_rn(v.x * inv, v.y * inv), weight));
    } else {
      float2 w = __bfloat1622float2(weight);
      return pack(__floats2bfloat162_rn(v.x * inv * w.x, v.y * inv * w.y));
    }
  }

  template <bool Round> __device__ void apply(float inv) {
#pragma unroll
    for (int bank = 0; bank < banks; ++bank) {
      normalized[bank] =
          make_uint2(affine<Round>(x[bank].x, gamma[bank].x, inv),
                     affine<Round>(x[bank].y, gamma[bank].y, inv));
    }
  }

  __device__ uint2 fragment(int step, int lane) const {
    auto pair = normalized[step / 8];
    int source = step % 8 * 4 + lane % 4;
    return make_uint2(__shfl_sync(0xffffffff, pair.x, source),
                      __shfl_sync(0xffffffff, pair.y, source));
  }
};
} // namespace inst_dense
