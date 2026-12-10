#pragma once
#include "inst_dense.cuh"
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <flashinfer/cp_async.cuh>

namespace inst_dense {
namespace gmma = cute::SM90::GMMA;
namespace copy_async = flashinfer::cp_async;

// In the INTERLEAVE layout each 16-byte vector is one token's eight K values.
// With one live token the unused N columns can alias the next K vector. Seven
// initialized guard vectors cover the final descriptor's unused columns.
template <int Cols, int Batch, bool Fragments, bool FromShared>
__device__ void stage_activation(uint4 *sm, const BF *src, int tid,
                                 int threads) {
  constexpr int stride = Batch == 1 ? 1 : 8;
  constexpr int active = Cols / 8 * stride;
  for (int i = tid; i < active + (Batch == 1 ? 7 : 0); i += threads) {
    int token = i % stride, k = (i / stride) * 8;
    if (i >= active || token >= Batch) {
      sm[i] = make_uint4(0, 0, 0, 0);
    } else if constexpr (Fragments) {
      uint4 word;
      auto dst = reinterpret_cast<unsigned *>(&word);
      constexpr int lanes = Batch == 1 ? 4 : 32;
      const auto *pairs = reinterpret_cast<const unsigned *>(src);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        dst[j] = pairs[((k / 16 * lanes + token * 4 + j) * 2) + k % 16 / 8];
      sm[i] = word;
    } else if constexpr (FromShared) {
      sm[i] = reinterpret_cast<const uint4 *>(src + token * Cols + k)[0];
    } else {
      copy_async::load<128, copy_async::PrefetchMode::kPrefetch>(
          sm + i, reinterpret_cast<const uint4 *>(src + token * Cols + k));
    }
  }
}

template <int Batch>
__device__ __forceinline__ uint64_t b_descriptor(const uint4 *sm, int k_tile) {
  constexpr int stride = Batch == 1 ? 1 : 8;
  unsigned addr = __cvta_generic_to_shared(sm + k_tile * 2 * stride);
  return uint64_t((addr >> 4) & 0x3fff) | (uint64_t(stride) << 16);
}

// Constrain the compiler's operand lifetimes across the asynchronous issue
// group.
template <class FourRegisters>
__device__ __forceinline__ void wg_operand(FourRegisters &r) {
  cute::warpgroup_fence_operand(r.x);
  cute::warpgroup_fence_operand(r.y);
  cute::warpgroup_fence_operand(r.z);
  cute::warpgroup_fence_operand(r.w);
}
__device__ __forceinline__ void gmma_rs(uint4 a, uint64_t desc, float4 &c) {
  gmma::MMA_64x8x16_F32BF16BF16_RS<gmma::Major::K, gmma::Major::K>::fma(
      a.x, a.y, a.z, a.w, desc, c.x, c.y, c.z, c.w);
}
} // namespace inst_dense
