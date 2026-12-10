#pragma once

#include <cute/arch/mma_sm80.hpp>
#include <cute/tensor.hpp>

namespace row_tasks {

// Four independent m16n8 warps cover the same 64 rows as one warpgroup.
// Each lane owns the same four FP32 accumulators per eight output columns,
// so the projection epilogues and attention softmax can share their layout.
__device__ inline void group_sync();

template<class Fragment>
__device__ __forceinline__ void row_mma_fence(Fragment &fragment) {
#if !DAE_ROW_MMA
  cute::warpgroup_fence_operand(fragment);
#endif
}

__device__ __forceinline__ void row_mma_arrive() {
#if !DAE_ROW_MMA
  cute::warpgroup_arrive();
#endif
}

template<bool ReuseStage = true>
__device__ __forceinline__ void row_mma_finish() {
#if DAE_ROW_MMA
  // All warps must finish reading before the issuing warp reuses a TMA stage.
  if constexpr (ReuseStage) group_sync();
#else
  cute::warpgroup_commit_batch();
  cute::warpgroup_wait<0>();
#endif
}

#if DAE_ROW_MMA
template<bool Registers, class A, class B, class C>
__device__ __forceinline__ void warp_mma(const A &a, const B &b, C &c) {
  using namespace cute;
  constexpr bool half = sizeof(typename B::value_type) == 2;
  constexpr int K = decltype(size<1>(b))::value;
  constexpr int N = decltype(size<0>(b))::value;
  constexpr int step = half ? 16 : 8;
  const int lane = threadIdx.x % 32;
  const int warp_row = (threadIdx.x % 128) / 32 * 16;
  constexpr int bytes = sizeof(typename B::value_type);
  constexpr int pitch = K * bytes < 128 ? K * bytes : 128;
  constexpr int panel_k = pitch / bytes;
  static_assert(N % 16 == 0 && K % step == 0);
  // The high address bits select a row/panel, the low swizzled bits select
  // its 16-byte segment. Consecutive K steps toggle just these segment bits.
  uint32_t addr_a = 0;
  if constexpr (!Registers)
    addr_a = __cvta_generic_to_shared(&a(warp_row + lane % 16, (lane / 16) * (step / 2)));
  uint32_t addr_b = __cvta_generic_to_shared(&b(lane % 8 + (lane / 16) * 8, (lane / 8 % 2) * (step / 2)));
  using Op = conditional_t<half, SM80_16x8x16_F32F16F16F32_TN, SM80_16x8x8_F32TF32TF32F32_TN>;
#pragma unroll
  for (int k = 0; k < K; k += step) {
    uint32_t lhs[4];
    if constexpr (Registers) {
      auto words = recast<uint32_t>(a);
#pragma unroll
      for (int i = 0; i < 4; ++i) lhs[i] = words(4 * (k / step) + i);
    } else {
      uint32_t address = (addr_a ^ ((k % panel_k) * bytes)) + (k / panel_k) * 64 * pitch;
      asm("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
          : "=r"(lhs[0]), "=r"(lhs[1]), "=r"(lhs[2]), "=r"(lhs[3]) : "r"(address) : "memory");
    }
#pragma unroll
    for (int n = 0; n < N; n += 16) {
      uint32_t rhs[4];
      uint32_t address = (addr_b ^ ((k % panel_k) * bytes)) + (k / panel_k) * N * pitch + n * pitch;
      asm("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
          : "=r"(rhs[0]), "=r"(rhs[1]), "=r"(rhs[2]), "=r"(rhs[3]) : "r"(address) : "memory");
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int j = n / 2 + 4 * i;
        Op::fma(c(j), c(j + 1), c(j + 2), c(j + 3), lhs[0], lhs[1], lhs[2], lhs[3],
                rhs[2 * i], rhs[2 * i + 1], c(j), c(j + 1), c(j + 2), c(j + 3));
      }
    }
  }
}
#endif

template<bool Registers = false, class MMA, class Thr, class A, class B, class C>
__device__ __forceinline__ void row_gemm(const MMA &mma, const Thr &thr, const A &a, const B &b, C &c) {
#if DAE_ROW_MMA
  warp_mma<Registers>(a, b, c);
#else
  if constexpr (Registers)
    cute::gemm(mma, c, a, thr.partition_fragment_B(b), c);
  else
    cute::gemm(mma, c, thr.partition_fragment_A(a), thr.partition_fragment_B(b), c);
#endif
}

} // namespace row_tasks
