#pragma once

#include <cuda/atomic>
#include <mma.h>
#include <cute/tensor.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <math_constants.h>

namespace row_tasks {

// One TMA-loaded descriptor per task. The remainder of its shared allocation
// is private tile scratch. Python's row_tasks.py packs this 160-byte ABI.
struct alignas(16) Task {
  int *before, *after;
  void *p[10];
  int a[16];

  template <class T = float> __device__ T *ptr(int i) const { return static_cast<T *>(p[i]); }
};
static_assert(sizeof(Task) == 160);

__device__ inline void group_sync() { __sync_compute_group(128); }

__device__ inline float warp_sum(float x) {
#pragma unroll
  for (int delta = 16; delta; delta >>= 1)
    x += __shfl_xor_sync(0xffffffff, x, delta);
  return x;
}

__device__ inline float projection_output(const Task &t, float value, int col) {
  value += t.p[2] ? t.ptr(2)[col] : 0.f;
  if (t.a[8] == 1)
    return fmaxf(0.f, value);
  if (t.a[8] == 2)
    return 0.5f * value * (1.f + erff(value * 0.7071067811865475f));
  return value;
}

__device__ inline void linear_unaligned(const Task &t, float *shared) {
  using namespace nvcuda;
  using namespace wmma;
  int batches = t.a[0], rows = t.a[1], k = t.a[2], n = t.a[3];
  int xb = t.a[4], xr = t.a[5], yb = t.a[6], yr = t.a[7];
  constexpr int M = 32, N = 64, K = 32;
  const int tid = threadIdx.x, warp = tid / 32;
  float *sa = shared, *sw = sa + M * K;
  int mt = (rows + M - 1) / M, nt = (n + N - 1) / N;
  for (int tile = blockIdx.x; tile < batches * mt * nt; tile += gridDim.x) {
    int b = tile / (mt * nt), m0 = tile / nt % mt * M, n0 = tile % nt * N;
    fragment<accumulator, 16, 16, 8, float> acc[2];
    for (auto &f : acc)
      fill_fragment(f, 0.f);
    for (int k0 = 0; k0 < k; k0 += K) {
      for (int i = tid; i < M * K; i += 128) {
        int row = m0 + i / K, col = k0 + i % K;
        sa[i] = row < rows && col < k ? __float_to_tf32(t.ptr(0)[b * xb + row * xr + col]) : 0;
      }
      for (int i = tid; i < N * K; i += 128) {
        int row = n0 + i / K, col = k0 + i % K;
        sw[i] = row < n && col < k ? __float_to_tf32(t.ptr(1)[row * k + col]) : 0;
      }
      group_sync();
#pragma unroll
      for (int j = 0; j < K; j += 8) {
        fragment<matrix_a, 16, 16, 8, precision::tf32, row_major> a;
        load_matrix_sync(a, sa + (warp / 2) * 16 * K + j, K);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          fragment<matrix_b, 16, 16, 8, precision::tf32, col_major> w;
          load_matrix_sync(w, sw + ((warp % 2) * 32 + h * 16) * K + j, K);
          mma_sync(acc[h], a, w, acc[h]);
        }
      }
      group_sync();
    }
    for (int h = 0; h < 2; ++h)
      store_matrix_sync(shared + (warp / 2) * 16 * N + (warp % 2) * 32 + h * 16, acc[h], N,
                        mem_row_major);
    group_sync();
    for (int i = tid; i < M * N; i += 128) {
      int row = m0 + i / N, col = n0 + i % N;
      if (row < rows && col < n) {
        t.ptr(3)[b * yb + row * yr + col] = projection_output(t, shared[i], col);
      }
    }
    group_sync();
  }
}

__device__ inline void load_operand_pair(const Task &t, float *tile, uint64_t *barrier, int batch,
                                         int row, int col, int depth) {
  constexpr int values = 64 * 32;
  cute::set_barrier_transaction_bytes(*barrier, 2 * values * sizeof(float));
  constexpr uint64_t hint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
  cute::SM90_TMA_LOAD_3D::copy(t.p[4], barrier, hint, tile, depth, row, batch);
  cute::SM90_TMA_LOAD_2D::copy(t.p[5], barrier, hint, tile + values, depth, col);
}

// Each pair of 128-byte swizzled TMA tiles feeds a 64 x 64 TF32 WGMMA.
// Load the next pair into the other buffer before consuming the current one.
__device__ inline void linear_tma(const Task &t, float *scratch) {
  using namespace cute;
  using Atom = SM90_64x64x8_F32TF32TF32_SS_TN<>;
  constexpr int width = 64, depth = 32, values = width * depth;
  auto layout = tile_to_shape(GMMA::Layout_K_SW128_Atom<tfloat32_t>{}, Shape<_64, _32>{});
  auto mma = make_tiled_mma(MMA_Atom<Atom>{});
  auto thr = mma.get_slice(threadIdx.x);
  auto coords = make_identity_tensor(Shape<_64, _64>{});
  auto coords_c = thr.partition_C(coords);
  auto accum = thr.partition_fragment_C(coords);
  auto *bar = reinterpret_cast<uint64_t *>(scratch);
  // Allocation starts on an 8 KiB boundary. SW128 requires a known swizzle origin.
  float *tiles = reinterpret_cast<float *>(reinterpret_cast<char *>(scratch) + 1024 - sizeof(Task));
  int rows = t.a[1], k = t.a[2], n = t.a[3], mt = (rows + 63) / 64, nt = (n + 63) / 64;
  int phase[2] = {};
  if (threadIdx.x == 0) {
    if (t.p[9]) {
      // A persistent grid can see a new tensor map at the same mailbox address.
      asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"(t.p[4]) : "memory");
      asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"(t.p[5]) : "memory");
    }
    initialize_barrier(bar[0]);
    initialize_barrier(bar[1]);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  group_sync();
  for (int work = blockIdx.x; work < t.a[0] * mt * nt; work += gridDim.x) {
    int b = work / (mt * nt), row = work / nt % mt * 64, col = work % nt * 64;
    if (threadIdx.x == 0)
      load_operand_pair(t, tiles, bar, b, row, col, 0);
    clear(accum);
    for (int k0 = 0; k0 < k; k0 += depth) {
      int current = k0 / depth % 2, next = 1 - current;
      float *tile = tiles + current * (2 * values);
      if (threadIdx.x == 0 && k0 + depth < k)
        load_operand_pair(t, tiles + next * (2 * values), bar + next, b, row, col, k0 + depth);
      wait_barrier(bar[current], phase[current]);
      phase[current] ^= 1;
      // TMA copies the checkpoint's FP32 values. Convert both operands before MMA.
      for (int i = threadIdx.x; i < 2 * values / 4; i += 128) {
        auto *vectors = reinterpret_cast<float4 *>(tile);
        float4 v = vectors[i];
        vectors[i] =
            make_float4(nvcuda::wmma::__float_to_tf32(v.x), nvcuda::wmma::__float_to_tf32(v.y),
                        nvcuda::wmma::__float_to_tf32(v.z), nvcuda::wmma::__float_to_tf32(v.w));
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      group_sync();
      auto a = make_tensor(make_smem_ptr(reinterpret_cast<tfloat32_t *>(tile)), layout);
      auto w = make_tensor(make_smem_ptr(reinterpret_cast<tfloat32_t *>(tile + values)), layout);
      warpgroup_fence_operand(accum);
      warpgroup_arrive();
      gemm(mma, accum, thr.partition_fragment_A(a), thr.partition_fragment_B(w), accum);
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(accum);
      group_sync();
    }
#pragma unroll
    for (int i = 0; i < size(accum); ++i) {
      auto rc = coords_c(i);
      int r = row + get<0>(rc), c = col + get<1>(rc);
      if (r < rows && c < n) {
        t.ptr(3)[b * t.a[6] + r * t.a[7] + c] = projection_output(t, accum(i), c);
      }
    }
  }
  if (threadIdx.x == 0) {
    for (int i = 0; i < 2; ++i)
      asm volatile(
          "mbarrier.inval.shared::cta.b64 [%0];" ::"r"((uint32_t)__cvta_generic_to_shared(bar + i))
          : "memory");
  }
}

__device__ inline void linear(const Task &t, float *scratch) {
  if (t.p[4])
    linear_tma(t, scratch);
  else
    linear_unaligned(t, scratch);
}

// Affine LayerNorm followed by a per-channel scale and shift selected by row.
__device__ inline void norm(const Task &t, float *) {
  int rows = t.a[1], width = t.a[2], lane = threadIdx.x % 32;
  for (int i = blockIdx.x * 4 + threadIdx.x / 32; i < t.a[0] * rows; i += gridDim.x * 4) {
    int b = i / rows, r = i % rows;
    const float *x = t.ptr(0) + b * t.a[3] + r * t.a[4];
    float *y = t.ptr(1) + b * t.a[5] + r * t.a[6];
    int s = t.ptr<bool>(4)[i] ? 5 : 7;
    float sum = 0, ss = 0;
    for (int c = lane; c < width; c += 32)
      sum += x[c];
    float mean = warp_sum(sum) / width;
    for (int c = lane; c < width; c += 32)
      ss += (x[c] - mean) * (x[c] - mean);
    float inv = rsqrtf(warp_sum(ss) / width + __int_as_float(t.a[7]));
    for (int c = lane; c < width; c += 32) {
      float v = (x[c] - mean) * inv * t.ptr(2)[c] + t.ptr(3)[c];
      y[c] = v * (1.f + t.ptr(s)[c]) + t.ptr(s + 1)[c];
    }
  }
}

// Optionally clamp value before the scaled addition. A zero immediate scale
// preserves base without propagating NaNs from an unselected value.
__device__ inline void combine(const Task &t, float *) {
  int rows = t.a[1], width = t.a[2];
  for (int i = blockIdx.x * 128 + threadIdx.x; i < t.a[0] * rows * width; i += gridDim.x * 128) {
    int b = i / (rows * width), r = i / width % rows, c = i % width;
    bool selected = !t.p[3] || t.ptr<bool>(3)[i / width];
    int sel = selected ? 0 : 1;
    float base = t.p[0] ? t.ptr(0)[b * t.a[3] + r * t.a[4] + c] : 0;
    float s = t.p[4 + sel] ? t.ptr(4 + sel)[c] : __int_as_float(t.a[9 + sel]);
    if (s != 0.f || t.p[4 + sel]) {
      float v = t.ptr(1)[b * t.a[5] + r * t.a[6] + c];
      if (t.a[11]) {
        float low = __int_as_float(t.a[12]), high = __int_as_float(t.a[13]);
        v = v < low ? low : (v > high ? high : v);
      }
      base += s * v;
    }
    t.ptr(2)[b * t.a[7] + r * t.a[8] + c] = base;
  }
}

// Bit masks are shared across heads, with one word per 32 keys and a
// nonempty flag per 16-query x 64-key tile. Tail bits are cleared by the packer.
__device__ inline void attention_simt(const Task &t) {
  int rows = t.a[1], heads = t.a[2], words = 2 * t.a[14], lane = threadIdx.x % 32;
  int padded_rows = (rows + 15) / 16 * 16;
  for (int i = blockIdx.x * 4 + threadIdx.x / 32; i < t.a[0] * rows * heads; i += gridDim.x * 4) {
    int row = i / heads, b = row / rows, r = row % rows, h = i % heads * 32 + lane;
    float q = t.ptr(0)[b * t.a[3] + r * t.a[4] + h];
    float mx = -CUDART_INF_F, denom = 0.f, out = 0.f;
    for (int w = 0; w < words; ++w) {
      unsigned bits = t.ptr<unsigned>(4)[(b * padded_rows + r) * words + w];
      while (bits) {
        int key = 32 * w + __ffs(bits) - 1;
        bits &= bits - 1;
        float k = t.ptr(1)[b * t.a[5] + key * t.a[6] + h];
        float score = warp_sum(q * k) * __int_as_float(t.a[11]);
        float next = fmaxf(mx, score);
        float a = expf(mx - next), p = expf(score - next);
        out = out * a + p * t.ptr(2)[b * t.a[7] + key * t.a[8] + h];
        denom = denom * a + p;
        mx = next;
      }
    }
    t.ptr(3)[b * t.a[9] + r * t.a[10] + h] = denom ? out / denom : 0.f;
  }
}

__device__ inline float tf32_truncate(float x) {
  return __uint_as_float(__float_as_uint(x) & 0xffffe000u);
}

__device__ inline float warp_max(float x) {
#pragma unroll
  for (int delta = 16; delta; delta >>= 1)
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, delta));
  return x;
}

__device__ inline void attention_tiled(const Task &t, float *tile) {
  using namespace nvcuda::wmma;
  using A = fragment<matrix_a, 16, 16, 8, precision::tf32, row_major>;
  using Bcol = fragment<matrix_b, 16, 16, 8, precision::tf32, col_major>;
  using Brow = fragment<matrix_b, 16, 16, 8, precision::tf32, row_major>;
  using Acc = fragment<accumulator, 16, 16, 8, float>;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int rows = t.a[1], heads = t.a[2], keys = t.a[13], kt = t.a[14], qt = (rows + 15) / 16;
  float *scores = tile + 64 * 32;
  for (int work = blockIdx.x; work < t.a[0] * qt * heads; work += gridDim.x) {
    int b = work / (qt * heads), qtile = work / heads % qt, h = (work % heads) * 32;
    int q0 = qtile * 16;
    for (int i = tid; i < 16 * 32; i += 128) {
      int r = q0 + i / 32;
      tile[i] = r < rows ? tf32_truncate(t.ptr(0)[b * t.a[3] + r * t.a[4] + h + lane]) : 0.f;
    }
    group_sync();
    A query[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      load_matrix_sync(query[j], tile + j * 8, 32);
    group_sync();
    // Each warp owns four softmax rows, one output channel per lane.
    float mx[4], denom[4] = {}, out[4] = {};
    for (auto &m : mx)
      m = -CUDART_INF_F;
    for (int col = 0; col < kt; ++col) {
      if (!t.ptr<bool>(5)[(b * qt + qtile) * kt + col])
        continue;
      int k0 = col * 64;
      for (int i = tid; i < 64 * 32; i += 128) {
        int k = k0 + i / 32;
        tile[i] = k < keys ? tf32_truncate(t.ptr(1)[b * t.a[5] + k * t.a[6] + h + lane]) : 0.f;
      }
      group_sync();
      Acc dot;
      fill_fragment(dot, 0.f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        Bcol k;
        load_matrix_sync(k, tile + warp * 16 * 32 + j * 8, 32);
        mma_sync(dot, query[j], k, dot);
      }
      store_matrix_sync(scores + warp * 16, dot, 64, mem_row_major);
      group_sync();
      for (int i = tid; i < 64 * 32; i += 128) {
        int k = k0 + i / 32;
        tile[i] = k < keys ? tf32_truncate(t.ptr(2)[b * t.a[7] + k * t.a[8] + h + lane]) : 0.f;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int r = warp * 4 + j;
        const unsigned *bits = t.ptr<unsigned>(4) + ((b * qt * 16 + q0 + r) * kt + col) * 2;
        float s0 = ((bits[0] >> lane) & 1) ? scores[r * 64 + lane] * __int_as_float(t.a[11])
                                           : -CUDART_INF_F;
        float s1 = ((bits[1] >> lane) & 1) ? scores[r * 64 + 32 + lane] * __int_as_float(t.a[11])
                                           : -CUDART_INF_F;
        float next = fmaxf(mx[j], warp_max(fmaxf(s0, s1)));
        float safe = next == -CUDART_INF_F ? 0.f : next;
        float alpha = expf(mx[j] - safe), p0 = expf(s0 - safe), p1 = expf(s1 - safe);
        mx[j] = next;
        denom[j] = denom[j] * alpha + warp_sum(p0 + p1);
        out[j] *= alpha;
        scores[r * 64 + lane] = tf32_truncate(p0);
        scores[r * 64 + 32 + lane] = tf32_truncate(p1);
      }
      group_sync();
      Acc pv;
      fill_fragment(pv, 0.f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int k = (warp / 2) * 32 + j * 8;
        A prob;
        Brow value;
        load_matrix_sync(prob, scores + k, 64);
        load_matrix_sync(value, tile + k * 32 + (warp % 2) * 16, 32);
        mma_sync(pv, prob, value, pv);
      }
      group_sync();
      store_matrix_sync(tile + (warp / 2) * 16 * 32 + (warp % 2) * 16, pv, 32, mem_row_major);
      group_sync();
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int i = (warp * 4 + j) * 32 + lane;
        out[j] += tile[i] + tile[16 * 32 + i];
      }
      group_sync();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int r = q0 + warp * 4 + j;
      if (r < rows)
        t.ptr(3)[b * t.a[9] + r * t.a[10] + h + lane] = denom[j] ? out[j] / denom[j] : 0.f;
    }
  }
}

__device__ inline void attention(const Task &t, float *tile) {
  if (t.a[12])
    attention_tiled(t, tile);
  else
    attention_simt(t);
}

__device__ inline void await_counter(int *address) {
  cuda::atomic_ref<int, cuda::thread_scope_device> count(*address);
  while (count.load(cuda::memory_order_acquire) != 0)
    __nanosleep(32);
}

template <auto work, class M2C, class C2M>
__device__ inline void execute(void *smem, M2C &in, C2M &free) {
  int mask = in.pop();
  auto *t = static_cast<Task *>(get_slot_address(smem, extract(mask)));
  if (threadIdx.x == 0 && t->before) {
    if (t->a[15] == 1)
      await_counter(t->before);
    else {
      for (int i = 0; i < t->a[15]; ++i)
        await_counter(t->after + t->before[i]);
    }
  }
  group_sync();
  work(*t, reinterpret_cast<float *>(t + 1));
  asm volatile("fence.proxy.async.global;" ::: "memory");
  group_sync();
  if (threadIdx.x == 0) {
    cuda::atomic_ref<int, cuda::thread_scope_device> pending(*t->after);
    pending.fetch_sub(1, cuda::memory_order_acq_rel);
  }
  free.push(threadIdx.x, mask);
}
} // namespace row_tasks
