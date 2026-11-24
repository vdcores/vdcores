#pragma once

#include <cuda/atomic>
#include <mma.h>
#include <math_constants.h>

namespace row_tasks {

// One TMA-loaded descriptor per task. The remainder of the two-slot allocation
// is private tile scratch. Python's row_tasks.py packs this 160-byte ABI.
struct alignas(16) Task {
  int *before, *after;
  void *p[10];
  int a[16];

  template<class T = float>
  __device__ T* ptr(int i) const { return static_cast<T*>(p[i]); }
};
static_assert(sizeof(Task) == 160);

__device__ inline void group_sync() {
  __sync_compute_group(128);
}

__device__ inline float warp_sum(float x) {
  #pragma unroll
  for (int delta = 16; delta; delta >>= 1)
    x += __shfl_xor_sync(0xffffffff, x, delta);
  return x;
}

__device__ inline void linear(const Task& t, float *shared) {
  using namespace nvcuda;
  using namespace wmma;
  int batches = t.a[0], rows = t.a[1], k = t.a[2], n = t.a[3];
  int xb = t.a[4], xr = t.a[5], yb = t.a[6], yr = t.a[7], activation = t.a[8];
  constexpr int M = 32, N = 64, K = 32;
  const int tid = threadIdx.x, warp = tid / 32;
  float *sa = shared, *sw = sa + M*K;
  int mt = (rows + M-1)/M, nt = (n + N-1)/N;
  for (int tile = blockIdx.x; tile < batches*mt*nt; tile += gridDim.x) {
    int b = tile / (mt*nt), m0 = tile/nt % mt * M, n0 = tile%nt * N;
    fragment<accumulator, 16, 16, 8, float> acc[2];
    for (auto& f : acc) fill_fragment(f, 0.f);
    for (int k0 = 0; k0 < k; k0 += K) {
      for (int i = tid; i < M*K; i += 128) {
        int row = m0+i/K, col = k0+i%K;
        sa[i] = row < rows && col < k ? __float_to_tf32(t.ptr(0)[b*xb+row*xr+col]) : 0;
      }
      for (int i = tid; i < N*K; i += 128) {
        int row = n0+i/K, col = k0+i%K;
        sw[i] = row < n && col < k ? __float_to_tf32(t.ptr(1)[row*k+col]) : 0;
      }
      group_sync();
      #pragma unroll
      for (int j = 0; j < K; j += 8) {
        fragment<matrix_a,16,16,8,precision::tf32,row_major> a;
        load_matrix_sync(a, sa + (warp/2)*16*K+j, K);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          fragment<matrix_b,16,16,8,precision::tf32,col_major> w;
          load_matrix_sync(w, sw + ((warp%2)*32+h*16)*K+j, K);
          mma_sync(acc[h], a, w, acc[h]);
        }
      }
      group_sync();
    }
    for (int h = 0; h < 2; ++h)
      store_matrix_sync(shared + (warp/2)*16*N + (warp%2)*32 + h*16,
                        acc[h], N, mem_row_major);
    group_sync();
    for (int i = tid; i < M*N; i += 128) {
      int row = m0+i/N, col = n0+i%N;
      if (row < rows && col < n) {
        float v = shared[i] + (t.p[2] ? t.ptr(2)[col] : 0.f);
        if (activation == 1) v = fmaxf(0.f, v);
        if (activation == 2) v = 0.5f * v * (1.f + erff(v * 0.7071067811865475f));
        t.ptr(3)[b*yb+row*yr+col] = v;
      }
    }
    group_sync();
  }
}

// Affine LayerNorm followed by a per-channel scale and shift selected by row.
__device__ inline void norm(const Task& t, float*) {
  int rows = t.a[1], width = t.a[2], lane = threadIdx.x % 32;
  for (int i = blockIdx.x*4 + threadIdx.x/32; i < t.a[0]*rows; i += gridDim.x*4) {
    int b = i/rows, r = i%rows;
    const float *x = t.ptr(0) + b*t.a[3] + r*t.a[4];
    float *y = t.ptr(1) + b*t.a[5] + r*t.a[6];
    int s = t.ptr<bool>(4)[i] ? 5 : 7;
    float sum = 0, ss = 0;
    for (int c = lane; c < width; c += 32) sum += x[c];
    float mean = warp_sum(sum) / width;
    for (int c = lane; c < width; c += 32) ss += (x[c]-mean)*(x[c]-mean);
    float inv = rsqrtf(warp_sum(ss)/width + __int_as_float(t.a[7]));
    for (int c = lane; c < width; c += 32) {
      float v = (x[c]-mean)*inv*t.ptr(2)[c] + t.ptr(3)[c];
      y[c] = v*(1.f+t.ptr(s)[c]) + t.ptr(s+1)[c];
    }
  }
}

// out = base + scale * value. Optional row mask selects the channel scale
// (or immediate scalar). A zero scalar preserves base, including masked NaNs.
__device__ inline void combine(const Task& t, float*) {
  int rows = t.a[1], width = t.a[2];
  for (int i = blockIdx.x*128 + threadIdx.x; i < t.a[0]*rows*width; i += gridDim.x*128) {
    int b = i/(rows*width), r = i/width%rows, c = i%width;
    bool selected = !t.p[3] || t.ptr<bool>(3)[i/width];
    int sel = selected ? 0 : 1;
    float base = t.p[0] ? t.ptr(0)[b*t.a[3]+r*t.a[4]+c] : 0;
    float s = t.p[4+sel] ? t.ptr(4+sel)[c] : __int_as_float(t.a[9+sel]);
    float v = (s == 0.f && !t.p[4+sel]) ? base :
        base + s*t.ptr(1)[b*t.a[5]+r*t.a[6]+c];
    t.ptr(2)[b*t.a[7]+r*t.a[8]+c] = v;
  }
}

// Query-dependent CSR of legal local key indices, shared by all heads. Each
// warp computes one row/head with an FP32, online softmax over exactly its keys.
template<bool Tf32>
__device__ inline float attention_operand(float value) {
  // TF32 MMA ignores the low 13 mantissa bits of an FP32 payload when
  // the producer supplies the original bits (as in Triton FlexAttention).
  if constexpr (Tf32) return __uint_as_float(__float_as_uint(value) & 0xffffe000u);
  return value;
}

template<bool Tf32>
__device__ inline void attention_impl(const Task& t) {
  int rows = t.a[1], heads = t.a[2], lane = threadIdx.x%32;
  for (int i = blockIdx.x*4+threadIdx.x/32; i < t.a[0]*rows*heads; i += gridDim.x*4) {
    int row = i/heads, b = row/rows, h = i%heads*32+lane;
    float q = t.ptr(0)[b*t.a[3]+(row%rows)*t.a[4]+h];
    q = attention_operand<Tf32>(q);
    float mx = -CUDART_INF_F, denom = 0.f, out = 0.f;
    int start = t.ptr<int>(4)[row], end = t.ptr<int>(4)[row+1];
    constexpr int keys_per_group = 8;
    for (int j = start; j < end; j += keys_per_group) {
      float scores[keys_per_group], values[keys_per_group];
      float next = mx;
      #pragma unroll
      for (int tkey = 0; tkey < keys_per_group; ++tkey) {
        bool active = j+tkey < end;
        int key = active ? t.ptr<int>(5)[j+tkey] : 0;
        float k = t.ptr(1)[b*t.a[5]+key*t.a[6]+h];
        scores[tkey] = active ? warp_sum(q*attention_operand<Tf32>(k)) * __int_as_float(t.a[11]) : -CUDART_INF_F;
        values[tkey] = active ? t.ptr(2)[b*t.a[7]+key*t.a[8]+h] : 0.f;
        next = fmaxf(next, scores[tkey]);
      }
      float factor = expf(mx-next);
      out *= factor;
      denom *= factor;
      #pragma unroll
      for (int tkey = 0; tkey < keys_per_group; ++tkey) {
        float p = expf(scores[tkey]-next);
        denom += p;
        out += attention_operand<Tf32>(p)*attention_operand<Tf32>(values[tkey]);
      }
      mx = next;
    }
    t.ptr(3)[b*t.a[9]+(row%rows)*t.a[10]+h] = denom ? out/denom : 0.f;
  }
}

__device__ inline void attention(const Task& t, float*) {
  if (t.a[12]) attention_impl<true>(t);
  else attention_impl<false>(t);
}

template<auto work, class M2C, class C2M>
__device__ inline void execute(void *smem, M2C& in, C2M& free) {
  int mask = in.pop();
  auto *t = static_cast<Task*>(get_slot_address(smem, extract(mask)));
  if (threadIdx.x == 0 && t->before) {
    cuda::atomic_ref<int, cuda::thread_scope_device> pending(*t->before);
    while (pending.load(cuda::memory_order_acquire) != 0) __nanosleep(32);
  }
  group_sync();
  work(*t, reinterpret_cast<float*>(t+1));
  group_sync();
  if (threadIdx.x == 0) {
    cuda::atomic_ref<int, cuda::thread_scope_device> pending(*t->after);
    pending.fetch_sub(1, cuda::memory_order_acq_rel);
  }
  free.push(threadIdx.x, mask);
}
} // namespace row_tasks
