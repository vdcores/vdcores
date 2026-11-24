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

__device__ inline float projection_value(const Task &t, int batch, int row, int col, float acc) {
  float value = projection_output(t, acc, col);
  if (t.p[6]) {
    int select = t.ptr<bool>(7)[batch * t.a[1] + row];
    value = fmaf(t.ptr(8)[select * t.a[3] + col], value,
                 t.ptr(6)[batch * t.a[10] + row * t.a[11] + col]);
  }
  return value;
}

// A head occupies one SW128 64-by-32 panel. Transpose V within each 32-row half.
__device__ inline int panel_offset(int row, int col, int width) {
  int r = row % 64, c = col % 32;
  int index = col < 2 * (width / 3) ? r * 32 + c : (r / 32) * 1024 + c * 32 + r % 32;
  return index ^ ((index >> 3) & 28);
}

__device__ inline float tf32_truncate(float x) {
  return __uint_as_float(__float_as_uint(x) & 0xffffe000u);
}

__device__ inline void store_projection(const Task &t, int batch, int row, int col, float acc) {
  float value = projection_value(t, batch, row, col, acc);
  if (t.a[9]) {
    int panel = (col / 32) * t.a[7] + (row / 64) * 2048;
    t.ptr(3)[batch * t.a[6] + panel + panel_offset(row, col, t.a[3])] = tf32_truncate(value);
  } else {
    t.ptr(3)[batch * t.a[6] + row * t.a[7] + col] = value;
  }
}

__device__ inline void linear_unaligned(const Task &t, float *shared) {
  using namespace nvcuda;
  using namespace wmma;
  int batches = t.a[0], rows = t.a[1], k = t.a[2], n = t.a[3];
  int xb = t.a[4], xr = t.a[5];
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
        store_projection(t, b, row, col, shared[i]);
      }
    }
    group_sync();
  }
}

template <int N>
__device__ inline void load_operand_pair(const Task &t, float *tile, uint64_t *barrier, int batch,
                                         int row, int col, int depth) {
  constexpr int values = 64 * 32;
  cute::set_barrier_transaction_bytes(*barrier, (64 + N) * 32 * sizeof(float));
  constexpr uint64_t hint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
  cute::SM90_TMA_LOAD_3D::copy(t.p[4], barrier, hint, tile, depth, row, batch);
  cute::SM90_TMA_LOAD_2D::copy(t.p[5], barrier, hint, tile + values, depth, col);
}

// GMMA owns two adjacent columns in each of two rows per lane, repeated
// every eight columns. Reuse the row predicate and load/store channel pairs.
template <int N, class Fragment>
__device__ inline void write_tile(const Task &t, Fragment &acc, int b, int row, int col) {
  const int sub = threadIdx.x % 4;
  const int first_row = row + threadIdx.x / 32 * 16 + threadIdx.x / 4 % 8;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int r = first_row + 8 * j;
    if (r >= t.a[1])
      continue;
    if (!t.a[13]) {
#pragma unroll
      for (int i = 0; i < N / 8; ++i) {
        int c = col + 8 * i + 2 * sub;
        if (c < t.a[3])
          store_projection(t, b, r, c, acc(4 * i + 2 * j));
        if (c + 1 < t.a[3])
          store_projection(t, b, r, c + 1, acc(4 * i + 2 * j + 1));
      }
    } else {
      const float *gate = nullptr, *base = nullptr;
      if (t.p[6]) {
        int select = t.ptr<bool>(7)[b * t.a[1] + r];
        gate = t.ptr(8) + select * t.a[3];
        base = t.ptr(6) + b * t.a[10] + r * t.a[11];
      }
      float *dest = t.ptr(3) + b * t.a[6] + r * t.a[7];
#pragma unroll
      for (int i = 0; i < N / 8; ++i) {
        int c = col + 8 * i + 2 * sub;
        if (c >= t.a[3])
          continue;
        float2 bias = t.p[2] ? *reinterpret_cast<const float2 *>(t.ptr(2) + c) : float2{};
        float2 v = make_float2(acc(4 * i + 2 * j) + bias.x, acc(4 * i + 2 * j + 1) + bias.y);
        if (t.a[8] == 1) {
          v = make_float2(fmaxf(0.f, v.x), fmaxf(0.f, v.y));
        } else if (t.a[8] == 2) {
          v = make_float2(0.5f * v.x * (1.f + erff(v.x * 0.7071067811865475f)),
                          0.5f * v.y * (1.f + erff(v.y * 0.7071067811865475f)));
        }
        if (base) {
          auto g = *reinterpret_cast<const float2 *>(gate + c);
          auto x = *reinterpret_cast<const float2 *>(base + c);
          v = make_float2(fmaf(g.x, v.x, x.x), fmaf(g.y, v.y, x.y));
        }
        *reinterpret_cast<float2 *>(dest + c) = v;
      }
    }
  }
}

// Gather the accumulator into whole panels and publish each with one bulk store.
// Initialize masked tail rows here so every invocation can reuse arbitrary IPC storage.
template <int N, class Fragment>
__device__ inline void write_panels(const Task &t, Fragment &acc, int b, int row, int col,
                                    float *tile) {
  int sub = threadIdx.x % 4;
  int first = row + threadIdx.x / 32 * 16 + threadIdx.x / 4 % 8;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int r = first + 8 * j;
#pragma unroll
    for (int i = 0; i < N / 8; ++i) {
#pragma unroll
      for (int l = 0; l < 2; ++l) {
        int c = col + 8 * i + 2 * sub + l;
        if (c < t.a[3]) {
          float v = r < t.a[1] ? projection_value(t, b, r, c, acc(4 * i + 2 * j + l)) : 0.f;
          tile[(i / 4) * 2048 + panel_offset(r, c, t.a[3])] = tf32_truncate(v);
        }
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  group_sync();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int j = 0; j < N / 32; ++j) {
      if (col + j * 32 < t.a[3]) {
        float *panel = t.ptr(3) + b * t.a[6] + (col / 32 + j) * t.a[7] + (row / 64) * 2048;
        cute::SM90_BULK_COPY_S2G::copy(tile + j * 2048, panel, 8192);
      }
    }
    cuda::ptx::cp_async_bulk_commit_group();
    cuda::ptx::cp_async_bulk_wait_group(cuda::ptx::n32_t<0>{});
  }
  group_sync();
}

// Four stages overlap TMA conversion and TF32 WGMMA on 64-row tiles.
template <int N> __device__ inline void linear_tma(const Task &t, float *scratch) {
  using namespace cute;
  using Atom =
      conditional_t<N == 32, SM90_64x32x8_F32TF32TF32_SS_TN<>, SM90_64x64x8_F32TF32TF32_SS_TN<>>;
  constexpr int width = 64, depth = 32, values = width * depth, panel = (width + N) * depth;
  auto layout = tile_to_shape(GMMA::Layout_K_SW128_Atom<tfloat32_t>{}, Shape<_64, _32>{});
  auto weight_layout = tile_to_shape(GMMA::Layout_K_SW128_Atom<tfloat32_t>{}, Shape<Int<N>, _32>{});
  auto mma = make_tiled_mma(MMA_Atom<Atom>{});
  auto thr = mma.get_slice(threadIdx.x);
  auto coords = make_identity_tensor(Shape<_64, Int<N>>{});
  auto accum = thr.partition_fragment_C(coords);
  auto *bar = reinterpret_cast<uint64_t *>(scratch);
  // Allocation starts on an 8 KiB boundary. SW128 requires a known swizzle origin.
  float *tiles = reinterpret_cast<float *>(reinterpret_cast<char *>(scratch) + 1024 - sizeof(Task));
  int rows = t.a[1], k = t.a[2], n = t.a[3], mt = (rows + 63) / 64, nt = (n + N - 1) / N;
  if (blockIdx.x >= t.a[0] * mt * nt)
    return;
  constexpr int stages = 4;
  unsigned phases = 0;
  if (threadIdx.x == 0) {
    if (t.p[9]) {
      // A persistent grid can see a new tensor map at the same mailbox address.
      asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(t.p[4])
                   : "memory");
      asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(t.p[5])
                   : "memory");
    }
    for (int i = 0; i < stages; ++i)
      initialize_barrier(bar[i]);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  group_sync();
  for (int work = blockIdx.x; work < t.a[0] * mt * nt; work += gridDim.x) {
    int b = work / (mt * nt), row = work / nt % mt * 64, col = work % nt * N;
    const int chunks = (k + depth - 1) / depth;
    if (threadIdx.x == 0)
      for (int j = 0; j < stages && j < chunks; ++j)
        load_operand_pair<N>(t, tiles + j * panel, bar + j, b, row, col, j * depth);
    clear(accum);
    warpgroup_fence_operand(accum);
    warpgroup_arrive();
    for (int pair = 0; pair < chunks; pair += 2) {
#pragma unroll
      for (int lane = 0; lane < 2; ++lane) {
        int j = pair + lane;
        if (j == chunks)
          break;
        int current = j % stages;
        float *tile = tiles + current * panel;
        wait_barrier(bar[current], (phases >> current) & 1);
        phases ^= 1U << current;
        auto a = make_tensor(make_smem_ptr(reinterpret_cast<tfloat32_t *>(tile)), layout);
        auto w = make_tensor(make_smem_ptr(reinterpret_cast<tfloat32_t *>(tile + values)),
                             weight_layout);
        gemm(mma, accum, thr.partition_fragment_A(a), thr.partition_fragment_B(w), accum);
      }
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      if (threadIdx.x == 0) {
#pragma unroll
        for (int lane = 0; lane < 2; ++lane) {
          int next = pair + stages + lane;
          if (next < chunks) {
            int stage = next % stages;
            load_operand_pair<N>(t, tiles + stage * panel, bar + stage, b, row, col, next * depth);
          }
        }
      }
    }
    warpgroup_fence_operand(accum);
    if (t.a[9])
      write_panels<N>(t, accum, b, row, col, tiles);
    else
      write_tile<N>(t, accum, b, row, col);
  }
  if (threadIdx.x == 0) {
    for (int i = 0; i < stages; ++i)
      asm volatile(
          "mbarrier.inval.shared::cta.b64 [%0];" ::"r"((uint32_t)__cvta_generic_to_shared(bar + i))
          : "memory");
  }
}

// Small output heads expose parallelism across rows and output channels.
__device__ inline void linear_skinny(const Task &t) {
  int rows = t.a[1], k = t.a[2], n = t.a[3], lane = threadIdx.x % 32;
  for (int job = blockIdx.x * 4 + threadIdx.x / 32; job < t.a[0] * rows * n; job += gridDim.x * 4) {
    int c = job % n, r = job / n % rows, b = job / (n * rows);
    const float *x = t.ptr(0) + b * t.a[4] + r * t.a[5], *w = t.ptr(1) + c * k;
    float sum = 0.f;
    for (int j = lane; j < k; j += 32)
      sum = fmaf(nvcuda::wmma::__float_to_tf32(x[j]), nvcuda::wmma::__float_to_tf32(w[j]), sum);
    sum = warp_sum(sum);
    if (lane == 0)
      store_projection(t, b, r, c, sum);
  }
}

// One warp owns a 16-by-8 tile of a small-row or unaligned projection. Register
// operands avoid a CTA-wide shared-memory exchange on each eight input channels.
__device__ inline void linear_warp(const Task &t) {
  int rows = t.a[1], k = t.a[2], n = t.a[3], mt = (rows + 15) / 16, nt = (n + 7) / 8;
  int lane = threadIdx.x % 32, quad = lane % 4, group = lane / 4;
  for (int job = blockIdx.x * 4 + threadIdx.x / 32; job < t.a[0] * mt * nt; job += gridDim.x * 4) {
    int b = job / (mt * nt), r0 = (job / nt % mt) * 16, c0 = job % nt * 8;
    const float *x = t.ptr(0) + b * t.a[4], *w = t.ptr(1);
    float acc[4] = {};
    for (int j = 0; j < k; j += 8) {
      unsigned a[4], weight[2];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        int depth = j + quad + p * 4;
        weight[p] = __float_as_uint(nvcuda::wmma::__float_to_tf32(
            c0 + group < n && depth < k ? w[(c0 + group) * k + depth] : 0.f));
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          int row = r0 + group + m * 8;
          a[2 * p + m] = __float_as_uint(nvcuda::wmma::__float_to_tf32(
              row < rows && depth < k ? x[row * t.a[5] + depth] : 0.f));
        }
      }
      cute::SM80_16x8x8_F32TF32TF32F32_TN::fma(acc[0], acc[1], acc[2], acc[3], a[0], a[1], a[2],
                                               a[3], weight[0], weight[1], acc[0], acc[1], acc[2],
                                               acc[3]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int r = r0 + group + (i / 2) * 8, c = c0 + 2 * quad + i % 2;
      if (r < rows && c < n)
        store_projection(t, b, r, c, acc[i]);
    }
  }
}

__device__ inline void linear(const Task &t, float *scratch) {
  if (t.a[9] && !t.p[4] && t.a[1] % 64 && blockIdx.x == 0) {
    int pad = 64 - t.a[1] % 64, width = t.a[3];
    for (int i = threadIdx.x; i < t.a[0] * pad * width; i += 128) {
      int r = t.a[1] + (i / width) % pad, c = i % width;
      t.ptr(3)[(i / (pad * width)) * t.a[6] + (c / 32) * t.a[7] + (r / 64) * 2048 +
               panel_offset(r, c, width)] = 0.f;
    }
  }
  if (t.a[3] <= 16)
    linear_skinny(t);
  else if (t.a[1] < 32)
    linear_warp(t);
  else if (t.a[12] == 32)
    linear_tma<32>(t, scratch);
  else if (t.p[4])
    linear_tma<64>(t, scratch);
  else
    linear_unaligned(t, scratch);
}

// Keep a complete 384-channel row in registers across both reductions.
__device__ inline void norm384(const Task &t) {
  const int lane = threadIdx.x % 32;
  for (int i = blockIdx.x * 4 + threadIdx.x / 32; i < t.a[0] * t.a[1]; i += gridDim.x * 4) {
    int b = i / t.a[1], r = i % t.a[1];
    auto *x = reinterpret_cast<const float4 *>(t.ptr(0) + b * t.a[3] + r * t.a[4]);
    auto *y = reinterpret_cast<float4 *>(t.ptr(1) + b * t.a[5] + r * t.a[6]);
    int mod = t.ptr<bool>(4)[i] ? 5 : 7;
    float4 v[3];
    float sum = 0.f, squares = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      v[j] = x[lane + 32 * j];
      sum += (v[j].x + v[j].y) + (v[j].z + v[j].w);
    }
    float mean = warp_sum(sum) / 384.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      v[j].x -= mean;
      v[j].y -= mean;
      v[j].z -= mean;
      v[j].w -= mean;
      squares += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
    }
    float inv = rsqrtf(warp_sum(squares) / 384.f + __int_as_float(t.a[7]));
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      int c = lane + 32 * j;
      float4 weight = t.ptr<float4>(2)[c], bias = t.ptr<float4>(3)[c];
      float4 scale = t.ptr<float4>(mod)[c], shift = t.ptr<float4>(mod + 1)[c];
      auto affine = [inv](float v, float w, float b, float s, float h) {
        return (v * inv * w + b) * (1.f + s) + h;
      };
      y[c] = make_float4(affine(v[j].x, weight.x, bias.x, scale.x, shift.x),
                         affine(v[j].y, weight.y, bias.y, scale.y, shift.y),
                         affine(v[j].z, weight.z, bias.z, scale.z, shift.z),
                         affine(v[j].w, weight.w, bias.w, scale.w, shift.w));
    }
  }
}

// Affine LayerNorm followed by a per-channel scale and shift selected by row.
__device__ inline void norm(const Task &t, float *) {
  if (t.a[8])
    return norm384(t);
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

__device__ inline float warp_max(float x) {
#pragma unroll
  for (int delta = 16; delta; delta >>= 1)
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, delta));
  return x;
}

__device__ inline void attention_wmma(const Task &t, float *tile) {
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

__device__ inline void copy_attention_panel(float *dst, const float *src, uint64_t *bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 8192, [%2];" ::
          "r"((uint32_t)__cvta_generic_to_shared(dst)),
      "l"(src), "r"((uint32_t)__cvta_generic_to_shared(bar))
      : "memory");
}

// One warpgroup owns 64 query rows of a 32-channel head. QK logits and online
// softmax stay in the GMMA accumulator layout (four lanes collaborate per row).
template <bool Packed> __device__ inline void attention_tiled(const Task &t, float *scratch) {
  using namespace cute;
  using QK = SM90_64x64x8_F32TF32TF32_SS_TN<>;
  using PV = SM90_64x32x8_F32TF32TF32_SS_TN<>;
  auto qk = make_tiled_mma(MMA_Atom<QK>{});
  auto pv = make_tiled_mma(MMA_Atom<PV>{});
  auto qthr = qk.get_slice(threadIdx.x);
  auto vthr = pv.get_slice(threadIdx.x);
  auto lq = tile_to_shape(GMMA::Layout_K_SW128_Atom<tfloat32_t>{}, Shape<_64, _32>{});
  auto lv = tile_to_shape(GMMA::Layout_K_SW128_Atom<tfloat32_t>{}, Shape<_32, _64>{});
  auto lp = tile_to_shape(GMMA::Layout_K_SW128_Atom<tfloat32_t>{}, Shape<_64, _64>{});
  float *s = reinterpret_cast<float *>(reinterpret_cast<char *>(scratch) + 1024 - sizeof(Task));
  float *banks = s + 2048, *sp = banks + (Packed ? 8192 : 4096);
  auto *bar = reinterpret_cast<uint64_t *>(scratch);
  int phase[2] = {};
  if constexpr (Packed) {
    if (threadIdx.x == 0) {
      initialize_barrier(bar[0]);
      initialize_barrier(bar[1]);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    group_sync();
  }
  auto q_offset = as_position_independent_swizzle_layout(lq);
  auto v_offset = as_position_independent_swizzle_layout(lv);
  auto p_offset = as_position_independent_swizzle_layout(lp);
  auto operand = [](float *base) { return make_smem_ptr(reinterpret_cast<tfloat32_t *>(base)); };
  auto sq = make_tensor(operand(s), lq);
  auto prob = make_tensor(operand(sp), lp);
  auto dots = qthr.partition_fragment_C(make_identity_tensor(Shape<_64, _64>{}));
  auto out = vthr.partition_fragment_C(make_identity_tensor(Shape<_64, _32>{}));
  int tid = threadIdx.x, sub = tid % 4, row = tid / 32 * 16 + tid / 4 % 8;
  int rows = t.a[1], heads = t.a[2], keys = t.a[13], kt = t.a[14];
  int qt = (rows + 63) / 64, mask_qt = (rows + 15) / 16;
  for (int work = blockIdx.x; work < t.a[0] * qt * heads; work += gridDim.x) {
    int b = work / (qt * heads), q0 = work / heads % qt * 64, h = work % heads * 32;
    auto prefetch = [&](int col, bool first) {
      if (tid != 0)
        return;
      int idx = col % 2, head = h / 32;
      set_barrier_transaction_bytes(bar[idx], (first ? 3 : 2) * 8192);
      if (first)
        copy_attention_panel(s, t.ptr(0) + b * t.a[3] + head * t.a[4] + (q0 / 64) * 2048,
                             bar + idx);
      copy_attention_panel(banks + 4096 * idx, t.ptr(1) + b * t.a[5] + head * t.a[6] + col * 2048,
                           bar + idx);
      copy_attention_panel(banks + 4096 * idx + 2048,
                           t.ptr(2) + b * t.a[7] + head * t.a[8] + col * 2048, bar + idx);
    };
    if constexpr (Packed) {
      if (kt)
        prefetch(0, true);
    } else
      for (int i = tid; i < 512; i += 128) {
        int r = i / 8, c = i % 8 * 4;
        float4 vec = {};
        if (q0 + r < rows)
          vec =
              *reinterpret_cast<const float4 *>(t.ptr(0) + b * t.a[3] + (q0 + r) * t.a[4] + h + c);
        *reinterpret_cast<float4 *>(s + q_offset(r, c)) = make_float4(
            tf32_truncate(vec.x), tf32_truncate(vec.y), tf32_truncate(vec.z), tf32_truncate(vec.w));
      }
    float mx[2] = {-CUDART_INF_F, -CUDART_INF_F}, denom[2] = {};
    clear(out);
    for (int col = 0; col < kt; ++col) {
      int idx = Packed ? col % 2 : 0;
      float *sk = banks + 4096 * idx, *sv = sk + 2048;
      auto key = make_tensor(operand(sk), lq);
      auto value = make_tensor(operand(sv), lv);
      if constexpr (Packed) {
        if (col + 1 < kt)
          prefetch(col + 1, false);
        wait_barrier(bar[idx], phase[idx]);
        phase[idx] ^= 1;
      }
      bool active = false;
      for (int j = 0; j < 4 && q0 / 16 + j < mask_qt; ++j)
        active |= t.ptr<bool>(5)[(b * mask_qt + q0 / 16 + j) * kt + col];
      if (!active) {
        if constexpr (Packed)
          group_sync();
        continue;
      }
      if constexpr (!Packed)
        for (int i = tid; i < 512; i += 128) {
          int r = i / 8, c = i % 8 * 4, k = col * 64 + r;
          float4 k4 = {}, v4 = {};
          if (k < keys) {
            k4 = *reinterpret_cast<const float4 *>(t.ptr(1) + b * t.a[5] + k * t.a[6] + h + c);
            v4 = *reinterpret_cast<const float4 *>(t.ptr(2) + b * t.a[7] + k * t.a[8] + h + c);
          }
          *reinterpret_cast<float4 *>(sk + q_offset(r, c)) = make_float4(
              tf32_truncate(k4.x), tf32_truncate(k4.y), tf32_truncate(k4.z), tf32_truncate(k4.w));
          sv[v_offset(c, r)] = tf32_truncate(v4.x);
          sv[v_offset(c + 1, r)] = tf32_truncate(v4.y);
          sv[v_offset(c + 2, r)] = tf32_truncate(v4.z);
          sv[v_offset(c + 3, r)] = tf32_truncate(v4.w);
        }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      group_sync();
      clear(dots);
      warpgroup_fence_operand(dots);
      warpgroup_arrive();
      gemm(qk, dots, qthr.partition_fragment_A(sq), qthr.partition_fragment_B(key), dots);
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(dots);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int r = row + 8 * j;
        uint2 bits = {};
        if (q0 + r < rows)
          bits = reinterpret_cast<const uint2 *>(t.p[4])[(b * mask_qt * 16 + q0 + r) * kt + col];
        float maxval = mx[j];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          unsigned mask = (n < 4 ? bits.x : bits.y) >> (8 * (n % 4) + 2 * sub);
#pragma unroll
          for (int l = 0; l < 2; ++l) {
            int i = 4 * n + 2 * j + l;
            dots(i) = (mask & (1U << l)) ? dots(i) * __int_as_float(t.a[11]) : -CUDART_INF_F;
            maxval = fmaxf(maxval, dots(i));
          }
        }
        maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffff, maxval, 1));
        maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffff, maxval, 2));
        float safe = maxval == -CUDART_INF_F ? 0.f : maxval;
        float alpha = expf(mx[j] - safe), sum = 0.f;
        mx[j] = maxval;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          float p0 = expf(dots(4 * n + 2 * j) - safe), p1 = expf(dots(4 * n + 2 * j + 1) - safe);
          sum += p0 + p1;
          int c = 8 * n + 2 * sub;
          *reinterpret_cast<float2 *>(sp + p_offset(r, c)) =
              make_float2(tf32_truncate(p0), tf32_truncate(p1));
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        denom[j] = denom[j] * alpha + sum;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          out(4 * n + 2 * j) *= alpha;
          out(4 * n + 2 * j + 1) *= alpha;
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      group_sync();
      warpgroup_fence_operand(out);
      warpgroup_arrive();
      gemm(pv, out, vthr.partition_fragment_A(prob), vthr.partition_fragment_B(value), out);
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(out);
      group_sync();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int r = q0 + row + 8 * j;
      if (r < rows) {
        float inv = denom[j] ? 1.f / denom[j] : 0.f;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          int c = 8 * n + 2 * sub;
          *reinterpret_cast<float2 *>(t.ptr(3) + b * t.a[9] + r * t.a[10] + h + c) =
              make_float2(out(4 * n + 2 * j) * inv, out(4 * n + 2 * j + 1) * inv);
        }
      }
    }
    group_sync();
  }
  if constexpr (Packed) {
    if (threadIdx.x == 0)
      for (int i = 0; i < 2; ++i)
        asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(
                         (uint32_t)__cvta_generic_to_shared(bar + i))
                     : "memory");
  }
}

__device__ inline void attention(const Task &t, float *tile) {
  if (t.a[12] == 3)
    attention_tiled<true>(t, tile);
  else if (t.a[12] == 2)
    attention_tiled<false>(t, tile);
  else if (t.a[12])
    attention_wmma(t, tile);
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
  auto *timeline = reinterpret_cast<uint64_t *>(t->p[9]);
  bool trace = reinterpret_cast<uintptr_t>(timeline) > 1 && threadIdx.x == 0;
  if (trace)
    timeline[3 * blockIdx.x] = cuda::ptx::get_sreg_globaltimer();
  // Only CTAs that own tiles acquire and publish. CTA zero accounts for the
  // idle CTAs in the original grid-sized completion counter.
  int active = min(int(gridDim.x), int(unsigned(t->a[15]) >> 16));
  if (active && blockIdx.x >= active) {
    if (trace) {
      auto now = cuda::ptx::get_sreg_globaltimer();
      timeline[3 * blockIdx.x + 1] = timeline[3 * blockIdx.x + 2] = now;
    }
    group_sync();
    free.push(threadIdx.x, mask);
    return;
  }
  int dependencies = t->a[15] & 65535;
  if (threadIdx.x == 0 && t->before) {
    if (dependencies == 1)
      await_counter(t->before);
    else {
      for (int i = 0; i < dependencies; ++i)
        await_counter(t->after + t->before[i]);
    }
  }
  group_sync();
  if (trace)
    timeline[3 * blockIdx.x + 1] = cuda::ptx::get_sreg_globaltimer();
  auto *scratch =
      t->p[9] ? static_cast<Task *>(get_slot_address(smem, rowDescriptorSlots)) + 1 : t + 1;
  work(*t, reinterpret_cast<float *>(scratch));
  asm volatile("fence.proxy.async.global;" ::: "memory");
  group_sync();
  if (threadIdx.x == 0) {
    if (trace)
      timeline[3 * blockIdx.x + 2] = cuda::ptx::get_sreg_globaltimer();
    cuda::atomic_ref<int, cuda::thread_scope_device> pending(*t->after);
    pending.fetch_sub(active && blockIdx.x == 0 ? gridDim.x - active + 1 : 1,
                      cuda::memory_order_acq_rel);
  }
  free.push(threadIdx.x, mask);
}
} // namespace row_tasks
