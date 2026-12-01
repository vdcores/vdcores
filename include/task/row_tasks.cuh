#pragma once

#include <cuda/atomic>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/tensor.hpp>
#include <math_constants.h>
#include <mma.h>

namespace row_tasks {

// The first one or two 128-thread warpgroups execute row tiles. The
// remaining warps independently execute the memory instruction image.
__device__ inline unsigned compute_groups() { return blockDim.x > numThreads ? 2 : 1; }
__device__ inline unsigned instruction_thread() { return threadIdx.x; }
__device__ inline unsigned compute_group() { return threadIdx.x / 128; }
__device__ inline unsigned row_thread() { return threadIdx.x % 128; }
__device__ inline void instruction_sync() {
  if (compute_groups() == 2) __sync_barrier<10, 256>();
  else __sync_compute_group(128);
}

// One TMA-loaded descriptor per task. The remainder of its shared allocation
// is private tile scratch. Python's row_tasks.py packs this 160-byte ABI.
struct alignas(16) Task {
  int *before, *after;
  void *p[10];
  int a[16];

  __device__ bool placed() const { return unsigned(a[15]) & (1u << 30); }
  __device__ unsigned active() const {
    return (unsigned(a[15]) >> 16) & (placed() ? 0x1fff : 0x3fff);
  }
  __device__ unsigned cta_rank() const {
    unsigned start = ((unsigned(a[15]) >> 8) & 255) | ((unsigned(a[15]) >> 21) & 256);
    return blockIdx.x - (placed() ? start : 0u);
  }
  __device__ unsigned rank() const { return cta_rank() * compute_groups() + compute_group(); }
  __device__ unsigned stride() const { return (placed() ? active() : gridDim.x) * compute_groups(); }

  template <class T = float> __device__ T *ptr(int i) const { return static_cast<T *>(p[i]); }
};
static_assert(sizeof(Task) == 160);

// Logical indexing matches PyTorch views, including pitched crops, storage
// offsets and broadcast batches. Contiguous operands use a single pointer load.
template <class T> struct RowInput {
  const T *base;
  const RowOperand *view;
  int64_t position;
  __device__ RowInput operator+(int64_t n) const { return {base, view, position + n}; }
  __device__ T operator[](int64_t n) const {
    n += position;
    if (!view || !view->layout) return base[n];
    if (view->layout == 1) return base[n % view->batch_elements];
    int64_t offset = 0;
    #pragma unroll
    for (int dim = 3; dim > 0; --dim) {
      offset += (n % view->shape[dim]) * view->strides[dim];
      n /= view->shape[dim];
    }
    return base[offset + n * view->strides[0]];
  }
};
template <class T = float>
__device__ inline RowInput<T> row_input(const Task &t, int ptr) {
  const auto &layouts = row_input_layouts();
  const int ix = ptr == 4 ? 2 : ptr;
  return {t.ptr<T>(ptr), t.a[15] < 0 && layouts.strided[ix] ? &layouts.view[ix] : nullptr, 0};
}

__device__ inline __half *half_panel(void *ptr, int b, int stride, int row, int col, int width) {
  int pos = (row % 64) * 64 + (col % 64);
  return reinterpret_cast<__half *>(ptr) + b * (2 * stride) + (row / 64) * 64 * width +
         (col / 64) * 4096 + (pos ^ ((pos >> 3) & 56));
}
struct StageBarriers {
  uint64_t bar[3];
  unsigned phases[2];
};
__device__ inline StageBarriers &row_stages() {
  __shared__ StageBarriers state[2];
  return state[compute_group()];
}
__device__ inline void initialize_stages() {
  if (row_thread() == 0 && compute_group() < compute_groups()) {
    auto &state = row_stages();
    for (int i = 0; i < 3; ++i)
      cute::initialize_barrier(state.bar[i]);
    state.phases[0] = state.phases[1] = 0;
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
}
__device__ inline void group_sync() {
  if (compute_group() == 0) __sync_compute_group(128);
  else __sync_barrier<9, 128>();
}

__device__ inline float warp_sum(float x) {
#pragma unroll
  for (int delta = 16; delta; delta >>= 1)
    x += __shfl_xor_sync(0xffffffff, x, delta);
  return x;
}

__device__ inline float vision_gelu(float x) {
  return 0.5f*x*(1.f+tanhf(0.7978845608028654f*(x+0.044715f*x*x*x)));
}

__device__ inline float projection_output(const Task &t, float value, int col) {
  value += t.p[2] ? t.ptr(2)[col] : 0.f;
  if (t.a[8] == 1)
    return fmaxf(0.f, value);
  if (t.a[8] == 3) return vision_gelu(value);
  if (t.a[8] == 4) return value >= 0.f ? value : 0.01f*value;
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
__device__ inline int value_row(int r) { return (r & ~3) | ((r & 1) << 1) | ((r & 2) >> 1); }

__device__ inline int panel_offset(int row, int col, int width, bool swizzle_v) {
  int r = row % 64, c = col % 32;
  if (swizzle_v && col >= 2 * (width / 3))
    r = value_row(r);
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
    t.ptr(3)[batch * t.a[6] + panel + panel_offset(row, col, t.a[3], t.a[9] == 2)] =
        tf32_truncate(value);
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
  const int tid = row_thread(), warp = tid / 32;
  float *sa = shared, *sw = sa + M * K;
  int mt = (rows + M - 1) / M, nt = (n + N - 1) / N;
  for (int tile = t.rank(); tile < batches * mt * nt; tile += t.stride()) {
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
  const int sub = row_thread() % 4;
  const int first_row = row + row_thread() / 32 * 16 + row_thread() / 4 % 8;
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
        } else if (t.a[8] == 4) {
          v=make_float2(v.x>=0.f ? v.x : .01f*v.x, v.y>=0.f ? v.y : .01f*v.y);
        } else if (t.a[8] == 3) {
          v=make_float2(vision_gelu(v.x),vision_gelu(v.y));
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

// A 64-row matrix tile contains complete point neighborhoods. Reduce the
// register result here and write just the pooled channels to the next layer.
template <int N, class Fragment>
__device__ __forceinline__ void write_neighbor_max(const Task &t, Fragment &acc, int batch,
                                                int row, int col, float *tile) {
  const int rows = t.a[1], width = t.a[3], neighbors = t.a[10];
  const int tid = row_thread(), first = tid / 32 * 16 + tid / 4 % 8;
  const int *indices = t.ptr<int>(6) + batch * rows + row;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int r = first + 8 * j;
    bool valid = row + r < rows && indices[r] >= 0;
#pragma unroll
    for (int i = 0; i < N / 8; ++i) {
      int c = 8 * i + 2 * (tid % 4);
      float2 bias = t.p[2] ? *reinterpret_cast<const float2 *>(t.ptr(2) + col + c) : float2{};
      float2 value = make_float2(acc(4 * i + 2 * j) + bias.x, acc(4 * i + 2 * j + 1) + bias.y);
      *reinterpret_cast<float2 *>(tile + r * N + c) =
          valid ? value : make_float2(-CUDART_INF_F, -CUDART_INF_F);
    }
  }
  group_sync();
  for (int i = tid; i < (64 / neighbors) * N; i += 128) {
    int start = (i / N) * neighbors, c = i % N;
    if (row + start >= rows) continue;
    float value = 0.f;
    if (indices[start] >= 0) {
      value = tile[start * N + c];
      for (int j = 1; j < neighbors; ++j) {
        float next = tile[(start + j) * N + c];
        asm("max.NaN.f32 %0, %1, %2;" : "=f"(value) : "f"(value), "f"(next));
      }
    }
    t.ptr(3)[batch * t.a[6] + ((row + start) / neighbors) * width + col + c] = value;
  }
  group_sync();
}

// Gather the accumulator into whole panels and publish each with one bulk store.
// Initialize masked tail rows here so every invocation can reuse arbitrary IPC storage.
template <int N, class Fragment>
__device__ inline void write_panels(const Task &t, Fragment &acc, int b, int row, int col,
                                    float *tile) {
  int sub = row_thread() % 4;
  int first = row + row_thread() / 32 * 16 + row_thread() / 4 % 8;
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
          tile[(i / 4) * 2048 + panel_offset(r, c, t.a[3], t.a[9] == 2)] = tf32_truncate(v);
        }
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  group_sync();
  if (row_thread() == 0) {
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
  auto thr = mma.get_slice(row_thread());
  auto coords = make_identity_tensor(Shape<_64, Int<N>>{});
  auto accum = thr.partition_fragment_C(coords);
  auto *bar = reinterpret_cast<uint64_t *>(scratch);
  // Allocation starts on an 8 KiB boundary. SW128 requires a known swizzle origin.
  float *tiles = reinterpret_cast<float *>(reinterpret_cast<char *>(scratch) + 1024 - sizeof(Task));
  int rows = t.a[1], k = t.a[2], n = t.a[3], mt = (rows + 63) / 64, nt = (n + N - 1) / N;
  if (t.rank() >= t.a[0] * mt * nt)
    return;
  constexpr int stages = 4;
  unsigned phases = 0;
  if (row_thread() == 0) {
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
  for (int work = t.rank(); work < t.a[0] * mt * nt; work += t.stride()) {
    int b = work / (mt * nt), row = work / nt % mt * 64, col = work % nt * N;
    const int chunks = (k + depth - 1) / depth;
    if (row_thread() == 0)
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
      if (row_thread() == 0) {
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
  if (row_thread() == 0) {
    for (int i = 0; i < stages; ++i)
      asm volatile(
          "mbarrier.inval.shared::cta.b64 [%0];" ::"r"((uint32_t)__cvta_generic_to_shared(bar + i))
          : "memory");
  }
}

template <int N, bool Qkv, class Fragment>
__device__ inline void write_dense_projection(const Task &t, Fragment &acc, int batch, int row,
                                              int col, float *tiles) {
  int sub = row_thread() % 4;
  int first = row_thread() / 32 * 16 + row_thread() / 4 % 8;
  bool transpose = Qkv && col >= 2 * (t.a[3] / 3);
#pragma unroll
  for (int i = 0; i < N / 8; ++i) {
    int c = 8 * (i % 4) + 2 * sub;
    float2 bias = *reinterpret_cast<const float2 *>(t.ptr(2) + col + 8 * i + 2 * sub);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int r = first + 8 * j;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float x = acc(4 * i + 2 * j + e) + (e ? bias.y : bias.x);
        if constexpr (Qkv)
          x = row + r < t.a[1] ? tf32_truncate(x) : 0.f;
        else
          x = 0.5f * x * (1.f + erff(x * 0.7071067811865475f));
        int vr = t.a[9] == 2 ? value_row(r) : r;
        int pos = transpose ? (vr / 32) * 1024 + (c + e) * 32 + vr % 32 : r * 32 + c + e;
        tiles[(i / 4) * 2048 + (pos ^ ((pos >> 3) & 28))] = x;
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  group_sync();
  if (row_thread() == 0) {
    if constexpr (Qkv) {
#pragma unroll
      for (int h = 0; h < N / 32; ++h)
        cute::SM90_BULK_COPY_S2G::copy(
            tiles + h * 2048, t.ptr(3) + batch * t.a[6] + (col / 32 + h) * t.a[7] + row / 64 * 2048,
            8192);
    } else {
      const char *map = static_cast<const char *>(t.p[5]) + 128 * (t.a[13] >> 1);
      cute::SM90_TMA_STORE_4D::copy(map, tiles, 0, row, col / 32, batch);
    }
    cuda::ptx::cp_async_bulk_commit_group();
    cuda::ptx::cp_async_bulk_wait_group(cuda::ptx::n32_t<0>{});
  }
  group_sync();
}

template <int N, class Fragment>
__device__ inline void write_gated_projection(const Task &t, Fragment &acc, int b, int row, int col,
                                              float *tiles) {
  int sub = row_thread() % 4, first = row_thread() / 32 * 16 + row_thread() / 4 % 8;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int r = first + 8 * j;
    if (row + r >= t.a[1])
      continue;
    const float *gate = t.ptr(8) + int(t.ptr<bool>(7)[b * t.a[1] + row + r]) * t.a[3] + col;
    const float *base = t.ptr(6) + b * t.a[10] + (row + r) * t.a[11] + col;
#pragma unroll
    for (int i = 0; i < N / 8; ++i) {
      int c = 8 * i + 2 * sub;
      float2 bias = *reinterpret_cast<const float2 *>(t.ptr(2) + col + c);
      float2 g = *reinterpret_cast<const float2 *>(gate + c);
      float2 x = *reinterpret_cast<const float2 *>(base + c);
      float2 y = make_float2(fmaf(g.x, acc(4 * i + 2 * j) + bias.x, x.x),
                             fmaf(g.y, acc(4 * i + 2 * j + 1) + bias.y, x.y));
      int pos = r * 32 + c % 32;
      *reinterpret_cast<float2 *>(tiles + (i / 4) * 2048 + (pos ^ ((pos >> 3) & 28))) = y;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  group_sync();
  if (row_thread() == 0) {
    const char *map = static_cast<const char *>(t.p[5]) + 128 * (t.a[13] >> 1);
    cute::SM90_TMA_STORE_4D::copy(map, tiles, 0, row, col / 32, b);
    cuda::ptx::cp_async_bulk_commit_group();
    cuda::ptx::cp_async_bulk_wait_group(cuda::ptx::n32_t<0>{});
  }
  group_sync();
}

// Map K as (column within a 32-wide panel, panel number). TMA lays out a
// group of complete SW128 panels in shared memory with one copy per operand.
template <int N, int Group = 4, bool Pool = false>
__device__ __noinline__ void linear_grouped(const Task &t, float *scratch) {
  using namespace cute;
  using Atom = conditional_t<N == 32, SM90_64x32x8_F32TF32TF32_SS_TN<>,
                             conditional_t<N == 64, SM90_64x64x8_F32TF32TF32_SS_TN<>,
                                           conditional_t<N == 96, SM90_64x96x8_F32TF32TF32_SS_TN<>,
                                                         SM90_64x128x8_F32TF32TF32_SS_TN<>>>>;
  auto la = tile_to_shape(GMMA::Layout_K_SW128_Atom<tfloat32_t>{}, Shape<_64, _32>{});
  auto lw = tile_to_shape(GMMA::Layout_K_SW128_Atom<tfloat32_t>{}, Shape<Int<N>, _32>{});
  auto mma = make_tiled_mma(MMA_Atom<Atom>{});
  auto thr = mma.get_slice(row_thread());
  auto accum = thr.partition_fragment_C(make_identity_tensor(Shape<_64, Int<N>>{}));
  auto &persistent = row_stages();
  auto *bar = persistent.bar;
  float *tiles = reinterpret_cast<float *>(reinterpret_cast<char *>(scratch) + 1024 - sizeof(Task));
  constexpr int ap = 64 * 32, wp = N * 32, stage = Group * (ap + wp);
  int rows = t.a[1], k = t.a[2], n = t.a[3], mt = (rows + 63) / 64, nt = (n + N - 1) / N;
  const int count = N >= 96 ? 384 / (32 * Group) : k / (32 * Group);
  if (row_thread() == 0) {
    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(t.p[4]) : "memory");
    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(t.p[5]) : "memory");
    if (N == 128 || (t.a[14] & 256)) {
      const char *map = static_cast<const char *>(t.p[5]) + 128 * (t.a[13] >> 1);
      asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(map) : "memory");
    }
  }
  unsigned phases = persistent.phases[0];
  for (int work = t.rank(); work < t.a[0] * mt * nt; work += t.stride()) {
    int b = work / (mt * nt), row = work / nt % mt * 64, col = work % nt * N;
    auto load = [&](int i) {
      if (row_thread() != 0)
        return;
      int idx = i % 2;
      float *dst = tiles + idx * stage;
      set_barrier_transaction_bytes(bar[idx], stage * sizeof(float));
      constexpr uint64_t hint = static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_NORMAL);
      SM90_TMA_LOAD_4D::copy(t.p[4], bar + idx, hint, dst, 0, row, i * Group, b);
      SM90_TMA_LOAD_3D::copy(t.p[5], bar + idx, hint, dst + Group * ap, 0, col, i * Group);
    };
    load(0);
    clear(accum);
    warpgroup_fence_operand(accum);
    warpgroup_arrive();
    for (int i = 0; i < count; ++i) {
      if (i + 1 < count)
        load(i + 1);
      int idx = i % 2;
      wait_barrier(bar[idx], (phases >> idx) & 1);
      phases ^= 1U << idx;
      float *base = tiles + idx * stage;
#pragma unroll
      for (int j = 0; j < Group; ++j) {
        auto a = make_tensor(make_smem_ptr(reinterpret_cast<tfloat32_t *>(base + j * ap)), la);
        auto w = make_tensor(
            make_smem_ptr(reinterpret_cast<tfloat32_t *>(base + Group * ap + j * wp)), lw);
        gemm(mma, accum, thr.partition_fragment_A(a), thr.partition_fragment_B(w), accum);
      }
      warpgroup_commit_batch();
      warpgroup_wait<0>();
    }
    warpgroup_fence_operand(accum);
    if constexpr (Pool)
      write_neighbor_max<N>(t, accum, b, row, col, tiles);
    else if constexpr (N == 96)
      write_dense_projection<N, true>(t, accum, b, row, col, tiles);
    else if constexpr (N == 128)
      write_dense_projection<N, false>(t, accum, b, row, col, tiles);
    else if (t.a[14] & 256)
      write_gated_projection<N>(t, accum, b, row, col, tiles);
    else if (t.a[9])
      write_panels<N>(t, accum, b, row, col, tiles);
    else
      write_tile<N>(t, accum, b, row, col);
  }
  if (row_thread() == 0)
    persistent.phases[0] = phases;
}

// Approximate erf(x / sqrt(2)) to float precision before narrowing the result.
__device__ inline float gelu_scaled(float x) {
  float z = fminf(x * x * 0.0625f, 2.25f);
  float p = fmaf(0.0308115675f, z, -0.1415091833f);
  p = fmaf(p, z, 0.2618999717f);
  p = fmaf(p, z, -0.2271891474f);
  p = fmaf(p, z, -0.0082543754f);
  p = fmaf(p, z, 0.5813247010f);
  p = fmaf(p, z, 0.7978850009f);
  float y;
  asm("tanh.approx.f32 %0,%1;" : "=f"(y) : "f"(x * p));
  return 256.f * x * (1.f + y);
}
template <bool Qkv, int N, class Fragment>
__device__ void store_half_strips(const Task &t, Fragment &acc, int row, int col,
                                  cute::half_t *tiles) {
  int tid = row_thread(), lane = tid % 32, warp = tid / 32, sub = lane % 4;
  bool transpose = Qkv && col >= 2 * (t.a[3] / 3);
#pragma unroll
  for (int start = 0; start < N; start += 16) {
    uint32_t pairs[4];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      int i = start / 8 + n;
      float2 bias = *reinterpret_cast<const float2 *>(t.ptr(2) + col + 8 * i + 2 * sub);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float x = acc(4 * i + 2 * j) + bias.x, y = acc(4 * i + 2 * j + 1) + bias.y;
        __half2 pair;
        if constexpr (Qkv) {
          if (row + warp * 16 + lane / 4 + j * 8 >= t.a[1])
            x = y = 0.f;
          pair = __halves2half2(__float2half_rz(512.f * x), __float2half_rz(512.f * y));
        } else {
          auto gelu = [](float v) { return gelu_scaled(v); };
          pair = __floats2half2_rn(gelu(x), gelu(y));
        }
        reinterpret_cast<__half2 *>(pairs)[2 * n + j] = pair;
      }
    }
    int matrix = lane / 8, r = warp * 16 + 8 * (matrix % 2), c = start + 8 * (matrix / 2);
    constexpr int width = Qkv ? 32 : 64;
    int pos = transpose ? (c % 32 + lane % 8) * 64 + r : (r + lane % 8) * width + c % width;
    auto *ptr =
        tiles + (start / width) * width * 64 + (pos ^ ((pos >> 3) & (transpose || !Qkv ? 56 : 24)));
    unsigned address = __cvta_generic_to_shared(ptr);
    if (transpose)
      asm volatile(
          "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(address),
          "r"(pairs[0]), "r"(pairs[1]), "r"(pairs[2]), "r"(pairs[3])
          : "memory");
    else
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(address),
                   "r"(pairs[0]), "r"(pairs[1]), "r"(pairs[2]), "r"(pairs[3])
                   : "memory");
  }
}
template <int N, class Fragment>
__device__ void write_qkv_half(const Task &t, Fragment &acc, int b, int row, int col,
                               cute::half_t *tiles) {
  store_half_strips<true, N>(t, acc, row, col, tiles);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  group_sync();
  if (row_thread() == 0) {
#pragma unroll
    for (int j = 0; j < N / 32; ++j)
      cute::SM90_BULK_COPY_S2G::copy(
          tiles + j * 2048,
          t.ptr<__half>(3) + b * t.a[6] + (col / 32 + j) * t.a[7] + row / 64 * 2048, 4096);
    cuda::ptx::cp_async_bulk_commit_group();
    cuda::ptx::cp_async_bulk_wait_group(cuda::ptx::n32_t<0>{});
  }
  group_sync();
}

template <int N, class Fragment>
__device__ void write_half_gelu(const Task &t, Fragment &acc, int b, int row, int col,
                                cute::half_t *tiles) {
  store_half_strips<false, N>(t, acc, row, col, tiles);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  group_sync();
  if (row_thread() == 0) {
    cute::SM90_BULK_COPY_S2G::copy(tiles, half_panel(t.p[3], b, t.a[6], row, col, t.a[3]),
                                   64 * N * 2);
    cuda::ptx::cp_async_bulk_commit_group();
    cuda::ptx::cp_async_bulk_wait_group(cuda::ptx::n32_t<0>{});
  }
  group_sync();
}
// The camera tower keeps an FP32 residual while passing scaled 64x64
// activation panels between the two MLP projections.
template <int N, class Fragment>
__device__ __forceinline__ void write_vision_half(const Task &t, Fragment &acc, int row, int col) {
  int first = row_thread() / 32 * 16 + row_thread() / 4 % 8;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int r = row + first + j * 8;
#pragma unroll
    for (int i = 0; i < N / 8; ++i) {
      int c = col + i * 8 + 2 * (row_thread() % 4);
      float2 bias = t.ptr<float2>(2)[c / 2];
      float scale = t.p[6] ? 0x1p-16f : 0x1p-20f;
      float x = fmaf(acc(4 * i + 2 * j), scale, bias.x);
      float y = fmaf(acc(4 * i + 2 * j + 1), scale, bias.y);
      if (t.a[8] == 3) {
        __half2 v = r < t.a[1] ? __floats2half2_rn(4.f * vision_gelu(x), 4.f * vision_gelu(y))
                               : __float2half2_rn(0.f);
        *reinterpret_cast<__half2 *>(half_panel(t.p[3], 0, 0, r, c, t.a[3])) = v;
      } else if (r < t.a[1] && (t.a[9] == 8 || t.a[9] == 10) && !t.p[6]) {
        // Keep the high and first-order residual for each channel together,
        // and make each head's keys and values contiguous across all pixels.
        constexpr int patches = 196;
        int view = r / patches, token = r % patches;
        int index = ((view * (t.a[3] / 64) + c / 64) * patches + token) * 64 + c % 64;
        auto parts = [](float v) {
          __half hi = __float2half_rn(v);
          return __halves2half2(hi, __float2half_rn((v - __half2float(hi)) * 1024.f));
        };
        if (t.a[9] == 10) {
          // Separate high and residual planes can each be loaded by one TMA.
          // Pad the final 32-query tile of the 196-token camera head.
          constexpr int pitch = 224 * 64;
          auto *hi = t.ptr<__half>(3) + (view * (t.a[3] / 64) + c / 64) * (2 * pitch);
          const int at = token * 64 + c % 64;
          __half2 px = parts(x), py = parts(y);
          *reinterpret_cast<__half2 *>(hi + at) = __lows2half2(px, py);
          *reinterpret_cast<__half2 *>(hi + pitch + at) = __highs2half2(px, py);
          if (token < 224 - patches) {
            *reinterpret_cast<__half2 *>(hi + at + patches * 64) = __float2half2_rn(0.f);
            *reinterpret_cast<__half2 *>(hi + pitch + at + patches * 64) = __float2half2_rn(0.f);
          }
        } else {
          t.ptr<__half2>(3)[index] = parts(x);
          t.ptr<__half2>(3)[index + 1] = parts(y);
        }
      } else if (r < t.a[1]) {
        if (t.p[6]) {
          float2 base = *reinterpret_cast<const float2 *>(t.ptr(6) + r * t.a[11] + c);
          x += base.x;
          y += base.y;
        }
        *reinterpret_cast<float2 *>(t.ptr(3) + r * t.a[7] + c) = make_float2(x, y);
      }
    }
  }
}

template <int N, int Group = 4, bool Vision = false>
__device__ __noinline__ void linear_half_grouped(const Task &t, float *scratch) {
  using namespace cute;
  using Atom = conditional_t<
      N == 16, SM90_64x16x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>,
      conditional_t<
          N == 32, SM90_64x32x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>,
          conditional_t<
              N == 64, SM90_64x64x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>,
              conditional_t<N == 96, SM90_64x96x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>,
                            SM90_64x128x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>>>>>;
  auto la = tile_to_shape(GMMA::Layout_K_SW128_Atom<half_t>{}, Shape<_64, _64>{});
  auto lw = tile_to_shape(GMMA::Layout_K_SW128_Atom<half_t>{}, Shape<Int<N>, _64>{});
  auto mma = make_tiled_mma(MMA_Atom<Atom>{});
  auto thr = mma.get_slice(row_thread());
  auto accum = thr.partition_fragment_C(make_identity_tensor(Shape<_64, Int<N>>{}));
  auto &state = row_stages();
  auto *bar = state.bar;
  half_t *tiles =
      reinterpret_cast<half_t *>(reinterpret_cast<char *>(scratch) + 1024 - sizeof(Task));
  constexpr int ap = 64 * 64, wp = N * 64, stage = Group * (ap + wp);
  int rows = t.a[1], k = t.a[2], n = t.a[3], mt = (rows + 63) / 64, nt = (n + N - 1) / N;
  const int count = N >= 96 ? 384 / (64 * Group) : k / (64 * Group);
  if (row_thread() == 0) {
    if (t.a[14] & 256) {
      const char *map = static_cast<const char *>(t.p[5]) + 128 * (t.a[13] >> 1);
      asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(map) : "memory");
    }
  }
  unsigned phases = state.phases[0];
  for (int work = t.rank(); work < t.a[0] * mt * nt; work += t.stride()) {
    int b = work / (mt * nt), row = work / nt % mt * 64, col = work % nt * N;
    auto load = [&](int i) {
      if (row_thread() != 0)
        return;
      int idx = i % 2;
      half_t *dst = tiles + idx * stage;
      set_barrier_transaction_bytes(bar[idx], stage * sizeof(half_t));
      SM90_BULK_COPY_G2S::copy(half_panel(t.p[0], b, t.a[4], row, i * Group * 64, k), bar + idx,
                               dst, Group * ap * 2);
      SM90_BULK_COPY_G2S::copy(t.ptr<half_t>(1) + col * k + i * Group * wp, bar + idx,
                               dst + Group * ap, Group * wp * 2);
    };
    load(0);
    clear(accum);
    warpgroup_fence_operand(accum);
    warpgroup_arrive();
    for (int i = 0; i < count; ++i) {
      if (i + 1 < count)
        load(i + 1);
      int idx = i % 2;
      wait_barrier(bar[idx], (phases >> idx) & 1);
      phases ^= 1U << idx;
      half_t *base = tiles + idx * stage;
#pragma unroll
      for (int j = 0; j < Group; ++j) {
        auto a = make_tensor(make_smem_ptr(reinterpret_cast<half_t *>(base + j * ap)), la);
        auto w =
            make_tensor(make_smem_ptr(reinterpret_cast<half_t *>(base + Group * ap + j * wp)), lw);
        gemm(mma, accum, thr.partition_fragment_A(a), thr.partition_fragment_B(w), accum);
      }
      warpgroup_commit_batch();
      warpgroup_wait<0>();
    }
    warpgroup_fence_operand(accum);
    if constexpr (Vision) {
      write_vision_half<N>(t, accum, row, col);
    } else {
      for (int i = 0; i < size(accum); ++i)
        accum(i) *= 0x1p-23f;
      if constexpr (N == 96) {
        if (t.a[9] == 3)
          write_qkv_half<N>(t, accum, b, row, col, tiles);
        else
          write_dense_projection<N, true>(t, accum, b, row, col, reinterpret_cast<float *>(tiles));
      } else if constexpr (N == 128)
        write_half_gelu<N>(t, accum, b, row, col, tiles);
      else if constexpr (N == 16) {
        int sub = row_thread() % 4, first = row_thread() / 32 * 16 + row_thread() / 4 % 8;
  #pragma unroll
        for (int j = 0; j < 2; ++j) {
          int r = row + first + 8 * j;
          if (r >= rows)
            continue;
          const float *gate = t.ptr(8) + int(t.ptr<bool>(7)[b * rows + r]) * n;
  #pragma unroll
          for (int i = 0; i < 2; ++i) {
            int c = col + 8 * i + 2 * sub;
            auto x = *reinterpret_cast<const float2 *>(t.ptr(6) + b * t.a[10] + r * t.a[11] + c);
            auto g = *reinterpret_cast<const float2 *>(gate + c);
            auto bias = *reinterpret_cast<const float2 *>(t.ptr(2) + c);
            *reinterpret_cast<float2 *>(t.ptr(3) + b * t.a[6] + r * t.a[7] + c) =
                make_float2(fmaf(g.x, accum(4 * i + 2 * j) + bias.x, x.x),
                            fmaf(g.y, accum(4 * i + 2 * j + 1) + bias.y, x.y));
          }
        }
      } else if constexpr (N == 64) {
        if (t.a[9] == 3)
          write_qkv_half<N>(t, accum, b, row, col, tiles);
        else if (t.a[8] == 2)
          write_half_gelu<N>(t, accum, b, row, col, tiles);
        else
          write_gated_projection<N>(t, accum, b, row, col, reinterpret_cast<float *>(tiles));
      } else
        write_gated_projection<N>(t, accum, b, row, col, reinterpret_cast<float *>(tiles));
    }
  }
  if (row_thread() == 0)
    state.phases[0] = phases;
}

// Small output heads expose parallelism across rows and output channels.
template <bool FullPrecision = false> __device__ inline void linear_skinny(const Task &t) {
  int rows = t.a[1], k = t.a[2], n = t.a[3], lane = row_thread() % 32;
  for (int job = t.rank() * 4 + row_thread() / 32; job < t.a[0] * rows * n; job += t.stride() * 4) {
    int c = job % n, r = job / n % rows, b = job / (n * rows);
    const float *x = t.ptr(0) + b * t.a[4] + r * t.a[5], *w = t.ptr(1) + c * k;
    float sum = 0.f;
    for (int j = lane; j < k; j += 32) {
      if constexpr (FullPrecision)
        sum = fmaf(x[j], w[j], sum);
      else
        sum = fmaf(nvcuda::wmma::__float_to_tf32(x[j]), nvcuda::wmma::__float_to_tf32(w[j]), sum);
    }
    sum = warp_sum(sum);
    if (lane == 0)
      store_projection(t, b, r, c, sum);
  }
}

// One warp owns a 16-by-8 tile of a small-row or unaligned projection. Register
// operands avoid a CTA-wide shared-memory exchange on each eight input channels.
__device__ inline void linear_warp(const Task &t) {
  int rows = t.a[1], k = t.a[2], n = t.a[3], mt = (rows + 15) / 16, nt = (n + 7) / 8;
  int lane = row_thread() % 32, quad = lane % 4, group = lane / 4;
  for (int job = t.rank() * 4 + row_thread() / 32; job < t.a[0] * mt * nt; job += t.stride() * 4) {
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

// FP32 patch convolution. Each CTA holds 32 pixels by 32 output channels
// and accumulates the convolution taps in their original C/Y/X order.
__device__ __noinline__ void patch_linear(const Task &t, float *scratch) {
  constexpr int side = 32;
  float *pixels = scratch, *weights = pixels + side * side;
  int tid = row_thread(), r0 = tid / 16 * 4, c0 = tid % 16;
  int rows = t.a[1], k = t.a[2], n = t.a[3];
  int row_tiles = (rows + 31) / 32, col_tiles = n / 32;
  for (int job = t.rank(); job < t.a[0] * row_tiles * col_tiles; job += t.stride()) {
    int b = job / (row_tiles * col_tiles), r = (job / col_tiles % row_tiles) * 32;
    int c = (job % col_tiles) * 32;
    float sums[4][2] = {};
    for (int z = 0; z < k; z += 32) {
      for (int i = tid; i < 1024; i += 128) {
        int y = i / 32, x = i % 32;
        pixels[i] = r + y < rows ? t.ptr(0)[b * t.a[4] + (r + y) * t.a[5] + z + x] : 0.f;
        weights[x * 33 + y] = t.ptr(1)[(c + y) * k + z + x];
      }
      group_sync();
#pragma unroll
      for (int l = 0; l < 32; ++l) {
        float w0 = weights[l * 33 + c0], w1 = weights[l * 33 + c0 + 16];
#pragma unroll
        for (int y = 0; y < 4; ++y) {
          float x = pixels[(r0 + y) * 32 + l];
          sums[y][0] = fmaf(x, w0, sums[y][0]);
          sums[y][1] = fmaf(x, w1, sums[y][1]);
        }
      }
      group_sync();
    }
    for (int y = 0; y < 4 && r + r0 + y < rows; ++y)
      for (int j = 0; j < 2; ++j)
        store_projection(t, b, r + r0 + y, c + c0 + j * 16, sums[y][j]);
  }
}

// Clock and absolute-position projections are immutable. Only a point's
// anchor and its evolving four channels enter the per-step dot product.
__device__ __noinline__ void token_input_projection(const Task &t) {
  int rows = t.a[1], n = t.a[3], points = t.a[10], anchors = t.a[12];
  for (int j = t.rank() * 128 + row_thread(); j < t.a[0] * rows * (n / 4); j += t.stride() * 128) {
    int col = j % (n/4), row = j / (n/4) % rows, b = j / (rows * (n/4));
    int full = row + t.a[11];
    bool pred = t.ptr<bool>(6)[b * rows + row];
    float4 value = t.ptr<float4>(2)[int(pred) * (n/4) + col];
    const float *mean = t.ptr(4) + (b * points + full % points) * anchors;
    const float *state = t.ptr(0) + b * t.a[4] + row * t.a[5];
    for (int k = 0; k < t.a[2]; ++k) {
      float v = k < anchors ? mean[k] : state[k-anchors];
      float4 w = t.ptr<float4>(1)[k*(n/4) + col];
      value.x = fmaf(v,w.x,value.x); value.y = fmaf(v,w.y,value.y);
      value.z = fmaf(v,w.z,value.z); value.w = fmaf(v,w.w,value.w);
    }
    float4 p = t.ptr<float4>(5)[(full / points) * (n/4) + col];
    *reinterpret_cast<float4 *>(t.ptr(3) + b * t.a[6] + row * t.a[7] + 4*col) =
        make_float4(fmaxf(value.x+p.x,0.f),fmaxf(value.y+p.y,0.f),
                    fmaxf(value.z+p.z,0.f),fmaxf(value.w+p.w,0.f));
  }
}

__device__ inline void linear(const Task &t, float *scratch) {
  if (t.a[9] == 6) return token_input_projection(t);
  if (t.a[14] & 4096) return linear_half_grouped<64, 3, true>(t, scratch);
  if (t.a[9] == 4) return linear_grouped<64, 2, true>(t, scratch);
  if (t.a[9] && !t.a[12] && t.a[1] % 64 && t.rank() == 0) {
    int pad = 64 - t.a[1] % 64, width = t.a[3];
    for (int i = row_thread(); i < t.a[0] * pad * width; i += 128) {
      int r = t.a[1] + (i / width) % pad, c = i % width;
      t.ptr(3)[(i / (pad * width)) * t.a[6] + (c / 32) * t.a[7] + (r / 64) * 2048 +
               panel_offset(r, c, width, t.a[9] == 2)] = 0.f;
    }
  }
  if (t.a[14] & 1024) {
    if (t.a[1] >= 32 && t.a[2] % 32 == 0 && t.a[3] % 32 == 0)
      return patch_linear(t, scratch);
    return linear_skinny<true>(t);
  }
  if (t.a[14] & 512) {
    if (t.a[12] == 16 && t.a[2] == 384)
      linear_half_grouped<16, 6>(t, scratch);
    else if (t.a[12] == 16)
      linear_half_grouped<16, 4>(t, scratch);
    else if (t.a[12] == 96)
      linear_half_grouped<96, 2>(t, scratch);
    else if (t.a[12] == 128)
      linear_half_grouped<128, 2>(t, scratch);
    else if (t.a[12] == 32)
      linear_half_grouped<32, 3>(t, scratch);
    else
      linear_half_grouped<64, 3>(t, scratch);
  } else if (t.a[3] <= 16)
    linear_skinny(t);
  else if (t.a[1] < 32 && !t.p[4])
    linear_warp(t);
  else if (t.a[12] == 96)
    linear_grouped<96, 1>(t, scratch);
  else if (t.a[12] == 128)
    linear_grouped<128, 1>(t, scratch);
  else if (t.a[14] && t.a[12] == 32)
    linear_grouped<32, 4>(t, scratch);
  else if (t.a[14])
    linear_grouped<64, 3>(t, scratch);
  else if (t.a[12] == 32)
    linear_tma<32>(t, scratch);
  else if (t.p[4])
    linear_tma<64>(t, scratch);
  else
    linear_unaligned(t, scratch);
}

__device__ __noinline__ void norm_half(const Task &t) {
  int lane = row_thread() % 32, step = t.stride() * 4;
  for (int item = t.rank() * 4 + row_thread() / 32; item < t.a[0] * t.a[1]; item += step) {
    int b = item / t.a[1], r = item % t.a[1];
    int packed = t.a[9] ? t.ptr<int>(4)[item] : int(t.ptr<bool>(4)[item]);
    int target = t.a[9] ? packed >> 1 : r;
    int mod = (packed & 1) ? 5 : 7;
    const float4 *src = reinterpret_cast<const float4 *>(t.ptr(0) + b * t.a[3] + r * t.a[4]);
    float4 v[3];
    float sum = 0.f, ss = 0.f, x0 = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      v[j] = src[lane + 32 * j];
      if (!j)
        x0 = __shfl_sync(0xffffffff, v[0].x, 0);
      v[j].x -= x0;
      v[j].y -= x0;
      v[j].z -= x0;
      v[j].w -= x0;
      sum += (v[j].x + v[j].y) + (v[j].z + v[j].w);
      ss = fmaf(v[j].x, v[j].x, ss);
      ss = fmaf(v[j].y, v[j].y, ss);
      ss = fmaf(v[j].z, v[j].z, ss);
      ss = fmaf(v[j].w, v[j].w, ss);
    }
#pragma unroll
    for (int s = 16; s; s /= 2) {
      sum += __shfl_xor_sync(0xffffffff, sum, s);
      ss += __shfl_xor_sync(0xffffffff, ss, s);
    }
    float mu = sum / 384.f, var = fmaxf(0.f, fmaf(-mu, mu, ss / 384.f));
    float inv = rsqrtf(var + __int_as_float(t.a[7]));
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      int c = lane + 32 * j;
      float4 s = t.ptr<float4>(mod)[c], add = t.ptr<float4>(mod + 1)[c];
      auto norm = [&](float x, float w, float bias) { return fmaf((x - mu) * inv, w, bias); };
      auto *dst = reinterpret_cast<__half2 *>(half_panel(t.p[1], b, t.a[5], target, 4 * c, 384));
      dst[0] = __floats2half2_rn(norm(v[j].x, s.x, add.x), norm(v[j].y, s.y, add.y));
      dst[1] = __floats2half2_rn(norm(v[j].z, s.z, add.z), norm(v[j].w, s.w, add.w));
    }
  }
}

// Keep a complete 384-channel row in registers across both reductions.
__device__ inline void norm384(const Task &t) {
  const int lane = row_thread() % 32;
  for (int i = t.rank() * 4 + row_thread() / 32; i < t.a[0] * t.a[1]; i += t.stride() * 4) {
    int b = i / t.a[1], r = i % t.a[1];
    auto *x = reinterpret_cast<const float4 *>(t.ptr(0) + b * t.a[3] + r * t.a[4]);
    int target = r;
    bool pred;
    if (t.a[9]) {
      int packed = t.ptr<int>(4)[i];
      target = packed >> 1;
      pred = packed & 1;
    } else
      pred = t.ptr<bool>(4)[i];
    auto *y = reinterpret_cast<float4 *>(t.ptr(1) + b * t.a[5] + target * t.a[6]);
    int mod = pred ? 5 : 7;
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
      float4 value = make_float4(affine(v[j].x, weight.x, bias.x, scale.x, shift.x),
                                 affine(v[j].y, weight.y, bias.y, scale.y, shift.y),
                                 affine(v[j].z, weight.z, bias.z, scale.z, shift.z),
                                 affine(v[j].w, weight.w, bias.w, scale.w, shift.w));
      y[c] = value;
    }
  }
}

// Affine LayerNorm followed by a per-channel scale and shift selected by row.
// Welford reduction in four-channel vectors and four warps, matching the
// reduction topology of the released SigLIP LayerNorm on Hopper.
struct Moments {
  float mean, m2, count;
};
__device__ inline Moments merge_moments(Moments low, Moments high) {
  float count = low.count + high.count, inv = __frcp_rn(count);
  float wl = low.count * inv, wh = high.count * inv, diff = low.mean - high.mean;
  return {wh * high.mean + wl * low.mean, high.m2 + low.m2 + diff * diff * high.count * wl, count};
}
__device__ __noinline__ void siglip_norm(const Task &t, float *scratch) {
  int tid = row_thread(), lane = tid % 32, warp = tid / 32;
  auto *warps = reinterpret_cast<Moments *>(scratch);
  for (int i = t.rank(); i < t.a[0] * t.a[1]; i += t.stride()) {
    int b = i / t.a[1], r = i % t.a[1], width = t.a[2];
    const float *x = t.ptr(0) + b * t.a[3] + r * t.a[4];
    float *y = t.ptr(1) + b * t.a[5] + r * t.a[6];
    Moments current{};
    for (int base = 4 * tid; base < width; base += 512) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float value = x[base + j], diff = value - current.mean;
        current.count += 1.f;
        current.mean = fmaf(diff, __frcp_rn(current.count), current.mean);
        current.m2 = fmaf(diff, value - current.mean, current.m2);
      }
    }
    for (int shift = 16; shift; shift /= 2) {
      Moments other{__shfl_down_sync(0xffffffff, current.mean, shift),
                    __shfl_down_sync(0xffffffff, current.m2, shift),
                    __shfl_down_sync(0xffffffff, current.count, shift)};
      current = merge_moments(current, other);
    }
    if (!lane)
      warps[warp] = current;
    group_sync();
    if (!tid) {
      auto m = merge_moments(merge_moments(warps[0], warps[2]), merge_moments(warps[1], warps[3]));
      warps[0] = {m.mean, rsqrtf(__fdiv_rn(m.m2, float(width)) + __int_as_float(t.a[7])), m.count};
    }
    group_sync();
    float mean = warps[0].mean, inv = warps[0].m2;
    if (t.a[12]) {
      for (int j = tid * 2; j < width; j += 256) {
        float lo = 64.f * fmaf(t.ptr(2)[j], (x[j] - mean) * inv, t.ptr(3)[j]);
        float hi = 64.f * fmaf(t.ptr(2)[j+1], (x[j+1] - mean) * inv, t.ptr(3)[j+1]);
        *reinterpret_cast<__half2 *>(half_panel(t.p[1], 0, 0, i, j, width)) = __floats2half2_rn(lo,hi);
      }
    } else {
      for (int j = tid; j < width; j += 128)
        y[j] = fmaf(t.ptr(2)[j], (x[j] - mean) * inv, t.ptr(3)[j]);
    }
    group_sync();
  }
}
__device__ inline void norm(const Task &t, float *scratch) {
  if (t.a[11])
    return siglip_norm(t, scratch);
  if (t.a[10])
    return norm_half(t);
  if (t.a[8])
    return norm384(t);
  int rows = t.a[1], width = t.a[2], lane = row_thread() % 32;
  for (int i = t.rank() * 4 + row_thread() / 32; i < t.a[0] * rows; i += t.stride() * 4) {
    int b = i / rows, r = i % rows;
    const float *x = t.ptr(0) + b * t.a[3] + r * t.a[4];
    int entry = t.a[9] ? t.ptr<int>(4)[i] : int(t.ptr<bool>(4)[i]);
    float *y = t.ptr(1) + b * t.a[5] + (t.a[9] ? entry >> 1 : r) * t.a[6];
    int s = (entry & 1) ? 5 : 7;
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
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * rows * width; i += t.stride() * 128) {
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
  int rows = t.a[1], heads = t.a[2], words = 2 * t.a[14], lane = row_thread() % 32;
  int padded_rows = (rows + 15) / 16 * 16;
  for (int i = t.rank() * 4 + row_thread() / 32; i < t.a[0] * rows * heads; i += t.stride() * 4) {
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
  const int tid = row_thread(), warp = tid / 32, lane = tid % 32;
  const int rows = t.a[1], heads = t.a[2], keys = t.a[13], kt = t.a[14], qt = (rows + 15) / 16;
  float *scores = tile + 64 * 32;
  for (int work = t.rank(); work < t.a[0] * qt * heads; work += t.stride()) {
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
template <bool Packed, bool Indexed = false, bool SwizzleV = false>
__device__ inline void attention_tiled(const Task &t, float *scratch) {
  using namespace cute;
  using QK = SM90_64x64x8_F32TF32TF32_SS_TN<>;
  using PV =
      conditional_t<Indexed, SM90_64x32x8_F32TF32TF32_RS_TN<>, SM90_64x32x8_F32TF32TF32_SS_TN<>>;
  auto qk = make_tiled_mma(MMA_Atom<QK>{});
  auto pv = make_tiled_mma(MMA_Atom<PV>{});
  auto qthr = qk.get_slice(row_thread());
  auto vthr = pv.get_slice(row_thread());
  auto lq = tile_to_shape(GMMA::Layout_K_SW128_Atom<tfloat32_t>{}, Shape<_64, _32>{});
  auto lv = tile_to_shape(GMMA::Layout_K_SW128_Atom<tfloat32_t>{}, Shape<_32, _64>{});
  auto lp = tile_to_shape(GMMA::Layout_K_SW128_Atom<tfloat32_t>{}, Shape<_64, _64>{});
  float *s = reinterpret_cast<float *>(reinterpret_cast<char *>(scratch) + 1024 - sizeof(Task));
  float *banks = s + 2048, *sp = banks + (Packed ? 8192 : 4096);
  auto *bar = reinterpret_cast<uint64_t *>(scratch);
  int phase[2] = {};
  if constexpr (Packed) {
    if (row_thread() == 0) {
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
  int tid = row_thread(), sub = tid % 4, row = tid / 32 * 16 + tid / 4 % 8;
  int rows = t.a[1], heads = t.a[2], keys = t.a[13], kt = t.a[14];
  int qt = (rows + 63) / 64, mask_qt = (rows + 15) / 16;
  for (int work = t.rank(); work < t.a[0] * qt * heads; work += t.stride()) {
    int b = work / (qt * heads), q0 = work / heads % qt * 64, h = work % heads * 32;
    unsigned active_panels = 0, full_panels = 0;
    if constexpr (Indexed) {
      uint2 flags = t.ptr<uint2>(6)[b * qt + q0 / 64];
      active_panels = flags.x;
      full_panels = flags.y;
    }
    auto prefetch = [&](int col, int idx, bool first) {
      if (tid != 0)
        return;
      int head = h / 32;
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
      if (Indexed ? active_panels != 0 : kt != 0)
        prefetch(Indexed ? __ffs(active_panels) - 1 : 0, 0, true);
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
    auto registers = make_tensor<tfloat32_t>(Shape<_4, _1, _8>{});
    auto words = recast<uint32_t>(registers);
    for (int iter = 0; Indexed ? active_panels != 0 : iter < kt; ++iter) {
      int col = Indexed ? __ffs(active_panels) - 1 : iter;
      if constexpr (Indexed)
        active_panels &= active_panels - 1;
      int idx = Packed ? iter % 2 : 0;
      float *sk = banks + 4096 * idx, *sv = sk + 2048;
      auto key = make_tensor(operand(sk), lq);
      auto value = make_tensor(operand(sv), lv);
      if constexpr (Packed) {
        if (Indexed ? active_panels != 0 : col + 1 < kt)
          prefetch(Indexed ? __ffs(active_panels) - 1 : col + 1, idx ^ 1, false);
        wait_barrier(bar[idx], phase[idx]);
        phase[idx] ^= 1;
      }
      if constexpr (!Indexed) {
        bool active = false;
        for (int j = 0; j < 4 && q0 / 16 + j < mask_qt; ++j)
          active |= t.ptr<bool>(5)[(b * mask_qt + q0 / 16 + j) * kt + col];
        if (!active) {
          if constexpr (Packed)
            group_sync();
          continue;
        }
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
      if constexpr (!Packed) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        group_sync();
      }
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
        bool full = Indexed && (full_panels & (1U << col));
        uint2 bits = {};
        if (!full && q0 + r < rows)
          bits = reinterpret_cast<const uint2 *>(t.p[4])[(b * mask_qt * 16 + q0 + r) * kt + col];
        float maxval = mx[j];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          unsigned mask = (n < 4 ? bits.x : bits.y) >> (8 * (n % 4) + 2 * sub);
#pragma unroll
          for (int l = 0; l < 2; ++l) {
            int i = 4 * n + 2 * j + l;
            dots(i) = (full || (mask & (1U << l)))
                          ? dots(i) * (__int_as_float(t.a[11]) * 1.4426950408889634f)
                          : -CUDART_INF_F;
            maxval = fmaxf(maxval, dots(i));
          }
        }
        maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffff, maxval, 1));
        maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffff, maxval, 2));
        float safe = maxval == -CUDART_INF_F ? 0.f : maxval;
        float alpha = exp2f(mx[j] - safe), sum = 0.f;
        mx[j] = maxval;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          float p0 = exp2f(dots(4 * n + 2 * j) - safe), p1 = exp2f(dots(4 * n + 2 * j + 1) - safe);
          sum += p0 + p1;
          int c = 8 * n + 2 * sub;
          if constexpr (Indexed) {
            unsigned a = __float_as_uint(p0) & 0xffffe000u;
            unsigned b = __float_as_uint(p1) & 0xffffe000u;
            unsigned exchange = __shfl_xor_sync(0xffffffff, sub & 2 ? a : b, 2);
            unsigned lo = sub & 2 ? exchange : a, hi = sub & 2 ? b : exchange;
            int from = (tid & ~3) + (sub >> 1) + 2 * (sub & 1);
            words(4 * n + j) = SwizzleV ? lo : __shfl_sync(0xffffffff, lo, from);
            words(4 * n + j + 2) = SwizzleV ? hi : __shfl_sync(0xffffffff, hi, from);
          } else {
            *reinterpret_cast<float2 *>(sp + p_offset(r, c)) =
                make_float2(tf32_truncate(p0), tf32_truncate(p1));
          }
        }
        denom[j] = denom[j] * alpha + sum;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          out(4 * n + 2 * j) *= alpha;
          out(4 * n + 2 * j + 1) *= alpha;
        }
      }
      if constexpr (!Indexed) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        group_sync();
      } else
        warpgroup_fence_operand(words);
      warpgroup_fence_operand(out);
      warpgroup_arrive();
      if constexpr (Indexed)
        gemm(pv, out, registers, vthr.partition_fragment_B(value), out);
      else
        gemm(pv, out, vthr.partition_fragment_A(prob), vthr.partition_fragment_B(value), out);
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(out);
      group_sync();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int r = q0 + row + 8 * j;
      denom[j] += __shfl_xor_sync(0xffffffff, denom[j], 1);
      denom[j] += __shfl_xor_sync(0xffffffff, denom[j], 2);
      if (r < rows) {
        if constexpr (Indexed)
          if (t.p[7])
            r = t.ptr<int>(7)[b * rows + r];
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
    if (row_thread() == 0)
      for (int i = 0; i < 2; ++i)
        asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(
                         (uint32_t)__cvta_generic_to_shared(bar + i))
                     : "memory");
  }
}

__device__ __noinline__ void attention_half(const Task &t, float *scratch) {
  using namespace cute;
  using QK = SM90_64x64x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>;
  using PV = SM90_64x32x16_F32F16F16_RS<GMMA::Major::K, GMMA::Major::K>;
  auto qk = make_tiled_mma(MMA_Atom<QK>{});
  auto pv = make_tiled_mma(MMA_Atom<PV>{});
  auto tid = row_thread();
  auto qthr = qk.get_slice(tid);
  auto vthr = pv.get_slice(tid);
  auto lq = tile_to_shape(GMMA::Layout_K_SW64_Atom<half_t>{}, Shape<_64, _32>{});
  auto lv = tile_to_shape(GMMA::Layout_K_SW128_Atom<half_t>{}, Shape<_32, _64>{});
  auto *s = reinterpret_cast<half_t *>(reinterpret_cast<char *>(scratch) + 1024 - sizeof(Task));
  constexpr int panel = 2048;
  int rows = t.a[1], qt = (rows + 63) / 64, heads = t.a[2], kt = t.a[14],
      maskrows = (rows + 15) / 16 * 16;
  half_t *sk = s + panel, *sv = sk + 11 * panel;
  auto &state = row_stages();
  auto *bar = state.bar + 2;
  auto sq = make_tensor(make_smem_ptr(s), lq);
  auto dots = qthr.partition_fragment_C(make_identity_tensor(Shape<_64, _64>{}));
  auto out = vthr.partition_fragment_C(make_identity_tensor(Shape<_64, _32>{}));
  auto probs = make_tensor<half_t>(Shape<_8, _1, _4>{});
  auto words = recast<uint32_t>(probs);
  int phase = state.phases[1], sub = tid % 4, row = tid / 32 * 16 + tid / 4 % 8;
  // An eligible head uses two resident CTAs. One publishes an unnormalized
  // numerator, maximum and denominator. Its partner merges both partitions.
  bool split = t.p[8] != nullptr;
  for (int id = t.rank(); id < t.a[0] * qt * heads * (1 + int(split)); id += t.stride()) {
    int work = split ? id / 2 : id;
    bool publish = split && (id & 1);
    float *partial = split ? t.ptr(5) + work * (2048 + 128) : nullptr;
    int *ready = split ? t.ptr<int>(8) + work : nullptr;
    int b = work / (qt * heads), q0 = work / heads % qt * 64, h = work % heads;
    uint2 flags = t.ptr<uint2>(6)[b * qt + q0 / 64];
    clear(out);
    float mx[2] = {-CUDART_INF_F, -CUDART_INF_F}, denom[2] = {};
    if (split) {
      unsigned high = flags.x;
      int half = (__popc(high) + 1) / 2;
      for (int i = 0; i < half; ++i)
        high &= high - 1;
      flags.x = publish ? high : flags.x ^ high;
    }
    bool first = true;
    for (unsigned left = flags.x; left; first = false) {
      unsigned slab = left;
      if (__popc(left) > 11) {
#pragma unroll
        for (int j = 0; j < 11; ++j)
          left &= left - 1;
        slab ^= left;
      } else
        left = 0;
      if (!tid) {
        set_barrier_transaction_bytes(*bar, (first + 2 * __popc(slab)) * 4096);
        if (first)
          SM90_BULK_COPY_G2S::copy(t.ptr<half_t>(0) + b * t.a[3] + h * t.a[4] + q0 / 64 * panel,
                                   bar, s, 4096);
        int slot = 0;
        for (unsigned tail = slab; tail;) {
          int col = __ffs(tail) - 1;
          int len = __ffs(~(tail >> col)) - 1;
          SM90_BULK_COPY_G2S::copy(t.ptr<half_t>(1) + b * t.a[5] + h * t.a[6] + col * panel, bar,
                                   sk + slot * panel, len * 4096);
          SM90_BULK_COPY_G2S::copy(t.ptr<half_t>(2) + b * t.a[7] + h * t.a[8] + col * panel, bar,
                                   sv + slot * panel, len * 4096);
          slot += len;
          tail &= ~(((1U << len) - 1) << col);
        }
      }
      wait_barrier(*bar, phase);
      phase ^= 1;
      int slot = 0;
      for (unsigned remaining = slab; remaining; remaining &= remaining - 1, ++slot) {
        int col = __ffs(remaining) - 1;
        auto key = make_tensor(make_smem_ptr(sk + slot * panel), lq);
        clear(dots);
        warpgroup_fence_operand(dots);
        warpgroup_arrive();
        gemm(qk, dots, qthr.partition_fragment_A(sq), qthr.partition_fragment_B(key), dots);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(dots);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          int r = q0 + row + j * 8;
          if (!(flags.y & (1u << col))) {
            uint2 bits = r < rows ? t.ptr<uint2>(4)[(b * maskrows + r) * kt + col] : uint2{};

#pragma unroll
            for (int n = 0; n < 8; ++n) {
              unsigned mask = (n < 4 ? bits.x : bits.y) >> (8 * (n % 4) + 2 * sub);
              if (!(mask & 1))
                dots(4 * n + 2 * j) = -CUDART_INF_F;
              if (!(mask & 2))
                dots(4 * n + 2 * j + 1) = -CUDART_INF_F;
            }
          }
          float mxval = mx[j];
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            float scale = __int_as_float(t.a[11]) * (1.4426950408889634f * 0x1p-18f);
            dots(4 * n + 2 * j) *= scale;
            dots(4 * n + 2 * j + 1) *= scale;
            mxval = fmaxf(mxval, fmaxf(dots(4 * n + 2 * j), dots(4 * n + 2 * j + 1)));
          }
          mxval = fmaxf(mxval, __shfl_xor_sync(0xffffffff, mxval, 1));
          mxval = fmaxf(mxval, __shfl_xor_sync(0xffffffff, mxval, 2));
          float safe = mxval == -CUDART_INF_F ? 0.f : mxval;
          float alpha = exp2f(mx[j] - safe), sum = 0.f;
          mx[j] = mxval;
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            float p0 = exp2f(dots(4 * n + 2 * j) - safe),
                  p1 = exp2f(dots(4 * n + 2 * j + 1) - safe);
            sum += p0 + p1;
            __half2 pair =
                __halves2half2(__float2half_rz(p0 * 16384.f), __float2half_rz(p1 * 16384.f));
            reinterpret_cast<__half2 *>(words.data())[2 * n + j] = pair;
          }
          denom[j] = denom[j] * alpha + sum;
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            out(4 * n + 2 * j) *= alpha;
            out(4 * n + 2 * j + 1) *= alpha;
          }
        }
        auto value = make_tensor(make_smem_ptr(sv + slot * panel), lv);
        warpgroup_fence_operand(words);
        warpgroup_fence_operand(out);
        warpgroup_arrive();
        gemm(pv, out, probs, vthr.partition_fragment_B(value), out);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(out);
      }
      group_sync();
    }
    if (split && !publish) {
      if (!tid) {
        cuda::atomic_ref<int, cuda::thread_scope_device> flag(*ready);
        while (flag.load(cuda::memory_order_acquire) == 0)
          __nanosleep(16);
        flag.store(0, cuda::memory_order_relaxed);
      }
      group_sync();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int r = q0 + row + 8 * j;
      denom[j] += __shfl_xor_sync(0xffffffff, denom[j], 1);
      denom[j] += __shfl_xor_sync(0xffffffff, denom[j], 2);
      int local = row + 8 * j;
      if (publish) {
        if (!sub)
          *reinterpret_cast<float2 *>(partial + 2048 + local * 2) = make_float2(mx[j], denom[j]);
#pragma unroll
        for (int n = 0; n < 4; ++n)
          *reinterpret_cast<float2 *>(partial + local * 32 + 8 * n + 2 * sub) =
              make_float2(out(4 * n + 2 * j), out(4 * n + 2 * j + 1));
        continue;
      }
      if (split) {
        auto meta = *reinterpret_cast<const float2 *>(partial + 2048 + local * 2);
        float ref = fmaxf(mx[j], meta.x);
        if (ref == -CUDART_INF_F)
          ref = 0.f;
        float left = exp2f(mx[j] - ref), right = exp2f(meta.x - ref);
        denom[j] = denom[j] * left + meta.y * right;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          auto v = *reinterpret_cast<const float2 *>(partial + local * 32 + 8 * n + 2 * sub);
          out(4 * n + 2 * j) = out(4 * n + 2 * j) * left + v.x * right;
          out(4 * n + 2 * j + 1) = out(4 * n + 2 * j + 1) * left + v.y * right;
        }
      }
      if (r >= rows)
        continue;
      if (t.p[7])
        r = t.ptr<int>(7)[b * rows + r];
      float inv = denom[j] ? 0x1p-14f / denom[j] : 0.f;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        auto *dst = half_panel(t.p[3], b, t.a[9], r, h * 32 + 8 * n + 2 * sub, t.a[2] * 32);
        *reinterpret_cast<__half2 *>(dst) =
            __floats2half2_rn(out(4 * n + 2 * j) * inv, out(4 * n + 2 * j + 1) * inv);
      }
    }
    group_sync();
    if (publish && !tid) {
      cuda::atomic_ref<int, cuda::thread_scope_device> flag(*ready);
      flag.store(1, cuda::memory_order_release);
    }
  }
  if (!tid)
    state.phases[1] = phase;
}

__device__ inline void attention(const Task &t, float *tile) {
  if ((t.a[12] & 7) == 6)
    attention_half(t, tile);
  else if ((t.a[12] & 7) == 5)
    attention_tiled<true, true, true>(t, tile);
  else if ((t.a[12] & 7) == 4)
    attention_tiled<true, true>(t, tile);
  else if (t.a[12] == 3)
    attention_tiled<true>(t, tile);
  else if (t.a[12] == 2)
    attention_tiled<false>(t, tile);
  else if (t.a[12])
    attention_wmma(t, tile);
  else
    attention_simt(t);
}

__device__ inline void await_counter(int *address, bool resident) {
  cuda::atomic_ref<int, cuda::thread_scope_device> count(*address);
  const unsigned expected = resident ? row_generation() * unsigned(address[rowCounterShards]) : 0u;
  while (unsigned(count.load(cuda::memory_order_acquire)) != expected)
    __nanosleep(16);
}

template <auto work, class M2C, class C2M>
__device__ inline void execute(void *smem, M2C &in, C2M &free, const CInst &inst) {
  const int tid = instruction_thread();
  int offset = inst.args[0];
  int mask = offset ? in.data[(in.ptr - 1) % 32] : in.pop();
  auto *t = static_cast<Task *>(get_slot_address(smem, extract(mask))) + offset;
  if (inst.args[2] && tid == 0) {
    const Task &next = t[inst.args[2]];
    bool cold_only = reinterpret_cast<uintptr_t>(next.p[9]) & 2;
    unsigned bytes = cold_only && !row_binding_reload() ? 0 :
        next.a[2] * next.a[3] * ((next.a[14] & (512 | 4096)) ? 2 : 4);
    unsigned block = ((bytes / gridDim.x + 127) / 128) * 128;
    unsigned start = block * blockIdx.x;
    if (start < bytes && !(reinterpret_cast<uintptr_t>(next.p[1]) & 15)) {
      unsigned size = min(block, bytes - start) & ~15u;
      if (size)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(
                         static_cast<const char *>(next.p[1]) + start),
                     "r"(size)
                     : "memory");
    }
  }
  auto flags = reinterpret_cast<uintptr_t>(t->p[9]);
  auto *timeline = reinterpret_cast<uint64_t *>(flags & ~uintptr_t(3));
  bool trace = timeline != nullptr && tid == 0;
  if (trace)
    timeline[3 * blockIdx.x] = cuda::ptx::get_sreg_globaltimer();
  // Each resident producer releases one shard. Standalone programs use a single
  // grid-sized counter, with CTA zero also accounting for idle CTAs.
  unsigned active = min(gridDim.x, t->active());
  if (active && t->cta_rank() >= active) {
    if (trace) {
      auto now = cuda::ptx::get_sreg_globaltimer();
      timeline[3 * blockIdx.x + 1] = timeline[3 * blockIdx.x + 2] = now;
    }
    instruction_sync();
    if (!(inst.args[1] & 1))
      free.push(tid, mask);
    return;
  }
  if (t->a[15] < 0 && tid < 9) {
    uint64_t address = reinterpret_cast<uintptr_t>(t->p[tid]);
    const bool input = tid == 0 || tid == 1 || tid == 4;
    int layout = tid == 4 ? 2 : tid;
    if (input) row_input_layouts().strided[layout] = false;
    if (address >> 63) {
      const auto &operand = row_packet()[(address >> 48) & 15];
      if (input && operand.layout) {
        row_input_layouts().view[layout] = operand;
        row_input_layouts().strided[layout] = true;
      }
      t->p[tid] = reinterpret_cast<void *>(operand.address + (address & 0xffffffffffffull));
    }
  }
  int dependencies = t->a[15] & (t->placed() ? 255 : 65535);
  int lane = t->p[9] ? tid : 0;
  if (tid < (t->p[9] ? rowCounterShards : 1) && t->before) {
    if (dependencies == 1)
      await_counter(t->before + lane, t->p[9] != nullptr);
    else {
      for (int i = 0; i < dependencies; ++i)
        await_counter(t->after + t->before[i] + lane, t->p[9] != nullptr);
    }
  }
  instruction_sync();
  if (trace)
    timeline[3 * blockIdx.x + 1] = cuda::ptx::get_sreg_globaltimer();
  auto *scratch = reinterpret_cast<char *>(t + 1);
  if (t->p[9])
    scratch = static_cast<char *>(get_slot_address(smem, rowDescriptorSlots)) +
              compute_group() * rowScratchStride + sizeof(Task);
  if (t->a[0] && (!(flags & 2) || row_binding_reload()))
    work(*t, reinterpret_cast<float *>(scratch));
  asm volatile("fence.proxy.async.global;" ::: "memory");
  instruction_sync();
  if (tid == 0) {
    if (trace)
      timeline[3 * blockIdx.x + 2] = cuda::ptx::get_sreg_globaltimer();
    cuda::atomic_ref<int, cuda::thread_scope_device> pending(
        t->after[t->p[9] ? t->cta_rank() % rowCounterShards : 0]);
    if (t->p[9])
      pending.fetch_add(1, cuda::memory_order_release);
    else
      pending.fetch_sub(active && blockIdx.x == 0 ? gridDim.x - active + 1 : 1,
                        cuda::memory_order_release);
  }
  if (!(inst.args[1] & 1))
    free.push(tid, mask);
}
} // namespace row_tasks
