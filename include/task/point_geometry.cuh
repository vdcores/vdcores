#pragma once
#include "task/row_tasks.cuh"

namespace row_tasks {

// Choose the first maximum, including equal distances from duplicate points.
__device__ inline void farthest_in_warp(float &distance, int &index) {
  for (int offset = 16; offset; offset /= 2) {
    float other = __shfl_down_sync(0xffffffff, distance, offset);
    int candidate = __shfl_down_sync(0xffffffff, index, offset);
    if (other > distance || (other == distance && candidate < index)) {
      distance = other;
      index = candidate;
    }
  }
}

// Each lane owns sixteen samples of the released 2048-point cloud. Keep
// their coordinates and nearest distances in registers across all centers.
__device__ __noinline__ void farthest2048(const float4 *points, float4 *out, int k,
                                         int length, float *scratch) {
  const int tid = row_thread(), lane = tid % 32;
  float3 coords[16];
  float nearest[16];
  auto *cached = reinterpret_cast<float4 *>(scratch + 16);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    int i = tid + 128 * j;
    float4 p = points[i];
    cached[i] = p;
    coords[j] = make_float3(p.x, p.y, p.z);
    nearest[j] = i < length ? CUDART_INF_F : -1.f;
  }
  group_sync();
  unsigned index = 0;
  for (int center_id = 0; center_id < min(k, max(length, 1)); ++center_id) {
    float4 center = cached[index];
    if (!tid) out[center_id] = make_float4(center.x, center.y, center.z, 1.f);
    float best = -1.f;
    int arg = INT_MAX;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float dx = coords[j].x - center.x, dy = coords[j].y - center.y, dz = coords[j].z - center.z;
      float distance = fminf(nearest[j], fmaf(dz, dz, fmaf(dx, dx, dy * dy)));
      nearest[j] = distance;
      if (distance > best) { best = distance; arg = tid + 128 * j; }
    }
    int bits = __float_as_int(best);
    int maximum = __reduce_max_sync(0xffffffff, bits);
    arg = __reduce_min_sync(0xffffffff, bits == maximum ? arg : INT_MAX);
    // Alternate the four warp summaries so reading this center's candidates
    // can overlap the fastest warp's work on the next center.
    int *summary = reinterpret_cast<int *>(scratch) + 8 * (center_id & 1);
    if (!lane) {
      summary[tid / 32] = maximum;
      summary[4 + tid / 32] = arg;
    }
    group_sync();
    bits = summary[lane % 4];
    maximum = __reduce_max_sync(0xffffffff, bits);
    index = __reduce_min_sync(0xffffffff, bits == maximum ? summary[4 + lane % 4] : INT_MAX);
  }
  for (int j = max(length, 1) + tid; j < k; j += 128)
    out[j] = make_float4(0.f, 0.f, 0.f, 0.f);
  group_sync();
}

// One CTA follows the sequential FPS recurrence per prefix-valid cloud. At the
// checkpoint size all coordinates and nearest distances fit in compute scratch.
__device__ __noinline__ void point_farthest(const Task &t, float *scratch) {
  const int n = t.a[1], k = t.a[2], tid = row_thread();
  float *distances = scratch + 16;
  auto *indices = reinterpret_cast<int *>(scratch + 4);
  auto *control = indices + 4;
  for (int b = t.rank(); b < t.a[0]; b += t.stride()) {
    const float4 *points = t.ptr<float4>(0) + b * n;
    if (n == 2048) {
      int length = 0;
      if (!tid) {
        int high = n;
        while (length < high) {
          int mid = (length + high) / 2;
          if (points[mid].w) length = mid + 1;
          else high = mid;
        }
        control[0] = length;
      }
      group_sync();
      length = control[0];
      group_sync();
      farthest2048(points, t.ptr<float4>(2) + b * k, k, length, scratch);
      continue;
    }
    float *nearest = distances;
    if (n <= 2048) {
      auto *cached = reinterpret_cast<float4 *>(distances + ((n + 3) & ~3));
      for (int i = tid; i < n; i += 128)
        cached[i] = points[i];
      points = cached;
    } else {
      nearest = t.ptr(2) + t.a[0] * k * 4 + b * n;
    }
    for (int i = tid; i < n; i += 128)
      nearest[i] = CUDART_INF_F;
    group_sync();
    if (!tid) {
      int lo = 0, hi = n;
      while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (points[mid].w)
          lo = mid + 1;
        else
          hi = mid;
      }
      control[0] = lo;
      control[1] = 0;
    }
    group_sync();
    const int length = control[0];
    auto *out = t.ptr<float4>(2) + b * k;
    for (int j = 0; j < min(k, max(length, 1)); ++j) {
      float4 center = points[control[1]];
      if (!tid)
        out[j] = make_float4(center.x, center.y, center.z, 1.f);
      float best = -CUDART_INF_F;
      int arg = INT_MAX;
      for (int i = tid; i < length; i += 128) {
        float4 p = points[i];
        float dx = p.x - center.x, dy = p.y - center.y, dz = p.z - center.z;
        float distance = fminf(nearest[i], fmaf(dz, dz, fmaf(dx, dx, dy * dy)));
        nearest[i] = distance;
        if (distance > best) {
          best = distance;
          arg = i;
        }
      }
      farthest_in_warp(best, arg);
      if (!(tid % 32)) {
        scratch[tid / 32] = best;
        indices[tid / 32] = arg;
      }
      group_sync();
      if (!tid) {
        int winner = 0;
        for (int w = 1; w < 4; ++w)
          if (scratch[w] > scratch[winner] ||
              (scratch[w] == scratch[winner] && indices[w] < indices[winner]))
            winner = w;
        control[1] = indices[winner];
      }
      group_sync();
    }
    for (int j = max(length, 1) + tid; j < k; j += 128)
      out[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    group_sync();
  }
}

// cuBLAS uses a TF32 MMA for the single-camera 3x3 by 3x128 GEMM on H100.
// The batched path uses ordinary FP32 FMAs. Match the selected math at borders.
__device__ __noinline__ void point_project(const Task &t, float *scratch) {
  using namespace nvcuda::wmma;
  const int rows = t.a[1], tid = row_thread(), tiles = (rows + 15) / 16;
  const int count = t.a[0] * rows;
  float *xyz = t.ptr(2);
  float2 *xy = reinterpret_cast<float2 *>(xyz + ((3 * count + 1) & ~1));
  bool *valid = reinterpret_cast<bool *>(xy + count);
  for (int job = t.rank(); job < t.a[0] * tiles; job += t.stride()) {
    const int b = job / tiles, start = (job % tiles) * 16;
    const float *cam = t.ptr(1) + b * 9;
    const float4 *points = t.ptr<float4>(0) + b * t.a[3];
    float *product = scratch + 256;
    if (t.a[6] && tid < 32) {
      for (int i = tid; i < 128; i += 32) {
        int r = i / 8, col = i % 8;
        scratch[i] = r < 3 && col < 3 ? __float_to_tf32(cam[3 * r + col]) : 0.f;
        const float *point = reinterpret_cast<const float *>(points + start + r);
        scratch[128 + i] = start + r < rows && col < 3 ? __float_to_tf32(point[col]) : 0.f;
      }
      __syncwarp();
      fragment<matrix_a, 16, 16, 8, precision::tf32, row_major> a;
      fragment<matrix_b, 16, 16, 8, precision::tf32, col_major> p;
      fragment<accumulator, 16, 16, 8, float> acc;
      load_matrix_sync(a, scratch, 8);
      load_matrix_sync(p, scratch + 128, 8);
      fill_fragment(acc, 0.f);
      mma_sync(acc, a, p, acc);
      store_matrix_sync(product, acc, 16, mem_row_major);
      __syncwarp();
    }
    if (tid < 16 && start + tid < rows) {
      const int i = b * rows + start + tid;
      float4 point = points[start + tid];
      xyz[3 * i] = point.x;
      xyz[3 * i + 1] = point.y;
      xyz[3 * i + 2] = point.z;
      float v[3];
      for (int r = 0; r < 3; ++r)
        v[r] = t.a[6] ? product[r * 16 + tid]
                      : fmaf(cam[r * 3 + 2], point.z,
                             fmaf(cam[r * 3 + 1], point.y, cam[r * 3] * point.x));
      float x = point.z > 0.f ? __fdiv_rn(v[0], v[2]) : 0.f;
      float y = point.z > 0.f ? __fdiv_rn(v[1], v[2]) : 0.f;
      xy[i] = make_float2(x, y);
      valid[i] = point.w && t.ptr<bool>(3)[b] && isfinite(point.z) && point.z > 0.f && x >= 0.f &&
                 x <= t.a[5] - 1 && y >= 0.f && y <= t.a[4] - 1;
    }
    group_sync();
  }
}

} // namespace row_tasks
