#pragma once
#include "task/row_tasks.cuh"

namespace row_tasks {

// Each warp enumerates one radius neighborhood in original input order.
// Both point arrays contain XYZ and a validity flag. Indices -1 mark padding.
__device__ inline void point_neighbors(const Task &t, float *) {
  const int queries = t.a[1], k = t.a[2], points = t.a[3];
  const int lane = row_thread() % 32;
  const float radius = __int_as_float(t.a[6]);
  for (int row = t.rank() * 4 + row_thread() / 32; row < t.a[0] * queries; row += t.stride() * 4) {
    const int b = row / queries, q = row % queries;
    float4 query = t.ptr<float4>(1)[b * t.a[5] + q];
    int *indices = t.ptr<int>(2) + row * k;
    for (int i = lane; i < k; i += 32)
      indices[i] = -1;
    __syncwarp();
    if (!query.w)
      continue;
    int count = 0;
    for (int start = 0; start < points && count < k; start += 32) {
      int i = start + lane;
      bool inside = false;
      if (i < points) {
        float4 point = t.ptr<float4>(0)[b * t.a[4] + i];
        float dx = point.x - query.x, dy = point.y - query.y, dz = point.z - query.z;
        inside = point.w && dx * dx + dy * dy + dz * dz < radius * radius;
      }
      unsigned members = __ballot_sync(0xffffffff, inside);
      int slot = count + __popc(members & ((1u << lane) - 1));
      if (inside && slot < k)
        indices[slot] = i;
      count += __popc(members);
    }
  }
}

// Gather normalized offsets followed by each neighbor's incoming features.
// The first stage uses XYZ itself as features. Pad K to a tensor-core panel.
__device__ inline void point_group(const Task &t, float *) {
  const int rows = t.a[1], width = t.a[2], k = t.a[3], channels = t.a[4];
  const float radius = __int_as_float(t.a[8]);
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * rows * width; i += t.stride() * 128) {
    int row = i / width, c = i % width, b = row / rows, q = (row % rows) / k;
    int point = t.ptr<int>(0)[row];
    float value = 0.f;
    if (point >= 0 && c < 3 + channels) {
      const float *p = t.ptr(1) + 4 * (b * t.a[5] + point);
      if (c < 3)
        value = (p[c] - t.ptr(3)[4 * (b * t.a[6] + q) + c]) / radius;
      else
        value = t.p[4] ? t.ptr(4)[b * t.a[7] + point * channels + c - 3] : p[c - 3];
    }
    t.ptr(2)[i] = value;
  }
}

__device__ inline void point_max(const Task &t, float *) {
  const int rows = t.a[1], width = t.a[2], k = t.a[3];
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * rows * width; i += t.stride() * 128) {
    int row = i / width, c = i % width;
    const int *indices = t.ptr<int>(1) + row * k;
    float value = 0.f;
    for (int j = 0; j < k && indices[j] >= 0; ++j) {
      float x = t.ptr(0)[(row * k + j) * width + c];
      value = j == 0 || isnan(x) ? x : (isnan(value) ? value : fmaxf(value, x));
    }
    t.ptr(2)[i] = value;
  }
}
} // namespace row_tasks
