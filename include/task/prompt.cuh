#pragma once
#include "task/uma_rows.cuh"

namespace row_tasks {

// One warp computes a 64-channel head. An axial self-attention visits just
// the corresponding rows in that time or keypoint group.
__device__ inline void prompt_attention(const Task &t, float *scratch) {
  if (!t.a[12] && t.a[11] >= 32 && t.a[11] <= 208)
    return dense_attention<true>(t, scratch);
  if (!t.a[12] && t.a[11] >= 32 && t.a[11] <= 256)
    return dense_attention<false>(t, scratch);
  const int rows = t.a[1], heads = t.a[2], keys = t.a[11], axis = t.a[12], columns = t.a[13];
  const int lane = row_thread() % 32;
  for (int job = t.rank() * 4 + row_thread() / 32; job < t.a[0] * rows * heads;
       job += t.stride() * 4) {
    int b = job / (rows * heads), row = job / heads % rows, h = job % heads * 64 + lane;
    const float *q = t.ptr(0) + b * t.a[3] + row * t.a[4] + h;
    float q0 = q[0], q1 = q[32], max_score = -CUDART_INF_F, denom = 0.f, o0 = 0.f, o1 = 0.f;
    int start = axis == 1 ? row % columns : (axis == 2 ? row / columns * columns : 0);
    int stride = axis == 1 ? columns : 1;
    int extent = axis == 1 ? rows / columns : (axis == 2 ? columns : keys);
    for (int j = 0; j < extent; ++j) {
      int k = start + j * stride;
      if (t.p[4]) {
        bool valid = t.ptr<bool>(4)[b * keys + k];
        if (axis)
          valid = (valid && t.ptr<bool>(4)[b * keys + row]) || k == row;
        if (!valid)
          continue;
      }
      const float *key = t.ptr(1) + b * t.a[5] + k * t.a[6] + h;
      const float *v = t.ptr(2) + b * t.a[7] + k * t.a[8] + h;
      float score = warp_sum(q0 * key[0] + q1 * key[32]) * .125f;
      float next = fmaxf(score, max_score), old = expf(max_score - next), p = expf(score - next);
      o0 = o0 * old + p * v[0];
      o1 = o1 * old + p * v[32];
      denom = denom * old + p;
      max_score = next;
    }
    float *out = t.ptr(3) + b * t.a[9] + row * t.a[10] + h;
    out[0] = denom ? o0 / denom : 0.f;
    out[32] = denom ? o1 / denom : 0.f;
  }
}

// Mode 0 prepends the spatial and temporal classifier rows. Mode 1 selects
// the motion or language latent and writes the specification context slice.
__device__ inline void prompt_layout(const Task &t, float *) {
  int rows = t.a[1], width = t.a[2];
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * rows * width; i += t.stride() * 128) {
    int b = i / (rows * width), row = i / width % rows, c = i % width;
    if (t.a[4]) {
      if (t.a[5]) {
        const float *src = t.ptr<bool>(3)[b] ? t.ptr(1) : t.ptr(0);
        t.ptr(2)[b * t.a[3] + row * width + c] = src[i];
      }
    } else {
      int cols = t.a[3], time = row / cols, point = row % cols;
      float value =
          time && point
              ? t.ptr(0)[((b * (rows / cols - 1) + time - 1) * (cols - 1) + point - 1) * width + c]
              : t.ptr(!time && !point ? 5 : (!time ? 4 : 3))[c];
      t.ptr(2)[i] = value;
    }
  }
}
} // namespace row_tasks
