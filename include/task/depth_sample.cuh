#pragma once
#include <curand_kernel.h>
#include "task/row_tasks.cuh"

namespace row_tasks {

using SampleKey = unsigned long long;
constexpr int depthRun = 512;

// Match torch.rand's Philox subsequences and vectorized grid-stride layout.
__device__ inline float sample_uniform(const SampleKey *state, int view, int index) {
  unsigned stride = unsigned(state[3]), vector = unsigned(index) / stride;
  curandStatePhilox4_32_10_t rng;
  curand_init(state[0], unsigned(index) % stride, state[1] + view * state[2] + 4 * (vector / 4),
              &rng);
  float4 u = curand_uniform4(&rng);
  float value = reinterpret_cast<const float *>(&u)[vector % 4];
  return value == 1.f ? 0.f : value;
}

// Sort each 512-pixel run by (uniform key, original pixel index). Invalid and
// padded pixels follow every valid key. The upper bits preserve FP32 ordering.
__device__ __noinline__ void depth_runs(const Task &t, float *scratch) {
  const int n = t.a[1], runs = (n + depthRun - 1) / depthRun;
  auto *keys = reinterpret_cast<SampleKey *>(scratch);
  for (int job = t.rank(); job < t.a[0] * runs; job += t.stride()) {
    const int b = job / runs, base = job % runs * depthRun;
    const int view = b / t.a[3], batch = b % t.a[3];
    const float *depth = t.ptr(view ? 3 : 0) + batch * n;
    for (int j = row_thread(); j < depthRun; j += 128) {
      int i = base + j;
      SampleKey key = ~0ull;
      if (i < n && depth[i] > 0.f) {
        unsigned bits = __float_as_uint(sample_uniform(t.ptr<SampleKey>(1), view, batch * n + i));
        key = (SampleKey(bits) << 32) | unsigned(i);
      }
      keys[j] = key;
    }
    group_sync();
    for (int span = 2; span <= depthRun; span *= 2) {
      for (int offset = span / 2; offset; offset /= 2) {
        for (int pair = row_thread(); pair < depthRun / 2; pair += 128) {
          int i = pair * 2 - (pair & (offset - 1));
          SampleKey x = keys[i], y = keys[i + offset];
          if ((i & span) ? x < y : x > y) {
            keys[i] = y;
            keys[i + offset] = x;
          }
        }
        group_sync();
      }
    }
    for (int j = row_thread(); j < depthRun; j += 128)
      t.ptr<SampleKey>(2)[job * depthRun + j] = keys[j];
    group_sync();
  }
}

// Merge by independently locating the two sorted prefixes preceding each output.
// Keeping K keys per merged run suffices for the final K smallest pixels.
__device__ __noinline__ void depth_merge(const Task &t, float *) {
  const int runs = t.a[1], width = t.a[2], prior = t.a[3], count = t.a[4];
  for (int pos = t.rank() * 128 + row_thread(); pos < t.a[0] * runs * width;
       pos += t.stride() * 128) {
    int run = pos / width, rank = pos % width;
    int pair = 2 * (run % runs), b = run / runs;
    const SampleKey *a = t.ptr<SampleKey>(0) + (b * count + pair) * prior;
    SampleKey value;
    if (pair + 1 == count) {
      value = rank < prior ? a[rank] : ~0ull;
    } else {
      const SampleKey *other = a + prior;
      int lo = max(0, rank - prior), hi = min(prior, rank);
      while (lo < hi) {
        int i = (lo + hi) / 2, j = rank - i;
        if (j && i < prior && a[i] < other[j - 1])
          lo = i + 1;
        else
          hi = i;
      }
      int j = rank - lo;
      value = min(lo < prior ? a[lo] : ~0ull, j < prior ? other[j] : ~0ull);
    }
    t.ptr<SampleKey>(2)[pos] = value;
  }
}

__device__ inline void depth_points(const Task &t, float *) {
  const int n = t.a[3] * t.a[4], k = t.a[1];
  for (int pos = t.rank() * 128 + row_thread(); pos < t.a[0] * k; pos += t.stride() * 128) {
    const int b = pos / k, batch = b % t.a[5];
    SampleKey key = t.ptr<SampleKey>(0)[b * t.a[6] + pos % k];
    bool valid = key != ~0ull;
    int i = valid ? int(key) : 0;
    float z = t.ptr(b < t.a[5] ? 1 : 3)[batch * n + i];
    const float *cam = t.ptr(4) + b * 9;
    float x = __fdiv_rn(float(i % t.a[4]) - cam[2], cam[0]);
    float y = __fdiv_rn(float(i / t.a[4]) - cam[5], cam[4]);
    t.ptr<float4>(2)[pos] = make_float4(x * z, y * z, z, float(valid));
  }
}
} // namespace row_tasks
