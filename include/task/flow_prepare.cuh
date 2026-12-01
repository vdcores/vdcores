#pragma once
#include <curand_kernel.h>
#include "task/row_tasks.cuh"

namespace row_tasks {

// Build the depth, action and flow states from two (seed, base offset) inputs.
// The action and flow draws occupy consecutive ranges of the same generator.
__device__ inline void prepare_philox(const Task &t, float *) {
  const int bank = row_thread();
  if (t.rank() == 0 && bank < 3) {
    const auto *base = t.ptr<unsigned long long>(0) + (bank == 0 ? 0 : 2);
    auto *state = t.ptr<unsigned long long>(2) + 4 * bank;
    state[0] = base[0];
    state[1] = base[1] + (bank == 2 ? t.a[5] : 0);
    state[2] = t.a[3 + 2 * bank];
    state[3] = t.a[4 + 2 * bank];
  }
}

__device__ inline void flow_noise(const Task &t, float *) {
  const int rows = t.a[1], width = t.a[2];
  const float start = __int_as_float(t.a[3]);
  const auto *state = t.ptr<unsigned long long>(1);
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * rows * width; i += t.stride() * 128) {
    const int row = i / width;
    float value = t.ptr(0)[i];
    bool valid = t.ptr<bool>(3)[row], predicted = t.ptr<bool>(4)[row];
    if (!valid || predicted) {
      unsigned stride = unsigned(state[3]), vector = unsigned(i) / stride;
      curandStatePhilox4_32_10_t rng;
      curand_init(state[0], unsigned(i) % stride, state[1] + 4 * (vector / 4), &rng);
      float4 draw = curand_normal4(&rng);
      float noise = reinterpret_cast<float *>(&draw)[vector % 4];
      value = valid ? __fadd_rn(__fmul_rn(1.f - start, noise), __fmul_rn(start, value)) : noise;
    }
    t.ptr(2)[i] = value;
  }
}

// Prepare every step's clock, anchor and absolute position in the owner's arena.
// Its data columns are refreshed from the evolving state by each decoder iteration.
__device__ inline void flow_inputs(const Task &t, float *) {
  int rows = t.a[1], width = t.a[2], clock = t.a[4], anchors = t.a[5];
  int pos_start = clock + anchors + t.a[6];
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * rows * width * t.a[3];
       i += t.stride() * 128) {
    int c = i % width, row = i / width % rows, b = i / (rows * width) % t.a[0];
    int step = i / (rows * width * t.a[0]), full = row + t.a[8];
    float value = 0.f;
    if (c < clock) {
      value = t.ptr<bool>(0)[b * rows + row] ? t.ptr(3)[step * clock + c] : t.ptr(4)[c];
    } else if (c < clock + anchors && !t.a[10]) {
      value = t.ptr(1)[(b * t.a[7] + full % t.a[7]) * anchors + c - clock];
    } else if (c >= pos_start && c < pos_start + t.a[9]) {
      value = t.ptr(5)[(full / t.a[7]) * t.a[9] + c - pos_start];
    }
    t.ptr(2)[i] = value;
  }
}

} // namespace row_tasks
