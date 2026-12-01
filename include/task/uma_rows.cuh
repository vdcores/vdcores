#pragma once
#include <cfloat>
#include "task/row_tasks.cuh"

namespace row_tasks {
// NCHW RGB pixels to convolution rows in the checkpoint's C, patch-Y, patch-X order.
__device__ inline void vision_patchify(const Task &t, float *) {
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * 196 * 768; i += t.stride() * 128) {
    int inner = i % 768, patch = (i / 768) % 196, b = i / (196 * 768);
    int c = inner / 256, y = (patch / 14) * 16 + (inner / 16) % 16,
        x = (patch % 14) * 16 + inner % 16;
    int batch = t.a[3], view = b / batch;
    const float *image = t.ptr(view == 0 ? 1 : view + 2);
    float value = image[(((b % batch) * 3 + c) * 224 + y) * 224 + x];
    value = t.p[0] ? (value - t.ptr(0)[c]) / t.ptr(0)[3 + c] : value;
    t.ptr(2)[i] = value;
  }
}

// Return D sampled channels followed by one FP32 validity bit per point.
__device__ __noinline__ void vision_sample(const Task &t, float *) {
  int bsz = t.a[0], rows = t.a[1], stride = t.a[2], d = stride - 1;
  int ph = t.a[3], pw = t.a[4], height = t.a[5], width = t.a[6];
  for (int i = t.rank() * 128 + row_thread(); i < bsz * rows * stride; i += t.stride() * 128) {
    int c = i % stride, item = i / stride, b = item / rows;
    float2 pixel = reinterpret_cast<const float2 *>(t.p[0])[item];
    bool finite = isfinite(pixel.x) && isfinite(pixel.y);
    bool inside =
        finite && pixel.x >= 0 && pixel.x <= width - 1 && pixel.y >= 0 && pixel.y <= height - 1;
    bool valid = inside && t.ptr<bool>(3)[item] && t.ptr<bool>(4)[b];
    if (c == d || !valid) {
      t.ptr(2)[i] = valid ? 1.f : 0.f;
      continue;
    }
    auto pos = [](float v, int size, int patches) {
      v = isfinite(v) ? v : 0.f;
      float grid = __fadd_rn(__fmul_rn(__fadd_rn(v, .5f), 2.f / size), -1.f);
      grid = fminf(fmaxf(grid, -1.f + 1.f / patches), 1.f - 1.f / patches);
      return fminf(fmaxf(((grid + 1.f) * patches - 1.f) * .5f, 0.f), float(patches - 1));
    };
    float x = pos(pixel.x, width, pw), y = pos(pixel.y, height, ph);
    int x0 = int(x), y0 = int(y), x1 = min(pw - 1, x0 + 1), y1 = min(ph - 1, y0 + 1);
    float fx = x - x0, fy = y - y0;
    const float *base = t.ptr(1) + b * ph * pw * d + c;
    float v = base[(y0 * pw + x0) * d] * ((1.f - fx) * (1.f - fy)) +
              base[(y0 * pw + x1) * d] * (fx * (1.f - fy)) +
              base[(y1 * pw + x0) * d] * ((1.f - fx) * fy) + base[(y1 * pw + x1) * d] * (fx * fy);
    t.ptr(2)[i] = isnan(v) ? 0.f : fminf(fmaxf(v, -3.402823466e38f), 3.402823466e38f);
  }
}

// Four compute warps share a 16-query tile. FP16 multiplicands and FP32
// accumulation cover 16 keys per MMA and retain FP32 softmax normalization.
template <bool Compensate, bool TwoTiles = false>
__device__ __noinline__ void dense_attention(const Task &t, float *tile) {
  using namespace nvcuda::wmma;
  using Query = fragment<matrix_a, 16, 16, 16, __half, row_major>;
  using Key = fragment<matrix_b, 16, 16, 16, __half, col_major>;
  using Value = fragment<matrix_b, 16, 16, 16, __half, row_major>;
  using Acc = fragment<accumulator, 16, 16, 16, float>;
  constexpr int d = 64, qrows = TwoTiles ? 32 : 16;
  constexpr int column_warps = TwoTiles ? 2 : 4, parts = 1 + int(Compensate);
  int rows = t.a[1], heads = t.a[2], keys = TwoTiles ? 196 : t.a[11];
  int padded = (keys + 15) / 16 * 16, qtiles = (rows + qrows - 1) / qrows;
  int tid = row_thread(), lane = tid % 32, warp = tid / 32;
  int qr = 16 * (warp / column_warps), wc = warp % column_warps;
  auto *q = reinterpret_cast<__half *>(tile);
  auto *kv = q + parts * qrows * d, *prob = kv + parts * padded * d;
  // A 32-query tile uses its FP32 score rows for the two FP16 probability
  // components once softmax finishes. This keeps both K/V panels on chip.
  float *s = reinterpret_cast<float *>(TwoTiles ? prob : prob + parts * qrows * padded);
  for (int job = t.rank(); job < t.a[0] * qtiles * heads; job += t.stride()) {
    int b = job / (qtiles * heads), row = (job / heads % qtiles) * qrows, h = (job % heads) * d;
    auto fill = [&](const float *src, int stride, int count, int length, __half *dst, int start) {
      if constexpr (TwoTiles) {
        if (t.a[13] == 2) {
          for (int i = tid; i < count * d / 2; i += 128) {
            int r = start + i / (d / 2), c = 2 * (i % (d / 2));
            float2 v = r < length ? *reinterpret_cast<const float2 *>(src + r * d + c)
                                  : make_float2(0.f, 0.f);
            const __half2 *parts = reinterpret_cast<const __half2 *>(&v);
            reinterpret_cast<__half2 *>(dst)[i] = __lows2half2(parts[0], parts[1]);
            reinterpret_cast<__half2 *>(dst + count * d)[i] = __highs2half2(parts[0], parts[1]);
          }
          return;
        }
      }
      for (int i = tid; i < count * d / 2; i += 128) {
        int r = start + i / (d / 2), c = 2 * (i % (d / 2));
        float2 pair = r < length ? *reinterpret_cast<const float2 *>(src + r * stride + c)
                                 : make_float2(0.f, 0.f);
        __half2 rounded = __float22half2_rn(pair);
        reinterpret_cast<__half2 *>(dst)[i] = rounded;
        if constexpr (Compensate) {
          float2 hi = __half22float2(rounded);
          reinterpret_cast<__half2 *>(dst + count * d)[i] =
              __floats2half2_rn((pair.x - hi.x) * 1024.f, (pair.y - hi.y) * 1024.f);
        }
      }
    };
    const bool planes = TwoTiles && t.a[13] == 3;
    const int head_offset = TwoTiles && t.a[13] == 2 ? h * rows : h;
    auto &state = row_stages();
    auto *bar = state.bar + 2;
    int phase = state.phases[1];
    auto load_planes = [&](int operand, __half *dst, int start, int count) {
      auto *src = t.ptr<__half>(operand) + 2 * (b * t.a[3 + 2 * operand] +
                                                 (h / d) * t.a[4 + 2 * operand]) + start * d;
      cute::SM90_BULK_COPY_G2S::copy(src, bar, dst, count * d * sizeof(__half));
      cute::SM90_BULK_COPY_G2S::copy(src + 224 * d, bar, dst + count * d, count * d * sizeof(__half));
    };
    if (planes) {
      if (!tid) {
        cute::set_barrier_transaction_bytes(*bar, 4 * d * (qrows + padded));
        load_planes(0, q, row, qrows);
        load_planes(1, kv, 0, padded);
      }
      cute::wait_barrier(*bar, phase);
    } else {
      fill(t.ptr(0) + b * t.a[3] + head_offset, t.a[4], qrows, rows, q, row);
      fill(t.ptr(1) + b * t.a[5] + head_offset, t.a[6], padded, keys, kv, 0);
    }
    group_sync();
    Query a[4], a_lo[4];
    for (int z = 0; z < 4; ++z) {
      load_matrix_sync(a[z], q + qr * d + 16 * z, d);
      if constexpr (Compensate)
        load_matrix_sync(a_lo[z], q + (qrows + qr) * d + 16 * z, d);
    }
    for (int col = wc * 16; col < padded; col += column_warps * 16) {
      Acc dots, delta;
      fill_fragment(dots, 0.f);
      if constexpr (Compensate)
        fill_fragment(delta, 0.f);
      for (int z = 0; z < 4; ++z) {
        Key k;
        load_matrix_sync(k, kv + col * d + 16 * z, d);
        mma_sync(dots, a[z], k, dots);
        if constexpr (Compensate) {
          Key lo;
          load_matrix_sync(lo, kv + (padded + col) * d + 16 * z, d);
          mma_sync(delta, a_lo[z], k, delta);
          mma_sync(delta, a[z], lo, delta);
        }
      }
      if constexpr (Compensate)
        for (int i = 0; i < dots.num_elements; ++i)
          dots.x[i] += delta.x[i] / 1024.f;
      store_matrix_sync(s + qr * padded + col, dots, padded, mem_row_major);
    }
    group_sync();
    if (planes && !tid) {
      cute::set_barrier_transaction_bytes(*bar, 4 * d * padded);
      load_planes(2, kv, 0, padded);
    }
    for (int r = warp; r < qrows; r += 4) {
      float *score = s + r * padded;
      float mx = -CUDART_INF_F, sum = 0.f;
      for (int c = lane; c < keys; c += 32)
        if (!t.p[4] || t.ptr<bool>(4)[b * keys + c])
          mx = fmaxf(mx, score[c] * .125f);
      mx = warp_max(mx);
      for (int c = lane; c < padded; c += 32) {
        float val = c < keys && (!t.p[4] || t.ptr<bool>(4)[b * keys + c])
                        ? expf(score[c] * .125f - mx)
                        : 0.f;
        score[c] = val;
        sum += val;
      }
      sum = warp_sum(sum);
      if constexpr (TwoTiles) {
        float values[7];
#pragma unroll
        for (int j = 0; j < 7; ++j) {
          int c = lane + 32 * j;
          values[j] = c < padded && sum ? score[c] / sum : 0.f;
        }
        __syncwarp();
        __half *packed = prob + 2 * r * padded;
#pragma unroll
        for (int j = 0; j < 7; ++j) {
          int c = lane + 32 * j;
          if (c < padded) {
            __half hi = __float2half_rn(values[j]);
            packed[c] = hi;
            packed[padded + c] = __float2half_rn((values[j] - __half2float(hi)) * 1024.f);
          }
        }
      } else {
        for (int c = lane; c < padded; c += 32) {
          float value = sum ? score[c] / sum : 0.f;
          __half hi = __float2half_rn(value);
          prob[r * padded + c] = hi;
          if constexpr (Compensate)
            prob[(16 + r) * padded + c] = __float2half_rn((value - __half2float(hi)) * 1024.f);
        }
      }
    }
    if (planes)
      cute::wait_barrier(*bar, phase ^ 1);
    else
      fill(t.ptr(2) + b * t.a[7] + head_offset, t.a[8], padded, keys, kv, 0);
    group_sync();
    float *result = TwoTiles ? tile : s + 16 * padded;
    const int prob_stride = TwoTiles ? 2 * padded : padded;
#pragma unroll
    for (int vc = wc * 16; vc < d; vc += column_warps * 16) {
      Acc out, delta;
      fill_fragment(out, 0.f);
      if constexpr (Compensate)
        fill_fragment(delta, 0.f);
      for (int c = 0; c < padded; c += 16) {
        Query p;
        Value v;
        load_matrix_sync(p, prob + qr * prob_stride + c, prob_stride);
        load_matrix_sync(v, kv + c * d + vc, d);
        mma_sync(out, p, v, out);
        if constexpr (Compensate) {
          Query pl;
          Value vl;
          const int low = TwoTiles ? padded : 16 * padded;
          load_matrix_sync(pl, prob + qr * prob_stride + low + c, prob_stride);
          load_matrix_sync(vl, kv + (padded + c) * d + vc, d);
          mma_sync(delta, pl, v, delta);
          mma_sync(delta, p, vl, delta);
        }
      }
      if constexpr (Compensate)
        for (int i = 0; i < out.num_elements; ++i)
          out.x[i] += delta.x[i] / 1024.f;
      store_matrix_sync(result + qr * d + vc, out, d, mem_row_major);
    }
    group_sync();
    if constexpr (TwoTiles) {
      if (t.a[13] >= 2) {
        for (int i = 2 * tid; i < qrows * d; i += 256) {
          int r = row + i / d;
          if (r < rows) {
            auto *dst = half_panel(t.p[3], 0, 0, b * rows + r, h + i % d, heads * d);
            *reinterpret_cast<__half2 *>(dst) = __floats2half2_rn(4.f * result[i], 4.f * result[i+1]);
          }
        }
        group_sync();
        continue;
      }
    }
    for (int i = tid; i < qrows * d; i += 128) {
      int r = row + i / d;
      if (r < rows)
        t.ptr(3)[b * t.a[9] + r * t.a[10] + h + i % d] = result[i];
    }
    group_sync();
  }
}

__device__ inline void vision_attention(const Task &t, float *tile) {
  // The FP32 SDPA used by SigLIP needs both first-order residuals in each MMA.
  if (t.a[14] == 32 && t.a[11] == 196)
    dense_attention<true, true>(t, tile);
  else
    dense_attention<true>(t, tile);
}

// UMA represents rotations by the first two rows. Relative and reference poses
// clamp degenerate norms; the public camera-frame transform uses plain Gram-Schmidt.
template <class Six>
__device__ inline void rotation_rows(Six six, float *matrix, float epsilon) {
  float norm = norm3df(six[0], six[1], six[2]);
  for (int c = 0; c < 3; ++c)
    matrix[c] = six[c] / fmaxf(norm, epsilon);
  float dot = matrix[0] * six[3] + matrix[1] * six[4] + matrix[2] * six[5];
  for (int c = 0; c < 3; ++c)
    matrix[3 + c] = six[3 + c] - dot * matrix[c];
  norm = norm3df(matrix[3], matrix[4], matrix[5]);
  for (int c = 0; c < 3; ++c)
    matrix[3 + c] /= fmaxf(norm, epsilon);
  for (int c = 0; c < 3; ++c) {
    int j = (c + 1) % 3, k = (c + 2) % 3;
    matrix[6 + c] = matrix[j] * matrix[3 + k] - matrix[k] * matrix[3 + j];
  }
}

__device__ inline float finite_output(float x) {
  return isnan(x) ? 0.f : fminf(fmaxf(x, -FLT_MAX), FLT_MAX);
}

template <class Camera>
__device__ inline float base_coordinate(Camera camera, const float *xyz, int row, bool tf32,
                                        bool round_point) {
  float translation = 0.f, value = 0.f;
  for (int k = 0; k < 3; ++k) {
    float weight = camera[4 * k + row];
    translation = fmaf(-weight, camera[4 * k + 3], translation);
    float point = xyz[k];
    if (tf32) {
      weight = nvcuda::wmma::__float_to_tf32(weight);
      if (round_point)
        point = nvcuda::wmma::__float_to_tf32(point);
    }
    value = fmaf(weight, point, value);
  }
  return finite_output(value + (tf32 ? nvcuda::wmma::__float_to_tf32(translation) : translation));
}

__device__ __noinline__ void uma_output(const Task &t, float *) {
  const int rows = t.a[1], width = t.a[2], points = t.a[3];
  const bool action = t.a[4] == 1, world_points = t.a[4] == 2;
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * rows; i += t.stride() * 128) {
    int batch = i / rows, time = (i % rows) / points, point = i % points;
    const float *src = t.ptr(0) + i * width;
    const float *mean = t.ptr(1) + (batch * points + point) * t.a[5];
    float *out = t.ptr(2) + i * width;
    const float *std_clip = t.ptr(3) + time * 2;
    float xyz[3];
    for (int c = 0; c < 3; ++c) {
      float val = src[c];
      if (!isnan(val))
        val = fminf(fmaxf(val, -std_clip[1]), std_clip[1]);
      xyz[c] = __fadd_rn(__fmul_rn(val, std_clip[0]), mean[c]);
    }
    if (!action) {
      for (int c = 0; c < width; ++c)
        out[c] = c < 3 ? xyz[c] : src[c];
      if (world_points) {
        auto camera = row_input(t, 4) + batch * t.a[6];
        for (int c = 0; c < 3; ++c) {
          // Preserve continuous predicted points across TF32 camera-cell boundaries.
          out[c] = base_coordinate(camera, xyz, c, t.a[7], false);
        }
      }
      continue;
    }
    auto camera = row_input(t, 4) + batch * t.a[6];
    float rel[9], ref[9], first_two[6], absolute[9];
    rotation_rows(src + 3, rel, 1.e-8f);
    rotation_rows(mean + 3, ref, 1.e-8f);
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < 3; ++c) {
        float v = ref[3 * r] * rel[c] + ref[3 * r + 1] * rel[3 + c] + ref[3 * r + 2] * rel[6 + c];
        first_two[3 * r + c] = isfinite(v) ? v : 0.f;
      }
    rotation_rows(first_two, absolute, 0.f);
    for (int c = 0; c < 3; ++c) {
      // Upstream clears nonfinite action data before the camera transform.
      if (!isfinite(xyz[c]))
        xyz[c] = 0.f;
    }
    for (int r = 0; r < 3; ++r) {
      out[r] = base_coordinate(camera, xyz, r, t.a[7], true);
    }
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < 3; ++c)
        out[3 + 3 * r + c] =
            finite_output(camera[r] * absolute[c] + camera[4 + r] * absolute[3 + c] +
                          camera[8 + r] * absolute[6 + c]);
    for (int c = 9; c < width; ++c)
      out[c] = isfinite(src[c]) ? src[c] : 0.f;
  }
}
// The gripper projection's last two weight columns depend only on the patch
// coordinates. Their contribution and the missing-camera projection are bound once.
__device__ inline void wrist_context(const Task &t, float *) {
  const int rows = t.a[1], width = t.a[2];
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * rows * width; i += t.stride() * 128) {
    const int b = i / (rows * width), j = i % (rows * width);
    t.ptr(2)[b * t.a[3] + j] = t.ptr<bool>(1)[b] ? t.ptr(0)[i] + t.ptr(3)[j] : t.ptr(4)[j];
  }
}
// Assemble geometry, sampled visual features and XYZ for the PointNet++ fusion MLP.
// Mode 1 writes the projected rows into their slice of the decoder context.
__device__ inline void point_context(const Task &t, float *) {
  const int rows = t.a[1], width = t.a[2];
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * rows * width; i += t.stride() * 128) {
    int row = i / width, c = i % width;
    if (t.a[4]) {
      int b = row / rows, r = row % rows;
      t.ptr(2)[b * t.a[5] + r * width + c] = t.ptr<bool>(1)[row] ? finite_output(t.ptr(0)[i]) : 0.f;
    } else {
      int geo = t.a[3], visual = t.a[5] ? t.a[5] : width - geo - 3;
      if (c < geo)
        t.ptr(2)[i] = t.ptr(0)[row * geo + c];
      else if (c < geo + visual)
        t.ptr(2)[i] = t.ptr(1)[row * (visual + 1) + c - geo];
      else if (c < geo + visual + 3)
        t.ptr(2)[i] = t.ptr(3)[row * 3 + c - geo - visual];
      else
        t.ptr(2)[i] = 0.f;
    }
  }
}
} // namespace row_tasks
