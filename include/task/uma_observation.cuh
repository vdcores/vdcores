#pragma once
#include "task/uma_rows.cuh"

namespace row_tasks {

// Antialiased bilinear resize uses a separable triangular filter whose support
// widens on downsampling. Depth uses the nearest pixel in the released predictor.
__device__ __noinline__ void observation_image(const Task &t, float *) {
  int height = t.a[3], width = t.a[4], mode = t.a[5];
  const int side = 224, channels = mode == 0 ? 3 : 1;
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * channels * side * side;
       i += t.stride() * 128) {
    int x = i % side, y = i / side % side, c = i / (side * side) % channels,
        b = i / (side * side * channels);
    if (mode) {
      int ix = min(width - 1, int(x * (float(width) / side))),
          iy = min(height - 1, int(y * (float(height) / side)));
      float z = row_input(t, 0)[(b * height + iy) * width + ix];
      t.ptr(2)[i] = z >= 0.f && z <= 2.f ? z : 0.f;
      continue;
    }
    auto image = row_input<unsigned char>(t, 0) + b * height * width * 3;
    if (height == side && width == side) {
      t.ptr(2)[i] = image[(y * side + x) * 3 + c] * (1.f / 255.f);
      continue;
    }
    float sx = float(width) / side, sy = float(height) / side, rx = fmaxf(1.f, sx),
          ry = fmaxf(1.f, sy);
    float cx = (x + .5f) * sx, cy = (y + .5f) * sy;
    int left = max(0, int(cx - rx + .5f)), right = min(width, int(cx + rx + .5f));
    int top = max(0, int(cy - ry + .5f)), bottom = min(height, int(cy + ry + .5f));
    float result = 0.f, wy_sum = 0.f;
    for (int iy = top; iy < bottom; ++iy) {
      float wy = fmaxf(0.f, 1.f - fabsf((iy + .5f - cy) / ry)), row = 0.f, wx_sum = 0.f;
      for (int ix = left; ix < right; ++ix) {
        float wx = fmaxf(0.f, 1.f - fabsf((ix + .5f - cx) / rx));
        row += wx * image[(iy * width + ix) * 3 + c];
        wx_sum += wx;
      }
      result += wy * (row / wx_sum);
      wy_sum += wy;
    }
    t.ptr(2)[i] = (result / wy_sum) * (1.f / 255.f);
  }
}

__device__ inline void observation_camera(const Task &t, float *) {
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * 18; i += t.stride() * 128) {
    int view = i / (t.a[0] * 9), row = (i / 3) % 3;
    int size = t.a[(view ? 5 : 3) + (row == 0)];
    float scale = row < 2 && size != 224 ? 223.f / (size - 1) : 1.f;
    t.ptr(2)[i] = row_input(t, 0)[i % (t.a[0] * 9)] * scale;
  }
}

template <class Point, class Camera>
__device__ inline void observation_xyz(Point point, Camera camera, bool tf32,
                                       bool homogeneous, float *xyz) {
  float dot[4] = {0.f, 0.f, 0.f, 1.f};
  for (int r = 0; r < (homogeneous ? 4 : 3); ++r) {
    float v = 0.f;
    for (int k = 0; k < 4; ++k) {
      float a = camera[4 * r + k], x = k < 3 ? point[k] : 1.f;
      if (tf32) {
        a = nvcuda::wmma::__float_to_tf32(a);
        x = nvcuda::wmma::__float_to_tf32(x);
      }
      v = fmaf(a, x, v);
    }
    dot[r] = v;
  }
  for (int c = 0; c < 3; ++c)
    xyz[c] = finite_output(__fdiv_rn(dot[c], dot[3]));
}

template <class Frame>
__device__ inline bool frame_valid(Frame raw, int points) {
  for (int p = 0; p < points; ++p)
    if (raw[p * 4 + 3] != 0.f)
      return true;
  return false;
}

// Motion rows contain absolute camera XYZ, displacement from the first valid
// observation of that point, and a sinusoid of its normalized frame index.
__device__ __noinline__ void observation_motion(const Task &t, float *) {
  int times = t.a[3], points = t.a[4], width = t.a[2], mode = t.a[5];
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * t.a[1]; i += t.stride() * 128) {
    int b = i / t.a[1], r = i % t.a[1];
    auto raw = row_input(t, 0) + b * times * points * 4;
    if (mode == 1) {
      int time = r / (points + 1) - 1, p = r % (points + 1) - 1;
      bool valid = false;
      for (int j = max(time, 0); j < (time < 0 ? times : time + 1); ++j) {
        auto frame = raw + j * points * 4;
        valid |= p < 0 ? frame_valid(frame, points) : frame[4 * p + 3] != 0.f;
      }
      t.ptr<bool>(2)[i] = valid;
    } else if (mode == 2) {
      t.ptr<bool>(2)[i] = r == 0 || frame_valid(raw + (r - 1) * points * 4, points);
    } else {
      const int time = r / points, p = r % points;
      int anchor = 0, prefix = 0, count = 0;
      while (anchor < times && raw[(anchor * points + p) * 4 + 3] == 0.f)
        ++anchor;
      if (anchor == times)
        anchor = 0;
      for (int j = 0; j < times; ++j) {
        bool valid = frame_valid(raw + j * points * 4, points);
        count += valid;
        prefix += valid && j <= time;
      }
      auto cam = row_input(t, 1) + b * t.a[6];
      float pos[3], ref[3];
      observation_xyz(raw + r * 4, cam, t.a[7], t.a[6] == 16, pos);
      observation_xyz(raw + (anchor * points + p) * 4, cam, t.a[7], t.a[6] == 16, ref);
      float *out = t.ptr(2) + i * width;
      for (int c = 0; c < 3; ++c) {
        out[c] = pos[c];
        out[3 + c] = (pos[c] - ref[c]) * 10.f;
      }
      float clock = __fdiv_rn(float(max(prefix - 1, 0)), float(max(count - 1, 1)));
      int half = (width - 6) / 2;
      for (int c = 0; c < half; ++c)
        sincosf(t.ptr(3)[c] * clock, out + 6 + c, out + 6 + half + c);
    }
  }
}

template <class Pose, class Camera>
__device__ inline void camera_pose(Pose raw, Camera camera, bool tf32,
                                   bool homogeneous, float *pose) {
  observation_xyz(raw, camera, tf32, homogeneous, pose);
  float rotation[9];
  rotation_rows(raw + 3, rotation, 0.f);
  for (int r = 0; r < 2; ++r)
    for (int c = 0; c < 3; ++c)
      pose[3 + 3 * r + c] =
          finite_output(camera[4 * r] * rotation[c] + camera[4 * r + 1] * rotation[3 + c] +
                        camera[4 * r + 2] * rotation[6 + c]);
  pose[9] = finite_output(raw[9]);
}

// Mode selects current anchor, normalized action/flow rows, or flow validity.
__device__ __noinline__ void observation_state(const Task &t, float *) {
  int rows = t.a[1], points = t.a[3], history = t.a[4], mode = t.a[5], cs = t.a[6];
  const float zero[10] = {};
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * rows; i += t.stride() * 128) {
    int b = i / rows, row = i % rows, p = row % points, time = row / points;
    auto source = row_input(t, 0) + b * history * points * t.a[8];
    auto camera = row_input(t, 1) + b * cs;
    auto current = source + ((history - 1) * points + p) * t.a[8];
    if (mode == 4) {
      t.ptr<bool>(2)[i] = time >= history - 1 && current[4] != 0.f;
    } else if (mode == 0) {
      float pose[10];
      camera_pose(current, camera, t.a[7], cs == 16, pose);
      for (int c = 0; c < 9; ++c)
        t.ptr(2)[i * 9 + c] = pose[c];
    } else if (mode == 1) {
      observation_xyz(current, camera, t.a[7], cs == 16, t.ptr(2) + i * 3);
    } else {
      auto raw = time < history ? source + row * t.a[8] : RowInput<float>{zero, nullptr, 0};
      const int width = t.a[2];
      const float *anchor = t.ptr(4) + (b * points + p) * (mode == 2 ? 9 : 3);
      float pose[10];
      if (mode == 2)
        camera_pose(raw, camera, t.a[7], cs == 16, pose);
      else
        observation_xyz(raw, camera, t.a[7], cs == 16, pose);
      float *out = t.ptr(2) + i * width;
      const float *table = t.ptr(3) + time * 2;
      for (int c = 0; c < 3; ++c) {
        float v = __fdiv_rn(pose[c] - anchor[c], table[0]);
        out[c] = isnan(v) ? v : fminf(table[1], fmaxf(-table[1], v));
      }
      if (mode == 2) {
        float ref[9], rot[9];
        rotation_rows(anchor + 3, ref, 1.e-8f);
        rotation_rows(pose + 3, rot, 1.e-8f);
        for (int r = 0; r < 2; ++r)
          for (int c = 0; c < 3; ++c)
            out[3 + 3 * r + c] =
                finite_output(ref[r] * rot[c] + ref[3 + r] * rot[3 + c] + ref[6 + r] * rot[6 + c]);
        out[9] = pose[9];
      } else
        out[3] = finite_output(raw[3]);
    }
  }
}

// Mask layouts share one logical validity vector. The scene region is filled
// from geometric validity by mask_words later, after projection completes.
__device__ inline void observation_valid(const Task &t, float *) {
  int total = t.a[1], cls = t.a[3], flow = t.a[4], skip = t.a[5], actions = t.a[6], spec = t.a[7];
  for (int i = t.rank() * 128 + row_thread(); i < t.a[0] * total; i += t.stride() * 128) {
    int b = i / total, r = i % total;
    bool valid = true;
    if (r >= cls && r < cls + flow - skip)
      valid = t.ptr<bool>(0)[b * flow + skip + r - cls];
    else if (r >= cls + flow - skip && r < cls + flow - skip + actions)
      valid = t.ptr<bool>(1)[b * actions + r - cls - flow + skip];
    else if (r >= total - spec) {
      valid = t.ptr<bool>(3)[b];
      for (int j = 1; !valid && j < t.a[8]; ++j)
        valid = t.ptr<bool>(4)[b * t.a[8] + j];
    }
    t.ptr<bool>(2)[i] = valid;
  }
}

} // namespace row_tasks
