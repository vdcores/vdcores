auto ax = reinterpret_cast<const float *>(a.get<int>(5) + 1024);
float v[8];
#pragma unroll
for (int i = 0; i < 8; i++) {
  float t = float(reinterpret_cast<B *>(&tile)[i]);
  if (!(fabsf(t) <= 0x1p32f)) {
    big = INFINITY;
    t = 0.f;
  }
  v[i] = t * ax[tid * 8 + i];
}
#pragma unroll
for (int j = 1; j < 8; j *= 2) {
#pragma unroll
  for (int i = 0; i < 8; i++) {
    if ((i & j) == 0) {
      float t = v[i];
      v[i] = t + v[i + j];
      v[i + j] = t - v[i + j];
    }
  }
}
#pragma unroll
for (int j = 1; j < 32; j *= 2) {
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float y = __shfl_xor_sync(~0u, v[i], j);
    v[i] = (lane & j) ? (y - v[i]) : (v[i] + y);
  }
}
__shared__ float mid[8][256];
#pragma unroll
for (int j = 32; j <= 64; j *= 2) {
#pragma unroll
  for (int i = 0; i < 8; i++)
    mid[i][tid] = v[i];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float y = mid[i][tid ^ j];
    v[i] = (tid & j) ? (y - v[i]) : (v[i] + y);
  }
  if (j == 32)
    __syncthreads();
}
#pragma unroll
for (int i = 0; i < 8; i++) {
  v[i] *= 0.03125f;
  big = fmaxf(big, fabsf(v[i]));
  xx = fmaf(v[i], v[i], xx);
}
