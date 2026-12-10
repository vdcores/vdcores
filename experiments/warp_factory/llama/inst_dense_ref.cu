// Independent uncompressed golden for CTA widths beyond the earlier packet benchmark.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
using BF = __nv_bfloat16;

template <int Warps>
__global__ void raw_mma(const uint4 *raw, const unsigned *x, BF *y, float *partial,
                        const BF *residual, int rows, int cols, int batch) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, tile = blockIdx.x, split = blockIdx.y,
        splits = gridDim.y;
    int packets = cols / (64 * Warps), first = packets * split / splits,
        last = packets * (split + 1) / splits;
    int b = lane / 4;
    const unsigned *input = x + (b < batch ? b : 0) * (cols / 2) + lane % 4;
    float c[4]{};
    for (int p = first; p < last; ++p) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int k = (p * 4 + j) * Warps + warp;
            uint4 a = raw[(tile * (cols / 16) + k) * 32 + lane];
            unsigned b0 = input[8 * k], b1 = input[8 * k + 4];
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
        }
    }
    __shared__ float4 sums[Warps][32];
    sums[warp][lane] = make_float4(c[0], c[1], c[2], c[3]);
    __syncthreads();
    if (warp)
        return;
    for (int i = 1; i < Warps; ++i) {
        float4 a = sums[i][lane];
        c[0] += a.x;
        c[1] += a.y;
        c[2] += a.z;
        c[3] += a.w;
    }
    for (int j = 0; j < 4; ++j) {
        int t = 2 * (lane % 4) + j % 2;
        if (t >= batch)
            continue;
        int idx = t * rows + 16 * tile + lane / 4 + (j / 2) * 8;
        if (splits > 1)
            partial[split * rows * batch + idx] = c[j];
        else {
            BF value = __float2bfloat16_rn(c[j]);
            y[idx] = residual ? __hadd(value, residual[idx]) : value;
        }
    }
}

__global__ void raw_collect(const float *p, BF *y, const BF *residual, int n, int splits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float v = p[i];
    for (int s = 1; s < splits; ++s)
        v += p[s * n + i];
    BF z = __float2bfloat16_rn(v);
    y[i] = residual ? __hadd(z, residual[i]) : z;
}

extern "C" int wf_inst_raw(const uint4 *raw, const unsigned *x, BF *y, float *partial,
                           const BF *residual, int rows, int cols, int batch, int w, int splits,
                           cudaStream_t s) {
    dim3 grid(rows / 16, splits);
    if (w == 16)
        raw_mma<16><<<grid, 512, 0, s>>>(raw, x, y, partial, residual, rows, cols, batch);
    else if (w == 32)
        raw_mma<32><<<grid, 1024, 0, s>>>(raw, x, y, partial, residual, rows, cols, batch);
    else
        return cudaErrorInvalidValue;
    auto error = cudaGetLastError();
    if (error != cudaSuccess || splits == 1)
        return error;
    int n = rows * batch;
    raw_collect<<<(n + 255) / 256, 256, 0, s>>>(partial, y, residual, n, splits);
    return cudaGetLastError();
}
