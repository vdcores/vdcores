// Physical BF16 word owned by the Down warp's MMA B fragment.
__device__ __forceinline__ int gate_result_offset(int row, int b, int batch, bool b_layout) {
    constexpr int W = 14336;
    if (!b_layout)
        return b * W + row;
    int lanes = batch == 1 ? 4 : 32;
    return ((row / 16 * lanes + b * 4 + row % 8 / 2) * 4 + row % 16 / 8 * 2 + row % 2);
}

// A's two 8-row MMA output subtiles are paired Gate/Up rows. A single
// retiring lane owns both BF16 arguments to the existing SiLU*Up action.
template <int Warps, bool Compressed, bool PDL, int Lead = 0>
__global__ void gate_project_kernel(const uint4 *w, packed::View packed_w, const unsigned *x, BF *z,
                                    float *partial, int batch, bool b_layout) {
    constexpr int Width = 14336, Rows = 2 * Width;
    int tile = blockIdx.x, part = blockIdx.y, parts = gridDim.y;
    if constexpr (PDL && Lead == 0) {
        // Immutable weights may be prefetched before RMSNorm has produced x.
        int fragment = tile * (H / 16) + (H / 16) * part / parts + threadIdx.x / 32;
        int i = fragment * 32 + threadIdx.x % 32;
        if constexpr (Compressed) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(packed_w.low + i));
            asm volatile("prefetch.global.L2 [%0];" ::"l"(packed_w.codes + i));
        } else {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(w + i));
        }
        cudaGridDependencySynchronize();
    }
    float c[4] = {};
    project_registers<Warps, false, Compressed, Lead>(w, x, c, packed_w, Rows, H, batch, tile, part,
                                                      parts);
    if (threadIdx.x >= 32)
        return;
    int lane = threadIdx.x;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int b = (lane % 4) * 2 + j, row = tile * 8 + lane / 4;
        if (b >= batch) {
            if (b_layout && batch > 1 && parts == 1)
                z[gate_result_offset(row, b, batch, true)] = __float2bfloat16_rn(0);
            continue;
        }
        if (parts == 1) {
            z[gate_result_offset(row, b, batch, b_layout)] =
                gate_value(__float2bfloat16_rn(c[j]), __float2bfloat16_rn(c[j + 2]));
        } else {
            float *dst = partial + (part * batch + b) * Rows;
            dst[row] = c[j];
            dst[row + Width] = c[j + 2];
        }
    }
}

__global__ void gate_collect(const float *partial, BF *z, int batch, int parts, bool b_layout) {
    constexpr int W = 14336;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stored = b_layout && batch > 1 ? 8 : batch;
    if (i >= stored * W) return;
    int b = i / W, row = i % W;
    if (b >= batch) {
        z[gate_result_offset(row,b,batch,true)] = __float2bfloat16_rn(0);
        return;
    }
    float gate = 0, up = 0;
    for (int part = 0; part < parts; ++part) {
        const float *p = partial + (part * batch + b) * 2 * W;
        gate += p[row];
        up += p[row + W];
    }
    z[gate_result_offset(row, b, batch, b_layout)] =
        gate_value(__float2bfloat16_rn(gate), __float2bfloat16_rn(up));
}

template <int Warps, bool Compressed>
cudaError_t launch_gate(cudaStream_t s, const uint4 *dense, packed::View packed_w,
                        const unsigned *x, BF *z, float *partial, int batch, int splits, bool pdl,
                        int lead, bool b_layout) {
    constexpr int W = 14336;
    dim3 grid(W / 8, splits);
    cudaError_t e;
    if (pdl) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = dim3(Warps * 32);
        config.stream = s;
        config.attrs = &attr;
        config.numAttrs = 1;
#define PDL(L)                                                                                     \
    cudaLaunchKernelEx(&config, gate_project_kernel<Warps, Compressed, true, L>, dense, packed_w,  \
                       x, z, partial, batch, b_layout)
        if (lead == 0)
            e = PDL(0);
        else if (lead == 1)
            e = PDL(1);
        else if (lead == 4)
            e = PDL(4);
        else if (lead == 8)
            e = PDL(8);
        else
            return cudaErrorInvalidValue;
#undef PDL
    } else {
        gate_project_kernel<Warps, Compressed, false>
            <<<grid, Warps * 32, 0, s>>>(dense, packed_w, x, z, partial, batch, b_layout);
        e = cudaGetLastError();
    }
    if (e != cudaSuccess || splits == 1)
        return e;
    int stored = b_layout && batch > 1 ? 8 : batch;
    gate_collect<<<(stored * W + 255) / 256, 256, 0, s>>>(partial, z, batch, splits, b_layout);
    return cudaGetLastError();
}
