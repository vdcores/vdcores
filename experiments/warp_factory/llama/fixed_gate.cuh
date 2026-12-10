// Unsplit paired Gate/Up, K=4096. A register lookahead covers an exact
// number of MMA steps. Specialize the input row map at B1 and B8.
template <int Warps, int Depth, int Batch, bool Packet, bool PackedB>
__global__ void fixed_gate(const uint4 *packets, packed::View weights, const unsigned *x, BF *y,
                           int active, bool b_layout, bool acquire) {
    constexpr int K = H / 16;
    static_assert(K % (Warps * Depth) == 0);
    int tile = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int b = Batch == 1 ? 0 : lane / 4;
    if constexpr (Batch == 0)
        b = b < active ? b : 0;
    const unsigned *input = x + b * (H / 2) + lane % 4;
    if (acquire) {
        int first = (tile * K + warp) * 32 + lane;
        if constexpr (Packet) {
            asm volatile(
                "prefetch.global.L2 [%0];" ::"l"(packets + ((tile * (K / 4) + warp) * 96 + lane)));
        } else {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(weights.low + first));
            asm volatile("prefetch.global.L2 [%0];" ::"l"(weights.codes + first));
        }
        cudaGridDependencySynchronize();
    }
    float c[4]{};
#pragma unroll 1
    for (int first = 0; first < K; first += Warps * Depth) {
        uint4 a[Depth];
        uint2 v[Depth];
        packed_packet::Quartet q;
#pragma unroll
        for (int j = 0; j < Depth; ++j) {
            int k = first + j * Warps + warp;
            if constexpr (Packet) {
                static_assert(Depth % 4 == 0);
                if (j % 4 == 0)
                    q = packed_packet::load<Warps>(packets, tile, K / (4 * Warps), k / (4 * Warps),
                                                   warp, lane);
                a[j] = packed_packet::fragment(q, weights.fallback, j % 4, lane);
            } else
                a[j] = packed::fragment(weights, tile * K + k, lane);
            if constexpr (PackedB) {
                constexpr int lanes = Batch == 1 ? 4 : 32;
                v[j] = reinterpret_cast<const uint2 *>(x)[k*lanes + lane%lanes];
            } else v[j] = make_uint2(input[k * 8], input[k * 8 + 4]);
        }
#pragma unroll
        for (int j = 0; j < Depth; ++j) {
            auto f = a[j];
            auto g = v[j];
            MMA::fma(c[0], c[1], c[2], c[3], f.x, f.y, f.z, f.w, g.x, g.y, c[0], c[1], c[2], c[3]);
        }
    }
    __shared__ float4 partial[Warps][32];
    partial[warp][lane] = make_float4(c[0], c[1], c[2], c[3]);
    __syncthreads();
    if (warp)
        return;
#pragma unroll
    for (int u = 1; u < Warps; ++u) {
        float4 a = partial[u][lane];
        c[0] += a.x;
        c[1] += a.y;
        c[2] += a.z;
        c[3] += a.w;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int token = lane % 4 * 2 + j;
        int n = Batch ? Batch : active;
        int row = tile * 8 + lane / 4;
        if (token < n) {
            y[gate_result_offset(row, token, n, b_layout)] =
                gate_value(__float2bfloat16_rn(c[j]), __float2bfloat16_rn(c[j + 2]));
        } else if (b_layout && n > 1) {
            y[gate_result_offset(row,token,n,true)] = __float2bfloat16_rn(0);
        }
    }
}

template <int Warps, int Depth, bool Packet = false>
cudaError_t launch_fixed_gate(cudaLaunchConfig_t *cfg, const uint4 *packets, packed::View w,
                              const unsigned *x, BF *y, int batch, int layout, bool pdl) {
    auto regular = batch == 1 ? fixed_gate<Warps,Depth,1,Packet,false> :
                   batch == 8 ? fixed_gate<Warps,Depth,8,Packet,false> :
                                fixed_gate<Warps,Depth,0,Packet,false>;
    auto mma = batch == 1 ? fixed_gate<Warps,Depth,1,Packet,true> :
               batch == 8 ? fixed_gate<Warps,Depth,8,Packet,true> :
                            fixed_gate<Warps,Depth,0,Packet,true>;
    return cudaLaunchKernelEx(cfg,layout & 2 ? mma : regular,packets,w,x,y,batch,bool(layout & 1),pdl);
}
