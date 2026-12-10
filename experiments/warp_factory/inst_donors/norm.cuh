// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2023 by FlashInfer team.
// Numerical instructions adapted from FlashInfer's RMSNormKernel (see README).
#pragma once
#include <flashinfer/vec_dtypes.cuh>
#include <flashinfer/math.cuh>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
using BF = __nv_bfloat16;
template<int B> __device__ __forceinline__ int b_offset(int b, int feature) {
    constexpr int width = B == 1 ? 4 : 32;
    return ((feature/16*width+b*4+feature%8/2)*4+feature%16/8*2+feature%2);
}
template<int H, int N> struct Norm {
    constexpr static int V=8, rounds=(H+N*V-1)/(N*V);
    using Vec=flashinfer::vec_t<BF,V>;
    Vec x[rounds];
    __device__ int column(int r) const { return (r*N+threadIdx.x)*V; }
    __device__ void load(const BF* row) {
#pragma unroll
        for(int r=0;r<rounds;++r) {
            if(column(r)<H) x[r].load(row+column(r)); else x[r].fill(0.f);
        }
    }
    __device__ void publish(BF* row) {
#pragma unroll
        for(int r=0;r<rounds;++r) if(column(r)<H) x[r].store(row+column(r));
    }
    __device__ float sumsq() {
        float sum=0.f;
#pragma unroll
        for(int r=0;r<rounds;++r) {
#pragma unroll
            for(int j=0;j<V;++j) sum+=float(x[r][j])*float(x[r][j]);
        }
#pragma unroll
        for(int offset=16;offset;offset/=2) sum+=flashinfer::math::shfl_xor_sync(sum,offset);
        return sum;
    }
    // Each warp consumes the same small vector of warp sums and computes
    // the same XOR tree. No second CTA-wide notification is needed.
    __device__ float reduce_in_each_warp(float sum,float* scratch,float eps) {
        if constexpr(N>32) {
            int lane=threadIdx.x%32;
            if(lane==0) scratch[threadIdx.x/32]=sum;
            __syncthreads();
            sum=lane<N/32?scratch[lane]:0.f;
#pragma unroll
            for(int offset=16;offset;offset/=2) sum+=flashinfer::math::shfl_xor_sync(sum,offset);
        }
        return flashinfer::math::rsqrt(sum/float(H)+eps);
    }
    __device__ float reduce(float sum,float* scratch,float eps) {
        int lane=threadIdx.x%32,warp=threadIdx.x/32;
        if(lane==0) scratch[warp]=sum;
        __syncthreads();
        if(warp==0) {
            sum=lane<N/32?scratch[lane]:0.f;
#pragma unroll
            for(int offset=16;offset;offset/=2) sum+=flashinfer::math::shfl_xor_sync(sum,offset);
            if(lane==0) scratch[0]=sum;
        }
        __syncthreads();
        return flashinfer::math::rsqrt(scratch[0]/float(H)+eps);
    }
    // One CTA owns a contiguous portion of the row. Rank zero reduces the
    // per-rank sums; all ranks read the same scale before its owner retires.
    template<int Ranks> __device__ float cluster_inverse(float sum,float* scratch,float eps) {
        const int lane=threadIdx.x%32;
        if (!lane) scratch[threadIdx.x/32]=sum;
        __syncthreads();
        if (threadIdx.x<32) {
            sum=lane<N/32?scratch[lane]:0.f;
            for (int i=16;i;i/=2) sum+=__shfl_xor_sync(0xffffffff,sum,i);
            if (!lane) scratch[0]=sum;
        }
        auto cluster=cooperative_groups::this_cluster();
        cluster.sync();
        if (cluster.block_rank()==0 && threadIdx.x<32) {
            float part=lane<Ranks ? *cluster.map_shared_rank(scratch,lane) : 0.f;
            for (int i=16;i;i/=2) part+=__shfl_xor_sync(0xffffffff,part,i);
            if (!lane) scratch[1]=flashinfer::math::rsqrt(part/float(H*Ranks)+eps);
        }
        cluster.sync();
        float inv=*cluster.map_shared_rank(scratch+1,0);
        cluster.sync();
        return inv;
    }
    template<int B,bool Fragments,bool StageNorm=false,bool PaddingInitialized=false,int Full=H> __device__ void apply(const BF* gamma,float inv,BF* out,int b,int offset=0) {
#pragma unroll
        for(int r=0;r<rounds;++r) if(column(r)<H) {
            Vec w,y;
            w.load(gamma+offset+column(r));
#pragma unroll
            for(int j=0;j<V;++j) {
                if constexpr (StageNorm) {
                    BF normalized=__float2bfloat16_rn(float(x[r][j])*inv);
                    y[j]=__hmul_rn(normalized,w[j]);
                } else {
                    y[j]=float(x[r][j])*inv*float(w[j]);
                }
            }
            if constexpr (!Fragments) y.store(out+b*Full+offset+column(r));
            else {
#pragma unroll
                for(int j=0;j<V;j+=2) {
                    const auto val=*reinterpret_cast<const __nv_bfloat162*>(&y[j]);
                    *reinterpret_cast<__nv_bfloat162*>(out+b_offset<B>(b,offset+column(r)+j))=val;
                    if constexpr (B>1 && B<8 && !PaddingInitialized) if(b==0)
                        for(int empty=B;empty<8;++empty)
                            *reinterpret_cast<unsigned*>(out+b_offset<B>(empty,offset+column(r)+j))=0;
                }
            }
        }
    }
};
