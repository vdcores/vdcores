#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
using BF = __nv_bfloat16;
constexpr int H = 4096;

template<bool Fragment, bool Trigger>
__global__ __launch_bounds__(256) void normalize(const BF* x,const BF* gamma,BF* out,int batch,float eps) {
    if constexpr (Trigger) cudaTriggerProgrammaticLaunchCompletion();
    int t=threadIdx.x, lane=t%32, warp=t/32;
    int row=blockIdx.x<batch ? blockIdx.x : 0;
    alignas(16) BF v[16], g[16], y[16];
    const uint4* src=reinterpret_cast<const uint4*>(x+row*H+t*16);
    const uint4* w=reinterpret_cast<const uint4*>(gamma+t*16);
    #pragma unroll
    for (int j=0;j<2;++j) {
        reinterpret_cast<uint4*>(v)[j]=src[j];
        reinterpret_cast<uint4*>(g)[j]=w[j];
    }
    float sum0=0, sum1=0;
    #pragma unroll
    for (int j=0;j<16;j+=2) {
        float a=__bfloat162float(v[j]), b=__bfloat162float(v[j+1]);
        sum0=fmaf(a,a,sum0); sum1=fmaf(b,b,sum1);
    }
    float sum=sum0+sum1;
    #pragma unroll
    for (int delta=16;delta;delta/=2) sum+=__shfl_down_sync(0xffffffff,sum,delta);
    __shared__ float sums[8];
    if (!lane) sums[warp]=sum;
    __syncthreads();
    // Eight active lanes sum the block partials. All lanes in the first warp participate.
    if (!warp) {
        sum=lane<8 ? sums[lane] : 0.f;
        #pragma unroll
        for (int delta=4;delta;delta/=2) sum+=__shfl_down_sync(0xffffffff,sum,delta);
        if (!lane) sums[0]=rsqrtf(sum*(1.f/H)+eps);
    }
    __syncthreads();
    float scale=sums[0];
    #pragma unroll
    for (int j=0;j<16;++j)
        y[j]=__float2bfloat16_rn((__bfloat162float(v[j])*scale)*__bfloat162float(g[j]));
    if constexpr (Fragment) {
        int lanes=batch==1 ? 4 : 32;
        uint2* dst=reinterpret_cast<uint2*>(out)+t*lanes+blockIdx.x*4;
        const unsigned* words=reinterpret_cast<const unsigned*>(y);
        #pragma unroll
        for (int j=0;j<4;++j) dst[j]=make_uint2(words[j],words[j+4]);
    } else {
        uint4* dst=reinterpret_cast<uint4*>(out+row*H+t*16);
        dst[0]=reinterpret_cast<const uint4*>(y)[0]; dst[1]=reinterpret_cast<const uint4*>(y)[1];
    }
}
}

extern "C" int wf_rms_fp32(const BF* x,const BF* w,BF* y,int batch,float eps,int fragments,int trigger,
                           cudaStream_t s) {
    if (batch<1 || batch>8) return cudaErrorInvalidValue;
    int blocks=fragments && batch>1 ? 8 : batch;
    if (fragments) {
        if (trigger) normalize<true,true><<<blocks,256,0,s>>>(x,w,y,batch,eps);
        else normalize<true,false><<<blocks,256,0,s>>>(x,w,y,batch,eps);
    } else {
        if (trigger) normalize<false,true><<<blocks,256,0,s>>>(x,w,y,batch,eps);
        else normalize<false,false><<<blocks,256,0,s>>>(x,w,y,batch,eps);
    }
    return cudaGetLastError();
}
