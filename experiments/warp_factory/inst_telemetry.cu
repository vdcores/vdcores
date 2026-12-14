// Use the same CUDA graph node labeling as the Llama tracer.
#define WF_RESOURCE_TRACE
#include "llama/profile_activity.cu"

__device__ __forceinline__ unsigned long long timer_ns() {
    unsigned long long x;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(x));
    return x;
}

// Dependent loads skip L1. A full cycle through randomized sectors defeats
// arithmetic address prediction. All lanes make the same dependent read.
__global__ void chase(const unsigned *indices, unsigned *records, int stride) {
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    unsigned p = blockIdx.x*stride;
    auto begin=timer_ns();
    auto c=clock64();
#pragma unroll 8
    for(int i=0;i<512;i++) p=__ldcg(indices+p);
    asm volatile("" :: "r"(p) : "memory");
    auto cycles=clock64()-c;
    auto elapsed=timer_ns()-begin;
    if(!threadIdx.x){
        unsigned* row=records+4*blockIdx.x;
        row[0]=cycles; row[1]=elapsed; row[2]=sm; row[3]=p;
    }
}

__global__ void exchange_latency(unsigned *records) {
    __shared__ volatile unsigned sh[64];
    int i=threadIdx.x;
    sh[i]=i;
    __syncthreads();
    auto c=clock64();
#pragma unroll 8
    for(int j=0;j<256;j++){
        unsigned a=sh[i^32];
        __syncthreads();
        sh[i]=a+1;
        __syncthreads();
    }
    if(!i)records[blockIdx.x]=clock64()-c;
}

extern "C" int measure(const void* input, void* output, int workers, int step, cudaStream_t stream) {
    if(input)
        chase<<<workers,32,0,stream>>>((const unsigned*)input,(unsigned*)output,step);
    else
        exchange_latency<<<workers,64,0,stream>>>((unsigned*)output);
    return cudaGetLastError();
}
