#pragma once
// SM90 block-scope CUDA barriers. Producers publish an entire SSA frontier.
// Every consumer warp must release a slot before its next generation.
namespace wf_tile {
template<int Slots,int Readers,int Arrivals> struct alignas(8) Channel {
    unsigned long long ready[Slots],free[Slots];
    __device__ static unsigned addr(const void* ptr) { return __cvta_generic_to_shared(ptr); }
    __device__ void init() {
#pragma unroll
        for(int i=0;i<Slots;++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(addr(ready+i)),"r"(Arrivals):"memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(addr(free+i)),"r"(Readers):"memory");
        }
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
    }
    __device__ static void wait(unsigned long long* bar,int phase) {
        unsigned ok;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p; }"
                         :"=r"(ok):"r"(addr(bar)),"r"(phase):"memory");
        } while(!ok);
    }
    __device__ void acquire(int i) { if(i>=Slots) wait(free+i%Slots,((i/Slots)&1)^1); }
    __device__ void consume(int i) { wait(ready+i%Slots,(i/Slots)&1); }
    __device__ static void signal(unsigned long long* bar,int lane) {
        __syncwarp();
        if(!lane) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(addr(bar)):"memory");
    }
    __device__ void publish(int i,int lane) { signal(ready+i%Slots,lane); }
    __device__ void release(int i,int lane) { signal(free+i%Slots,lane); }
    template<int Bytes>
    __device__ void bulk(int i,int lane,void* dst,const void* src,int valid,int reserved) {
        // Reserved bytes are produced locally by another instruction.
        if(valid+reserved<Bytes) {
            for(int j=valid+reserved+16*lane;j<Bytes;j+=512)
                reinterpret_cast<uint4*>(dst)[j/16]=make_uint4(0,0,0,0);
            __syncwarp();
        }
        if(!lane) {
            unsigned bar=addr(ready+i%Slots);
            if(valid) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(bar),"r"(valid):"memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                             ::"r"(addr(dst)),"l"(src),"r"(valid),"r"(bar):"memory");
            } else {
                asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(bar):"memory");
            }
        }
    }
};

// Non-aligned named barriers let disjoint warp groups use arrive and
// sync independently. Each generation consumes a separate ready/free pair.
template<int Slots,int Threads> struct Named {
    static_assert(2*Slots+2<=16);
    __device__ void init() {}
    __device__ static void arrive(int id) {
        asm volatile("barrier.arrive %0,%1;"::"r"(id),"n"(Threads):"memory");
    }
    __device__ static void wait(int id) {
        asm volatile("barrier.sync %0,%1;"::"r"(id),"n"(Threads):"memory");
    }
    __device__ void acquire(int i) { if(i>=Slots) wait(3+2*(i%Slots)); }
    __device__ void publish(int i,int) { arrive(2+2*(i%Slots)); }
    __device__ void consume(int i) { wait(2+2*(i%Slots)); }
    __device__ void release(int i,int) { arrive(3+2*(i%Slots)); }
};

template<int Bytes,int Threads,bool Async>
__device__ __forceinline__ void copy(void* dst,const void* src,int tid,int valid,int reserved) {
    using namespace flashinfer::cp_async;
    auto out=static_cast<uint4*>(dst);
    auto in=static_cast<const uint4*>(src);
    if(valid==Bytes) {
#pragma unroll
        for(int j=tid;j<Bytes/16;j+=Threads) {
            if constexpr(Async) load<128,PrefetchMode::kPrefetch>(out+j,in+j);
            else out[j]=in[j];
        }
        return;
    }
#pragma unroll
    for(int j=tid*16;j<Bytes;j+=Threads*16) {
        if(j<valid) {
            if constexpr(Async) load<128,PrefetchMode::kPrefetch>(out+j/16,in+j/16);
            else out[j/16]=in[j/16];
        } else if(j>=valid+reserved) out[j/16]=make_uint4(0,0,0,0);
    }
}
} // namespace wf_tile
