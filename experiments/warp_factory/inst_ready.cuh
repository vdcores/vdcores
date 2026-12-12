#pragma once
#include <cuda/atomic>
#include <cuda_runtime.h>

namespace wf_ready {
using Atomic = cuda::atomic_ref<unsigned,cuda::thread_scope_device>;

// Each bank is a bounded FIFO for ready successor tiles. Slots have a
// single writer per epoch. Reservation and payload publication are separate.
template<int Tasks,int Banks,int Successors,int Roots=1>
struct Queues {
    static constexpr int Capacity=(Tasks+Banks-1)/Banks;
    unsigned seed,exited;
    unsigned head[Successors][Banks],tail[Successors][Banks];
    unsigned slots[Successors][Banks][Capacity];

    __device__ void push(int stage,int tile) {
        int bank=tile%Banks;
        unsigned slot=Atomic(tail[stage-1][bank]).fetch_add(1,cuda::memory_order_relaxed);
        Atomic(slots[stage-1][bank][slot]).store(tile+1,cuda::memory_order_release);
    }
    __device__ int pop(int stage,int bank) {
        auto h=Atomic(head[stage-1][bank]);
        unsigned idx=h.load(cuda::memory_order_relaxed);
        while(idx<Capacity) {
            unsigned ticket=Atomic(slots[stage-1][bank][idx]).load(cuda::memory_order_acquire);
            if(!ticket) break;
            if(h.compare_exchange_weak(idx,idx+1,cuda::memory_order_relaxed))
                return int(ticket)-1;
        }
        return -1;
    }
    __device__ int claim_root(int active) {
        unsigned ticket = Atomic(seed).fetch_add(1, cuda::memory_order_relaxed);
        if (ticket >= Roots * active) return -1;
        return int(ticket % Roots) * Tasks + int(ticket / Roots);
    }
    // The compiler can assign a home FIFO and producer preference by physical SM.
    // Every worker can steal ready work once its preferred work runs dry.
    // A worker that publishes new work returns here, guaranteeing progress
    // even when only one CTA is resident and no other worker is polling.
    template<bool HomeBySM, int ProducerSMs>
    __device__ int next(int active=Tasks) {
        static_assert(ProducerSMs >= 0 && ProducerSMs <= Banks);
        unsigned sm = 0;
        if constexpr (HomeBySM || ProducerSMs > 0) {
            asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        }
        int bank = (HomeBySM ? sm : blockIdx.x) % Banks;
        bool prefer_root = ProducerSMs > 0 && sm % Banks < ProducerSMs;
        if (prefer_root) {
            int root = claim_root(active);
            if (root >= 0) return root;
        }
#pragma unroll
        for(int s=Successors;s>=1;--s) {
#pragma unroll
            for(int k=0;k<Banks;++k) {
                int t=pop(s,(bank+k)%Banks);
                if(t>=0) return (s+Roots-1)*Tasks+t;
            }
        }
        return prefer_root ? -1 : claim_root(active);
    }
};

template<class State>
__device__ void finish(State* state,int tid,int threads,int& last) {
    if(tid==0) last=Atomic(state->queues.exited).fetch_add(1,cuda::memory_order_acq_rel)+1==gridDim.x;
    __syncthreads();
    if(last) {
        auto p=reinterpret_cast<unsigned*>(state);
        for(int i=tid;i<int(sizeof(State)/sizeof(unsigned));i+=threads) p[i]=0;
    }
}
__device__ inline void stamp(unsigned long long* trace,int job,int phase) {
    unsigned long long t; unsigned sm;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    trace[3*job+phase]=t;
    if(!phase) trace[3*job+2]=sm;
}
} // namespace wf_ready
