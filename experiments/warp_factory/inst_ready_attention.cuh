#pragma once
#include "attention.cuh"
#include "inst_ready.cuh"

namespace wf_ready {
template<int B,int H,int K,int D,int S,int X,int Y,int Z,int T,int Banks,bool Three,
         bool Fragments,bool Padded,bool Trace,bool HomeBySM,int ProducerSMs>
struct QueuedAttention {
    using A=Attention<H,K,D,S,X,Y,Z,T>;
    static constexpr int C=A::C, Groups=H/Y, Tasks=B*Groups*C, Threads=X*Y*Z;
    struct State { Queues<Tasks,Banks,Three?2:1> queues; unsigned arrived[B*Groups]; };

    __device__ static void run(const BF* joined,const BF* cos,const BF* sin,const BF* keys,
            const BF* vals,BF* newk,BF* newv,BF* out,float* partial,float* md,float* prob,
            State* state,unsigned long long* trace) {
        __shared__ typename A::Storage sm;
        __shared__ int next,last;
        int tid=(threadIdx.z*Y+threadIdx.y)*X+threadIdx.x;
        for(;;) {
            if(tid==0) next=state->queues.template next<HomeBySM,ProducerSMs>();
            __syncthreads();
            int job=next;
            if(job<0) break;
            int stage=job/Tasks,tile=job%Tasks;
            bool final=stage==(Three?2:1);
            int group=final?tile:tile/C, chunk=final?0:tile%C;
            A a(group%Groups,chunk,group/Groups);
            if constexpr(Trace) if(!tid) stamp(trace,job,0);
            if(!stage) {
                int first=chunk*Z*T;
                a.rope_q(joined,cos,sin);
                a.template stage<true,true,!Three>(sm,keys,vals,first);
                a.rope_kv(sm,joined,cos,sin,newk,newv,first);
                __syncthreads();
                a.qk(sm); a.online(first);
                if constexpr(Three) a.export_scores(prob,md);
                else {
                    a.pv(sm);
                    __syncthreads();
                    a.merge_z(sm);
                    if(!threadIdx.z) a.publish(partial,md);
                }
            } else if(!final) {
                // Other query groups may still be appending the same tail.
                // Obtain the current V directly from the immutable joined operand.
                int first=chunk*Z*T;
                a.template stage<true,false,true>(sm,nullptr,vals,first);
                if(first<=S-1 && S-1<first+Z*T) {
                    const BF* v=joined+(size_t(a.b)*(H+2*K)+H+K+a.kv)*D;
                    for(int d=tid;d<D;d+=Threads) sm.kv.v[(S-1-first)*D+d]=v[d];
                }
                a.import_scores(prob);
                __syncthreads();
                a.pv(sm); a.export_pv(partial);
            } else if(!threadIdx.z) {
                if constexpr(Three) merge_slices<C,Z,D,X>(a.st,partial,md,a.row);
                else merge_global<C,D,X>(a.st,partial,md,a.row);
                normalize<B,H,D,X,Fragments,Padded>(a.st,out,a.row);
            }
            __syncthreads();
            if(!tid) {
                if constexpr(Trace) stamp(trace,job,1);
                if constexpr(Three) if(!stage) state->queues.push(1,tile);
                if(stage==(Three?1:0) &&
                   Atomic(state->arrived[group]).fetch_add(1,cuda::memory_order_acq_rel)==C-1)
                    state->queues.push(Three?2:1,group);
            }
            __syncthreads();
        }
        finish(state,tid,Threads,last);
    }
};
} // namespace wf_ready
