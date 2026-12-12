#pragma once
#include "attention.cuh"
#include "inst_ready.cuh"

namespace wf_ready {
template<int B,int H,int K,int D,int S,int X,int Y,int Z,int T,int Banks,bool Three,
         bool Fragments,bool Padded,bool Trace,bool HomeBySM,int ProducerSMs,
         int Splits=(S+Z*T-1)/(Z*T),int Stripes=0,int Stages=1>
struct QueuedAttention {
    using A=Attention<H,K,D,S,X,Y,Z,T,Splits>;
    static constexpr bool Live=Stripes>0;
    static_assert(!Live || (!Three && B==1 && Splits>=Y && Stripes<=Y*Z));
    static constexpr int C=A::C, Groups=H/Y, Tasks=B*Groups*C, Threads=X*Y*Z;
    struct State { Queues<Tasks,Banks,Three?2:1> queues; unsigned arrived[B*Groups]; };

    // Consume a query head as soon as its KV group is ready. The logical
    // stripes reproduce the ordinary merge order on a different CTA shape.
    __device__ static void merge_head(typename A::Storage& sm, const float* partial,
                                      const float* md, BF* out, int row, int active) {
        int x=threadIdx.x, stripe=threadIdx.y+Y*threadIdx.z;
        if((C>8 && active<=8) || (C>4 && active<=4) || Stripes==1) {
            if(!stripe) {
                typename A::State st;
                merge_prefix<C,D,X>(st,partial,md,row,active);
                normalize<B,H,D,X,Fragments,Padded>(st,out,row);
            }
            return;
        }
        typename A::State st;
        if(stripe<Stripes) {
            for(int i=stripe;i<active;i+=Stripes) {
                int idx=row*C+i;
                typename A::Vector o;
                o.load(partial+idx*D+x*A::V);
                st.merge(o,md[2*idx],md[2*idx+1]);
            }
            st.o.store(sm.states.o+stripe*D+x*A::V);
            if(!x) {sm.states.md[2*stripe]=st.m; sm.states.md[2*stripe+1]=st.d;}
        }
        __syncthreads();
        if(!stripe) {
#pragma unroll
            for(int i=1;i<Stripes;++i) {
                typename A::Vector o;
                o.load(sm.states.o+i*D+x*A::V);
                st.merge(o,sm.states.md[2*i],sm.states.md[2*i+1]);
            }
            normalize<B,H,D,X,Fragments,Padded>(st,out,row);
        }
    }

    __device__ static void run(const BF* joined,const BF* cos,const BF* sin,const BF* keys,
            const BF* vals,BF* newk,BF* newv,BF* out,float* partial,float* md,float* prob,
            State* state,unsigned long long* trace,const int* cursor=nullptr) {
        __shared__ typename A::Storage tiles[Stages];
        auto& sm=tiles[0];
        __shared__ int next,last;
        int tid=(threadIdx.z*Y+threadIdx.y)*X+threadIdx.x;
        const int length=Live?*cursor+1:S;
        const int active=Live?min(C,(length+A::tile-1)/A::tile):C;
        for(;;) {
            if(tid==0) next=state->queues.template next<HomeBySM,ProducerSMs>(B*Groups*active);
            __syncthreads();
            int job=next;
            if(job<0) break;
            int stage=job/Tasks,tile=job%Tasks;
            bool final=stage==(Three?2:1);
            int group=final?tile:tile/C, chunk=final?0:tile%C;
            if constexpr(Live) {
                group=final?tile/Y:tile%Groups;
                chunk=final?0:tile/Groups;
            }
            A a(group%Groups,chunk,group/Groups,length);
            if constexpr(Trace) if(!tid) stamp(trace,job,0);
            if(Live && !stage) {
                a.rope_q(joined,cos,sin);
                constexpr int stride=C*A::tile;
                int first=chunk*A::tile;
                if constexpr(Stages>1) a.template prime<Stages,stride>(tiles,keys,vals,first);
                for(int slot=0;first<length;first+=stride,slot=(slot+1)%Stages) {
                    auto& tile=tiles[slot];
                    if constexpr(Stages==1) {
                        if(first+A::tile<length) a.template stage<false,true,true,true>(tile,keys,vals,first);
                        else a.template stage<true>(tile,keys,vals,first);
                    }
                    a.rope_kv(tile,joined,cos,sin,newk,newv,first);
                    if constexpr(Stages>1) a.template advance<Stages,stride>(tiles,keys,vals,first,slot);
                    else __syncthreads();
                    a.qk(tile); a.online(first); a.pv(tile);
                    if constexpr(Stages==1) __syncthreads();
                }
                if constexpr(Stages>1) __syncthreads();
                a.merge_z(sm);
                if(!threadIdx.z) a.publish(partial,md);
            } else if(!stage) {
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
            } else if constexpr(Live) {
                merge_head(sm,partial,md,out,tile,active);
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
                   Atomic(state->arrived[group]).fetch_add(1,cuda::memory_order_acq_rel)==active-1) {
                    if constexpr(Live) {
                        for(int h=0;h<Y;++h) state->queues.push(1,group*Y+h);
                    } else state->queues.push(Three?2:1,group);
                }
            }
            __syncthreads();
        }
        finish(state,tid,Threads,last);
    }
};
} // namespace wf_ready
