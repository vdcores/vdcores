// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2023 by FlashInfer team.
// The online update and QK dot loops specialize FlashInfer's compute_qk
// at the unmasked, already-rotated GQA decode variant. See README.
#pragma once
#include <cooperative_groups.h>
#include <flashinfer/attention/decode.cuh>
#include <flashinfer/attention/variants.cuh>
#include "norm.cuh"

using Variant=flashinfer::DefaultAttention<false,false,false,false>;
template<int D,int S> struct Params {
    float sm_scale=1.f/sqrtf(float(D));
    int window_left=-1;
    __host__ __device__ int get_qo_len(int) const {return 1;}
    __host__ __device__ int get_kv_len(int) const {return S;}
};
template<int D> __device__ __forceinline__ BF rotate(const BF* row,const BF* c,const BF* s,int d) {
    BF v=row[(d+D/2)%D];
    if(d<D/2) v=__hneg(v);
    return __hadd(__hmul(row[d],c[d]),__hmul(v,s[d]));
}
template<int Q,int K,int D,int S,int X,int Y,int Z,int T,int Chunks=(S+Z*T-1)/(Z*T)> struct Attention {
    static_assert(D%X==0 && (Q/K)%Y==0);
    static constexpr int V=D/X, tile=Z*T,C=Chunks;
    using Vector=flashinfer::vec_t<float,V>;
    using State=flashinfer::state_t<V>;
    union alignas(16) Storage {
        struct { BF k[tile*D],v[tile*D]; } kv;
        struct { float o[Z*Y*D],md[Z*Y*2]; } states;
    };
    int x=threadIdx.x,y,z;
    int group,chunk,b,tid,head,kv,length;
    size_t row,base;
    __device__ Attention(int group=blockIdx.x,int chunk=blockIdx.y,int batch=blockIdx.z,int active=S,
                         int logical_y=threadIdx.y,int logical_z=threadIdx.z)
        :y(logical_y),z(logical_z),group(group),chunk(chunk),b(batch),tid((z*Y+y)*X+x),head(group*Y+y),kv(head/(Q/K)),length(active),
         row(size_t(b)*Q+head),base((size_t(b)*K+kv)*S*D) {}
    Params<D,S> params;
    Variant variant{params,uint32_t(b),nullptr};
    Vector q;
    State st;
    float scores[T];
    __device__ void rope_q(const BF* joined,const BF* c,const BF* s) {
        const BF* raw=joined+(size_t(b)*(Q+2*K)+head)*D;
#pragma unroll
        for(int j=0;j<V;++j) q[j]=float(rotate<D>(raw,c,s,x*V+j));
    }
    __device__ void load_q(const BF* query) {q.cast_load(query+row*D+x*V);}
    template<bool Append,bool ReadK=true,bool ReadV=true,bool Full=false> __device__ void stage(Storage& sm,const BF* keys,const BF* vals,int first) {
        for(int i=tid;i<tile*(D/8);i+=X*Y*Z) {
            int pos=first+i/(D/8);
            if constexpr(Append && !Full) if(pos==length-1) continue;
            size_t off=base/8+size_t(first)*(D/8)+i;
            if constexpr(ReadK) reinterpret_cast<uint4*>(sm.kv.k)[i]=(Full || pos<length)?reinterpret_cast<const uint4*>(keys)[off]:make_uint4(0,0,0,0);
            if constexpr(ReadV) reinterpret_cast<uint4*>(sm.kv.v)[i]=(Full || pos<length)?reinterpret_cast<const uint4*>(vals)[off]:make_uint4(0,0,0,0);
        }
    }
    // FlashInfer decode.cuh KV staging, adapted to linear KV and a fused
    // append. Commit K and V together. The producer never reads the row
    // owned by rope_kv, including before the QKV grid dependency resolves.
    __device__ void stage_async(Storage& sm,const BF* keys,const BF* vals,int first) {
        using namespace flashinfer::cp_async;
        if(first+tile<length) {
#pragma unroll
            for(int i=tid*8;i<tile*D;i+=X*Y*Z*8) {
                size_t off=base+size_t(first)*D+i;
                load<128,PrefetchMode::kPrefetch>(sm.kv.k+i,keys+off);
                load<128,PrefetchMode::kPrefetch>(sm.kv.v+i,vals+off);
            }
        } else {
#pragma unroll
            for(int i=tid*8;i<tile*D;i+=X*Y*Z*8) {
                int pos=first+i/D;
                if(pos==length-1) continue;
                bool valid=pos<length;
                size_t off=valid?base+size_t(first)*D+i:0;
                pred_load<128,PrefetchMode::kPrefetch,SharedMemFillMode::kFillZero>(sm.kv.k+i,keys+off,valid);
                pred_load<128,PrefetchMode::kPrefetch,SharedMemFillMode::kFillZero>(sm.kv.v+i,vals+off,valid);
            }
        }
        commit_group();
    }
    // Maintain Stages-1 groups in issue order. Empty groups at the tail
    // keep wait_group's immediate count valid even on a one-tile split.
    template<int Stages,int Stride>
    __device__ void prime(Storage* sm,const BF* keys,const BF* vals,int first) {
#pragma unroll
        for(int s=0;s<Stages-1;++s) {
            if(first+s*Stride<length) stage_async(sm[s],keys,vals,first+s*Stride);
            else flashinfer::cp_async::commit_group();
        }
    }
    template<int Stages,int Stride>
    __device__ void advance(Storage* sm,const BF* keys,const BF* vals,int first,int slot) {
        flashinfer::cp_async::wait_group<Stages-2>();
        // Acquire the current tile and retire all previous-slot readers.
        __syncthreads();
        int next=first+(Stages-1)*Stride;
        if(next<length) stage_async(sm[(slot+Stages-1)%Stages],keys,vals,next);
        else if constexpr(Stages>2) flashinfer::cp_async::commit_group();
    }
    __device__ void rope_kv(Storage& sm,const BF* joined,const BF* c,const BF* s,BF* k,BF* v,int first) {
        if(first<=length-1 && length-1<first+tile) {
            const BF* raw=joined+(size_t(b)*(Q+2*K)+Q+kv)*D;
            for(int d=tid;d<D;d+=X*Y*Z) {
                int slot=(length-1-first)*D+d;
                BF key=rotate<D>(raw,c,s,d),val=raw[K*D+d];
                sm.kv.k[slot]=key;
                sm.kv.v[slot]=val;
                if((group*Y)%(Q/K)==0) {
                    size_t off=base+size_t(length-1)*D+d;
                    k[off]=key;
                    v[off]=val;
                }
            }
        }
    }
    __device__ void qk(Storage& sm) {
#pragma unroll
        for(int j=0;j<T;++j) {
            Vector k;
            k.cast_load(sm.kv.k+((z*T+j)*X+x)*V);
            float s=0.f;
#pragma unroll
            for(int i=0;i<V;++i) s+=q[i]*k[i];
#pragma unroll
            for(int stride=X/2;stride;stride/=2) s+=flashinfer::math::shfl_xor_sync(s,stride);
            scores[j]=s;
        }
    }
    __device__ void online(int first) {
        float m_prev=st.m;
#pragma unroll
        for(int j=0;j<T;++j) {
            int pos=first+z*T+j;
            scores[j]=pos<length?scores[j]*variant.sm_scale_log2:-flashinfer::math::inf;
            st.m=max(st.m,scores[j]);
        }
        float m=max(st.m,-cuda::std::numeric_limits<float>::max());
        float scale=flashinfer::math::ptx_exp2(m_prev-m);
        st.d*=scale;
#pragma unroll
        for(int j=0;j<T;++j) {
            scores[j]=flashinfer::math::ptx_exp2(scores[j]-m);
            st.d+=scores[j];
        }
#pragma unroll
        for(int i=0;i<V;++i) st.o[i]*=scale;
    }
    __device__ size_t slice() const {return (row*C+chunk)*Z+z;}
    __device__ void export_scores(float* prob,float* md) {
        auto i=slice();
        if(x==0) {
#pragma unroll
            for(int j=0;j<T;++j) prob[i*T+j]=scores[j];
            md[2*i]=st.m;
            md[2*i+1]=st.d;
        }
    }
    __device__ void import_scores(const float* prob) {
        auto i=slice();
#pragma unroll
        for(int j=0;j<T;++j) scores[j]=prob[i*T+j];
    }
    __device__ void export_pv(float* partial) {st.o.store(partial+slice()*D+x*V);}
    __device__ void pv(Storage& sm) {
        flashinfer::update_local_state<V,X,T>(sm.kv.v+z*T*D,scores,0,st,x);
    }
    __device__ void merge_z(Storage& sm) {
        flashinfer::sync_state<V,X,Y,Z>(variant,st,sm.states.o,sm.states.md,x,y,z);
    }
    // Each CTA owns a disjoint KV interval in one hardware cluster. Retain
    // the per-head numerator and moments until rank zero has consumed them.
    __device__ void merge_cluster(Storage& sm) {
        auto cluster=cooperative_groups::this_cluster();
        __syncthreads();
        if(z==0) {
            st.o.store(sm.states.o+y*D+x*V);
            if(x==0) {sm.states.md[2*y]=st.m; sm.states.md[2*y+1]=st.d;}
        }
        cluster.sync();
        if(chunk==0 && z==0) {
            State combined;
#pragma unroll
            for(int part=0;part<C;++part) {
                Storage* other=cluster.map_shared_rank(&sm,part);
                Vector o;
                o.load(other->states.o+y*D+x*V);
                combined.merge(o,other->states.md[2*y],other->states.md[2*y+1]);
            }
            st=combined;
        }
        cluster.sync();
    }
    __device__ void publish(float* partial,float* md) {
        size_t i=row*C+chunk;
        st.o.store(partial+i*D+x*V);
        if(x==0) {md[2*i]=st.m;md[2*i+1]=st.d;}
    }
};
template<int C,int D,int X,int Parts=C> __device__ void merge_global(flashinfer::state_t<D/X>& st,
                                              const float* partial,const float* md,int row) {
    static_assert(Parts <= C);
#pragma unroll
    for(int part=0;part<Parts;++part) {
        int i=row*C+part;
        flashinfer::vec_t<float,D/X> o;
        o.load(partial+i*D+threadIdx.x*(D/X));
        st.merge(o,md[2*i],md[2*i+1]);
    }
}
// One CTA per query head. Each warp folds a stripe of the split states,
// then warp zero combines the warp-local softmax numerators and moments.
template<int C,int D,int Parts,int Warps> __device__ void merge_stripes(
        flashinfer::state_t<D/32>& st,const float* partial,const float* md,int row) {
    static_assert(Parts<=C && Parts%Warps==0);
    __shared__ float outputs[Warps*D], moments[2*Warps];
    const int warp=threadIdx.y, lane=threadIdx.x;
#pragma unroll
    for(int part=0;part<Parts;part+=Warps) {
        int i=row*C+part+warp;
        flashinfer::vec_t<float,D/32> o;
        o.load(partial+i*D+lane*(D/32));
        st.merge(o,md[2*i],md[2*i+1]);
    }
    st.o.store(outputs+warp*D+lane*(D/32));
    if(!lane) {moments[2*warp]=st.m; moments[2*warp+1]=st.d;}
    __syncthreads();
    if(!warp) {
#pragma unroll
        for(int w=1;w<Warps;++w) {
            flashinfer::vec_t<float,D/32> o;
            o.load(outputs+w*D+lane*(D/32));
            st.merge(o,moments[2*w],moments[2*w+1]);
        }
    }
}
// The physical row stride stays fixed across graph replays. Only live chunks participate.
template<int C,int D,int X> __device__ void merge_prefix(flashinfer::state_t<D/X>& st,
        const float* partial,const float* md,int row,int active) {
    for(int part=0;part<active;++part) {
        int i=row*C+part;
        flashinfer::vec_t<float,D/X> o;
        o.load(partial+i*D+threadIdx.x*(D/X));
        st.merge(o,md[2*i],md[2*i+1]);
    }
}
template<int C,int Z,int D,int X> __device__ void merge_slices(flashinfer::state_t<D/X>& st,
                                                const float* partial,const float* md,int row) {
#pragma unroll
    for(int part=0;part<C;++part) {
        flashinfer::state_t<D/X> chunk;
#pragma unroll
        for(int z=0;z<Z;++z) {
            size_t i=(size_t(row)*C+part)*Z+z;
            flashinfer::vec_t<float,D/X> o;
            o.load(partial+i*D+threadIdx.x*(D/X));
            chunk.merge(o,md[2*i],md[2*i+1]);
        }
        st.merge(chunk.o,chunk.m,chunk.d);
    }
}
template<int B,int Q,int D,int X,bool Fragments,bool PaddingInitialized=false> __device__ void normalize(
        flashinfer::state_t<D/X>& st,BF* out,int row) {
    st.normalize();
    if constexpr (!Fragments) st.o.cast_store(out+size_t(row)*D+threadIdx.x*(D/X));
    else {
        int b=row/Q,head=row%Q;
#pragma unroll
        for(int i=0;i<D/X;i+=2) {
            int feature=head*D+threadIdx.x*(D/X)+i;
            *reinterpret_cast<__nv_bfloat162*>(out+b_offset<B>(b,feature))
                =__floats2bfloat162_rn(st.o[i],st.o[i+1]);
            if constexpr (B>1 && B<8 && !PaddingInitialized) if(b==0) {
                for(int j=B;j<8;++j)
                    *reinterpret_cast<unsigned*>(out+b_offset<B>(j,feature))=0;
            }
        }
    }
}
