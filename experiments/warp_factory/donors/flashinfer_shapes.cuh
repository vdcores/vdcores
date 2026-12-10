// Hopper launch adapters for unmodified upstream compute_qk, update_local_state,
// sync_state and normalize/merge. X lanes own a head, Y heads share KV, and
// independent Z groups reduce neighboring token slices of T positions.
template<int X, int Y, int Z, int T, bool Split>
__global__ void shaped_decode(const BF* joined, const BF* cosine, const BF* sine,
                              BF* keys, BF* values, BF* out, float* work, int seq, int chunks) {
    constexpr int vec = dim/X, tile = Z*T;
    static_assert((X==16 || X==32) && (Y==1 || Y==4) && tile<=64);
    struct Tiles { BF k[tile*dim], v[tile*dim]; };
    struct States { float o[Z*Y*dim], md[Z*Y*2]; };
    __shared__ __align__(16) union { Tiles kv; States states; } shared;
    const int x=threadIdx.x, y=threadIdx.y, z=threadIdx.z;
    const int tid=(z*Y+y)*X+x;
    const int b=blockIdx.z, head=blockIdx.x*Y+y, kv_head=head/grouped_heads;
    const size_t row=size_t(b)*q_heads+head;
    const size_t base=(size_t(b)*kv_heads+kv_head)*seq*dim;
    const BF* qkv=joined+size_t(b)*(q_heads+2*kv_heads)*dim;
    flashinfer::vec_t<float,vec> q, freq;
#pragma unroll
    for (int j=0;j<vec;++j) q[j]=float(wf_rotary_component(qkv+head*dim,cosine,sine,x*vec+j));
    flashinfer::state_t<vec> state;
    const Params params{seq};
    const Variant variant(params,b,nullptr);
    const int first_block=Split ? int(blockIdx.y) : 0;
    const int last_block=Split ? first_block+1 : (seq+tile-1)/tile;
    for (int block=first_block;block<last_block;++block) {
        const int first=block*tile;
        for(int i=tid;i<tile*(dim/8);i+=X*Y*Z) {
            const int pos=first+i/(dim/8);
            auto* sk=reinterpret_cast<uint4*>(shared.kv.k);
            auto* sv=reinterpret_cast<uint4*>(shared.kv.v);
            if(pos<seq-1) {
                const size_t off=base/8 + size_t(first)*(dim/8)+i;
                sk[i]=reinterpret_cast<const uint4*>(keys)[off];
                sv[i]=reinterpret_cast<const uint4*>(values)[off];
            } else if (pos>=seq) {
                sk[i]=sv[i]=make_uint4(0,0,0,0);
            }
        }
        if(first<=seq-1 && seq-1<first+tile) {
            for(int d=tid;d<dim;d+=X*Y*Z) {
                int slot=(seq-1-first)*dim+d;
                BF k=wf_rotary_component(qkv+(q_heads+kv_head)*dim,cosine,sine,d);
                BF v=qkv[(q_heads+kv_heads+kv_head)*dim+d];
                shared.kv.k[slot]=k;
                shared.kv.v[slot]=v;
                // When Y=1 multiple query CTAs produce the same local K/V.
                // Only the first head in the GQA group owns its cache update.
                if((int(blockIdx.x)*Y)%grouped_heads==0) {
                    size_t off=base+size_t(seq-1)*dim+d;
                    keys[off]=k;
                    values[off]=v;
                }
            }
        }
        __syncthreads();
        float scores[T];
        flashinfer::compute_qk<flashinfer::PosEncodingMode::kNone,vec,X,T>(
            params,variant,b,shared.kv.k+z*T*dim,q,freq,first,first,seq,head,kv_head,scores,state,x,y,z);
        flashinfer::update_local_state<vec,X,T>(shared.kv.v+z*T*dim,scores,0,state,x);
        __syncthreads();
    }
    flashinfer::sync_state<vec,X,Y,Z>(variant,state,shared.states.o,shared.states.md,x,y,z);
    if(z!=0) return;
    if constexpr(Split) {
        const size_t chunk=row*chunks+blockIdx.y;
        const size_t total=size_t(gridDim.z)*q_heads*chunks;
        state.o.store(work+chunk*dim+x*vec);
        if(x==0) {
            work[total*dim+chunk*2]=state.m;
            work[total*dim+chunk*2+1]=state.d;
        }
    } else {
        state.normalize();
        state.o.cast_store(out+row*dim+x*vec);
    }
}

template<int X,int Y,int Z,int T,bool Split>
cudaError_t launch_shape(const BF* qkv,const BF* c,const BF* s,BF* k,BF* v,BF* out,float* work,
                         int batch,int seq,bool fragments,cudaStream_t stream) {
    const int chunks=(seq+Z*T-1)/(Z*T);
    const dim3 grid(q_heads/Y,Split?chunks:1,batch);
    shaped_decode<X,Y,Z,T,Split><<<grid,dim3(X,Y,Z),0,stream>>>(qkv,c,s,k,v,out,work,seq,chunks);
    if constexpr(Split) {
        if(auto rc=cudaGetLastError();rc!=cudaSuccess) return rc;
        if (fragments) {
            int storage=batch==1 ? 1 : 8;
            merge_fragments<<<storage*q_heads,32,0,stream>>>(work,out,chunks,batch);
        } else {
            merge<<<batch*q_heads,32,0,stream>>>(work,out,chunks,size_t(batch)*q_heads*chunks);
        }
    }
    return cudaGetLastError();
}
