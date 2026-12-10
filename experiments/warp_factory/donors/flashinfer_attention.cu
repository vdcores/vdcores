// Adapters for the unmodified FlashInfer decode.cuh and state.cuh actions.
// Each warp owns one query head. Four query heads in the same GQA group
// share a 16-position KV tile. Global cache layout is [batch,8,seq,128].
#include <flashinfer/attention/decode.cuh>
#include <flashinfer/attention/variants.cuh>
#include "../llama/rotary.cuh"

namespace {
using BF = __nv_bfloat16;
constexpr int dim = 128;
constexpr int q_heads = 32;
constexpr int kv_heads = 8;
constexpr int grouped_heads = q_heads / kv_heads;
constexpr int positions = 16;
constexpr int values_per_lane = dim / 32;
using Vector = flashinfer::vec_t<float, values_per_lane>;
using State = flashinfer::state_t<values_per_lane>;
using Variant = flashinfer::DefaultAttention<false, false, false, false>;

enum class Plan { Separate, Chunk, Row };
struct Params {
    int seq;
    float sm_scale = 0.08838834764831844f;  // 1/sqrt(128)
    int window_left = -1;
    __host__ __device__ int get_qo_len(int) const { return 1; }
    __host__ __device__ int get_kv_len(int) const { return seq; }
};

template<bool append = false>
__device__ void load_tile(const BF* base, BF* tile, int first, int seq) {
    // All warps participate. Align vector loads and explicitly fill the tail.
    int worker = threadIdx.y * 32 + threadIdx.x;
    constexpr int vectors = positions * dim / 8;
    for (int i = worker; i < vectors; i += grouped_heads * 32) {
        auto* dest = reinterpret_cast<uint4*>(tile);
        auto* src = reinterpret_cast<const uint4*>(base);
        int pos = first + i / (dim / 8);
        // The last CTA's rotary producer owns the last shared and global slot.
        if constexpr (append) if (pos == seq - 1) continue;
        dest[i] = pos < seq
                      ? src[size_t(first) * (dim / 8) + i]
                      : make_uint4(0, 0, 0, 0);
    }
}

// Separate publishes local softmax weights and m,d for the standalone PV
// kernel. Chunk fuses PV in registers and exports one state for merge. Row
// keeps the state in this warp over the entire sequence and normalizes here.
struct RotaryAppend {
    const BF *cosine, *sine;
    BF *key_cache, *value_cache;
};

template<Plan plan, bool append = false>
__global__ void qk(const BF* query, const BF* keys, const BF* values, BF* out,
                   float* work, int seq, int chunks, RotaryAppend rotary = {}) {
    __shared__ __align__(16) BF k[positions * dim];
    __shared__ __align__(16) BF v[plan == Plan::Separate ? 1 : positions * dim];
    const int lane = threadIdx.x;
    const int kv = blockIdx.x;
    const int batch = blockIdx.z;
    const int head = kv * grouped_heads + threadIdx.y;
    const size_t row = size_t(batch) * q_heads + head;
    const size_t base = ((size_t(batch) * kv_heads + kv) * seq) * dim;
    const size_t chunk = row * chunks + blockIdx.y;
    const size_t total_chunks = size_t(gridDim.z) * q_heads * chunks;
    const Params params{seq};
    const Variant variant(params, batch, nullptr);
    Vector q, unused_freq;
    const BF* joined = nullptr;
    if constexpr (append) {
        static_assert(plan == Plan::Chunk);
        joined = query + size_t(batch) * (q_heads + 2 * kv_heads) * dim;
#pragma unroll
        for (int j=0; j<values_per_lane; ++j) {
            int d = lane * values_per_lane + j;
            q[j] = float(wf_rotary_component(joined + head * dim, rotary.cosine, rotary.sine, d));
        }
    } else {
        q.cast_load(query + row * dim + lane * values_per_lane);
    }
    State st;
    const int first_chunk = plan == Plan::Row ? 0 : int(blockIdx.y);
    const int end_chunk = plan == Plan::Row ? chunks : first_chunk + 1;
    for (int part = first_chunk; part < end_chunk; ++part) {
        const int first = part * positions;
        load_tile<append>(keys + base, k, first, seq);
        if constexpr (plan != Plan::Separate) load_tile<append>(values + base, v, first, seq);
        if constexpr (append) {
            if (part == chunks - 1) {
                const int d = threadIdx.y * 32 + lane;
                const BF* raw_k = joined + (q_heads + kv) * dim;
                const BF* raw_v = joined + (q_heads + kv_heads + kv) * dim;
                const BF new_k = wf_rotary_component(raw_k, rotary.cosine, rotary.sine, d);
                const BF new_v = raw_v[d];
                const size_t offset = size_t(seq - 1) * dim + d;
                const int shared = (seq - 1 - first) * dim + d;
                rotary.key_cache[base + offset] = k[shared] = new_k;
                rotary.value_cache[base + offset] = v[shared] = new_v;
            }
        }
        __syncthreads();
        float score[positions];
        flashinfer::compute_qk<flashinfer::PosEncodingMode::kNone,
                               values_per_lane, 32, positions>(
            params, variant, batch, k, q, unused_freq, first, first, seq, head,
            kv, score, st, lane, threadIdx.y, 0);
        if constexpr (plan == Plan::Separate) {
            if (lane < positions) work[total_chunks * (dim + 2) + chunk * positions + lane] = score[lane];
        } else {
            flashinfer::update_local_state<values_per_lane, 32, positions>(v, score, 0, st, lane);
        }
        __syncthreads(); // K and V can now be replaced by the next iteration
    }
    if constexpr (plan == Plan::Row) {
        st.normalize();
        st.o.cast_store(out + row * dim + lane * values_per_lane);
    } else {
        if (!lane) {
            work[total_chunks * dim + 2 * chunk] = st.m;
            work[total_chunks * dim + 2 * chunk + 1] = st.d;
        }
        if constexpr (plan == Plan::Chunk) st.o.store(work + chunk * dim + lane * values_per_lane);
    }
}

__global__ void pv(const BF* values, float* work, int seq, int chunks) {
    __shared__ __align__(16) BF v[positions * dim];
    const int lane = threadIdx.x;
    const int kv = blockIdx.x;
    const int batch = blockIdx.z;
    const size_t row = (size_t(batch) * kv_heads + kv) * grouped_heads + threadIdx.y;
    const size_t chunk = row * chunks + blockIdx.y;
    const size_t total_chunks = size_t(gridDim.z) * q_heads * chunks;
    const BF* base = values + ((size_t(batch) * kv_heads + kv) * seq) * dim;
    load_tile(base, v, blockIdx.y * positions, seq);
    __syncthreads();
    float score[positions];
    const float* saved = work + total_chunks * (dim + 2) + chunk * positions;
#pragma unroll
    for (int j = 0; j < positions; ++j) score[j] = saved[j];
    State st;
    flashinfer::update_local_state<values_per_lane, 32, positions>(v, score, 0, st, lane);
    st.o.store(work + chunk * dim + lane * values_per_lane);
}

__global__ void merge(const float* work, BF* out, int chunks, size_t total_chunks) {
    const int row = blockIdx.x;
    State st;
    for (int i = 0; i < chunks; ++i) {
        const size_t chunk = size_t(row) * chunks + i;
        Vector partial;
        partial.load(work + chunk * dim + threadIdx.x * values_per_lane);
        const float* md = work + total_chunks * dim + chunk * 2;
        st.merge(partial, md[0], md[1]);
    }
    st.normalize();
    st.o.cast_store(out + size_t(row) * dim + threadIdx.x * values_per_lane);
}
// One warp merges a head's FP32 states in the same order as merge(). The
// epilogue rounds each element once and writes direct MMA B operand words.
// For 2..7 rows, the extra physical lanes used by m16n8k16 receive zero.
__global__ void merge_fragments(const float* work, BF* out, int chunks, int batch) {
    const int row=blockIdx.x, b=row/q_heads, head=row%q_heads, lane=threadIdx.x;
    Vector output;
    if (b<batch) {
        State st;
        const size_t n=size_t(batch)*q_heads*chunks;
        for (int part=0;part<chunks;++part) {
            size_t i=size_t(row)*chunks+part;
            Vector partial;
            partial.load(work+i*dim+lane*values_per_lane);
            const float* md=work+n*dim+i*2;
            st.merge(partial,md[0],md[1]);
        }
        st.normalize();
        output=st.o;
    } else {
        output.fill(0.f);
    }
    const int width=batch==1 ? 4 : 32;
#pragma unroll
    for(int j=0;j<values_per_lane;j+=2) {
        int feature=head*dim+lane*values_per_lane+j;
        int off=((feature/16*width+b*4+feature%8/2)*4+feature%16/8*2+feature%2);
        reinterpret_cast<__nv_bfloat162*>(out+off)[0]=__floats2bfloat162_rn(output[j],output[j+1]);
    }
}

#include "flashinfer_shapes.cuh"
}  // namespace

extern "C" int wf_fi_attention(const void* query, const void* keys, const void* values,
                               void* output, float* work, int batch, int seq,
                               int policy, cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || policy < 0 || policy > 2 || (!work && policy != 2))
        return cudaErrorInvalidValue;
    const int chunks = 1 + (seq - 1) / positions;
    const dim3 grid(kv_heads, policy == 2 ? 1 : chunks, batch);
    const dim3 threads(32, grouped_heads);
    const auto* q = static_cast<const BF*>(query);
    const auto* k = static_cast<const BF*>(keys);
    const auto* v = static_cast<const BF*>(values);
    auto* out = static_cast<BF*>(output);
    if (policy == 2) {
        qk<Plan::Row><<<grid, threads, 0, stream>>>(q, k, v, out, work, seq, chunks);
    } else {
        if (policy == 0) {
            qk<Plan::Separate><<<grid, threads, 0, stream>>>(q, k, v, out, work, seq, chunks);
            if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
            pv<<<grid, threads, 0, stream>>>(v, work, seq, chunks);
        } else {
            qk<Plan::Chunk><<<grid, threads, 0, stream>>>(q, k, v, out, work, seq, chunks);
        }
        if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
        merge<<<batch * q_heads, 32, 0, stream>>>(work, out, chunks, size_t(batch) * q_heads * chunks);
    }
    return cudaGetLastError();
}


extern "C" int wf_fi_rope_chunk(const void* joined, const void* cosine, const void* sine,
                                void* keys, void* values, void* output, float* work,
                                int batch, int seq, cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || !work) return cudaErrorInvalidValue;
    const int chunks = 1 + (seq - 1) / positions;
    RotaryAppend rotary{static_cast<const BF*>(cosine), static_cast<const BF*>(sine),
                        static_cast<BF*>(keys), static_cast<BF*>(values)};
    qk<Plan::Chunk,true><<<dim3(kv_heads,chunks,batch), dim3(32,grouped_heads), 0, stream>>>(
        static_cast<const BF*>(joined), rotary.key_cache, rotary.value_cache,
        static_cast<BF*>(output), work, seq, chunks, rotary);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
    merge<<<batch * q_heads, 32, 0, stream>>>(work, static_cast<BF*>(output), chunks,
                                             size_t(batch) * q_heads * chunks);
    return cudaGetLastError();
}

extern "C" int wf_fi_shape(const BF* qkv,const BF* c,const BF* s,BF* k,BF* v,BF* out,float* work,
                           int batch,int seq,int shape,int fragments,cudaStream_t stream) {
    if(batch<1 || batch>8 || seq<1) return cudaErrorInvalidValue;
    switch(shape) {
#define WF_SHAPE(id,x,y,z,t,split) case id: return launch_shape<x,y,z,t,split>(qkv,c,s,k,v,out,work,batch,seq,fragments!=0,stream);
#include "flashinfer_shapes.def"
#undef WF_SHAPE
    default: return cudaErrorInvalidValue;
    }
}
