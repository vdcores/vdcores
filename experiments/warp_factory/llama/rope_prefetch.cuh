// SM90 optional lowering. Every rotary CTA performs its original token append,
// and one elected lane issues disjoint L2 bulk-prefetch hints for the upcoming
// output projection. CUDA guarantees 16-byte-aligned starts and lengths here.
namespace {
struct RotaryPrefetchRanges {
    const char* base[6];
    uint32_t bytes[6];
};

__global__ void rotary_with_prefetch(const BF* joined, const BF* cosine, const BF* sine,
                                     BF* q, BF* keys, BF* values, int seq,
                                     const RotaryPrefetchRanges ranges) {
    rotate_head(joined, cosine, sine, q, keys, values, seq, blockIdx.y, blockIdx.x, threadIdx.x);
    if (threadIdx.x != 0) return;
    const uint32_t rank = blockIdx.x + gridDim.x * blockIdx.y;
    const uint32_t ctas = gridDim.x * gridDim.y;
    constexpr uint32_t chunk = 16 * 1024;
#pragma unroll
    for (uint32_t i = 0; i < 6; ++i) {
        for (uint32_t offset = rank * chunk; offset < ranges.bytes[i]; offset += ctas * chunk) {
            uint32_t bytes = min(chunk, ranges.bytes[i] - offset);
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                         :: "l"(ranges.base[i] + offset), "r"(bytes) : "memory");
        }
    }
}
} // namespace

extern "C" int wf_rope_prefetch(const void* joined, const void* cosine, const void* sine,
                                void* q, void* keys, void* values, int batch, int seq,
                                const void* raw_ranges, cudaStream_t stream) {
    rotary_with_prefetch<<<dim3(QH+2*KV,batch),D,0,stream>>>(
        static_cast<const BF*>(joined),static_cast<const BF*>(cosine),static_cast<const BF*>(sine),
        static_cast<BF*>(q),static_cast<BF*>(keys),static_cast<BF*>(values),seq,*static_cast<const RotaryPrefetchRanges*>(raw_ranges));
    return cudaGetLastError();
}
