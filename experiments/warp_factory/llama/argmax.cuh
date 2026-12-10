// Both reductions use the PyTorch first-index rule for equal values and NaNs.
__device__ __forceinline__ unsigned bf16_order(unsigned raw) {
    if ((raw & 0x7fff) > 0x7f80) return 0xffff;
    if ((raw & 0x7fff) == 0) raw = 0;
    return raw ^ ((raw & 0x8000) ? 0xffff : 0x8000);
}

__global__ void argmax_tiles(const BF *logits, unsigned long long *partials, int width, int chunk) {
    int start = blockIdx.x * chunk;
    const BF *row = logits + size_t(blockIdx.y) * width;
    unsigned best = 0;
    for (int local = threadIdx.x; local < chunk && start + local < width; local += blockDim.x) {
        unsigned order = bf16_order(__bfloat16_as_ushort(row[start + local]));
        best = max(best, (order << 16) | (0xffffu - local));
    }
    unsigned warp_max = __reduce_max_sync(0xffffffff, best);
    __shared__ unsigned maxima[8];
    if ((threadIdx.x & 31) == 0) maxima[threadIdx.x / 32] = warp_max;
    __syncthreads();
    if (threadIdx.x < 32) {
        best = __reduce_max_sync(0xffffffff, threadIdx.x < 8 ? maxima[threadIdx.x] : 0);
        if (threadIdx.x == 0) {
            unsigned idx = start + (0xffffu - (best & 0xffff));
            partials[blockIdx.y * gridDim.x + blockIdx.x] =
                (static_cast<unsigned long long>(best >> 16) << 32) | (0xffffffffu - idx);
        }
    }
}
