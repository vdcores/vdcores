// Both measurements include every warp from kernel entry to kernel exit.
#include "dae/dae2.cuh"

extern "C" int measure_kernel(int blocks, int smem, const CInst *compute, const MInst *memory,
                              const CUtensorMap *maps, int *bars, uint64_t *profile,
                              cudaStream_t stream, float *milliseconds) {
    cudaEvent_t start{}, end{};
    auto err = cudaFuncSetAttribute(dae2, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (err == cudaSuccess) err = cudaEventCreate(&start);
    if (err == cudaSuccess) err = cudaEventCreate(&end);
    if (err == cudaSuccess) err = cudaEventRecord(start, stream);
    if (err == cudaSuccess) {
        dae2<<<blocks, numThreads, smem, stream>>>(compute, memory, maps, bars, profile);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaEventRecord(end, stream);
    if (err == cudaSuccess) err = cudaEventSynchronize(end);
    if (err == cudaSuccess) err = cudaEventElapsedTime(milliseconds, start, end);
    if (start) cudaEventDestroy(start);
    if (end) cudaEventDestroy(end);
    return err;
}
