#pragma once
#include <cuda_runtime.h>

namespace wf_cluster {
// Inspect the actual kernel and launch geometry on the bound device before graph capture.
inline int inspect(const void* fn, dim3 grid, dim3 block, int ranks, int* maximum, int* active, bool along_x=false, size_t dynamic_bytes=0) {
    if (ranks > 8) {
        auto rc = cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (rc != cudaSuccess) return rc;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = dynamic_bytes;
    auto rc = cudaOccupancyMaxPotentialClusterSize(maximum, fn, &cfg);
    if (rc != cudaSuccess || *maximum < ranks) return rc;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {along_x ? unsigned(ranks) : 1u, along_x ? 1u : unsigned(ranks), 1u};
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaOccupancyMaxActiveClusters(active, fn, &cfg);
}

inline int launch(const void* fn, void** args, dim3 grid, dim3 block, int ranks,
                  bool pdl, cudaStream_t stream, bool along_x=false) {
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {along_x ? unsigned(ranks) : 1u, along_x ? 1u : unsigned(ranks), 1u};
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.attrs = attrs;
    cfg.numAttrs = pdl ? 2 : 1;
    cfg.stream = stream;
    return cudaLaunchKernelExC(&cfg,fn,args);
}
}
