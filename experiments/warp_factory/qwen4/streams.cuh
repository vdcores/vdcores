extern "C" int HOST(int blocks, int threads, int cooperative, int acquire, int reserve,
                    void **params, cudaStream_t stream, int *info) {
    const void *fn = (const void*)ENTRY;
    if (info) {
        cudaFuncAttributes attr{};
        if (reserve) {
            auto rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, reserve);
            if (rc != cudaSuccess) return rc;
        }
        auto rc = cudaFuncGetAttributes(&attr, fn);
        if (rc != cudaSuccess) return rc;
        info[0] = attr.numRegs;
        info[1] = attr.sharedSizeBytes + reserve;
        info[2] = attr.localSizeBytes;
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(info+3, fn, threads, reserve);
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim=dim3(blocks);
    cfg.blockDim=dim3(threads);
    cfg.dynamicSmemBytes=reserve;
    cfg.stream=stream;
    cudaLaunchAttribute attrs[2]{};
    if(cooperative){
        attrs[cfg.numAttrs].id=cudaLaunchAttributeCooperative;
        attrs[cfg.numAttrs++].val.cooperative=1;
    }
    if(acquire){
        attrs[cfg.numAttrs].id=cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[cfg.numAttrs++].val.programmaticStreamSerializationAllowed=1;
    }
    cfg.attrs=attrs;
    return cudaLaunchKernelExC(&cfg,fn,params);
}
