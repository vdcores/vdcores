extern "C" int issue(const void *fn, int blocks, int threads, int cooperative, int pdl, void **params,
                     cudaStream_t stream, int *res) {
    if (res) {
        cudaFuncAttributes info{};
        auto rc = cudaFuncGetAttributes(&info, fn);
        if (rc != cudaSuccess)
            return rc;
        res[0] = info.numRegs;
        res[1] = info.sharedSizeBytes;
        res[2] = info.localSizeBytes;
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(res + 3, fn, threads, 0);
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(blocks);
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2]{};
    if (cooperative) {
        attrs[cfg.numAttrs].id = cudaLaunchAttributeCooperative;
        attrs[cfg.numAttrs++].val.cooperative = 1;
    }
    if (pdl) {
        attrs[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[cfg.numAttrs++].val.programmaticStreamSerializationAllowed = 1;
    }
    cfg.attrs = attrs;
    return cudaLaunchKernelExC(&cfg, fn, params);
}
