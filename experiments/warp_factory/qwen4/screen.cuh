// The three-bit stream trades a smaller read for a larger number of
// uncertain rows. Make the choice once for the whole projection. The norm
// is a cost signal only. Both paths must prove their own upper bounds.
template <int Mode, int Limit, bool Signal> D void select(Args a) {
    if constexpr (Signal)
        cudaTriggerProgrammaticLaunchCompletion();
    if constexpr (Limit > 0) {
        uint4 x = load(a.get(1) + tid * 8);
        float r = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float v = float(reinterpret_cast<B *>(&x)[i]);
            r = fmaf(v, v, r);
        }
        // Give every warp the same branch even at the cutoff.
        __shared__ int choose;
        float norm = greedy::fold<0>(r);
        if (!tid)
            a.get<int>(5)[3072] = choose = norm <= float(Limit * Limit);
        __syncthreads();
        if (!choose) {
            greedy::prep<2, false>(a);
            return;
        }
    }
    prep<Mode, false>(a);
}

template <int Mode, bool Dynamic, int Read, int Rows, bool Wait> D void project(Args a) {
    if constexpr (Dynamic) {
        if constexpr (Wait)
            cudaGridDependencySynchronize();
        if (!a.get<int>(5)[3072]) {
            greedy::scores<4, 2, Read, Rows, false>(a);
            return;
        }
    }
    a.p[3] = a.p[10];
    a.p[4] = a.p[11];
    scores<3, Mode, Read, Rows, Wait && !Dynamic>(a);
}
