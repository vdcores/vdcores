// A cache movement is independent of the real consumer. It never completes
// a dependence or changes the PDL wait, even when no SM issues the hint.
template <int Route, int First, int Count, int Bytes, int Limit, bool Reverse, int Blocks>
D void move_stripes(Args a) {
    bool issue = Count == 1 ? tid == 32 * First : (!lane && warp >= First && warp < First + Count);
    if (issue) {
        if constexpr (Route) {
            unsigned sm;
            asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
            if ((sm & 1) != Route - 1)
                return;
        }
        int stride = Blocks ? Blocks : gridDim.x;
        int block = Reverse ? stride - 1 - blockIdx.x : blockIdx.x;
        int index = block + stride * (Count == 1 ? 0 : warp - First);
        for (; index < Limit / Bytes; index += Count * stride)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;"
                         :: "l"(a.get<char>(11) + index * Bytes), "n"(Bytes) : "memory");
    }
}
