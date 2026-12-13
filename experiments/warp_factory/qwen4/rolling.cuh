    constexpr int Step = 32 / Width;
    int base = Interleave ? idx / 32 * Rows * Step + lane / Width : idx / Width * Rows;
    const int stride = gridDim.x * nt / Width * Rows;
    constexpr int WidthStep = Interleave ? Step : 1;
    // A lane can have both the FP32 keys for this trip and the BF16 keys
    // for its next independent trip. Tail slots repeat a valid row.
    using Record = Band<W>;
    Record pending[Rows][4];
    auto fetch = [&](int next) {
#pragma unroll
        for (int t = 0; t < Rows; ++t) {
            int id = next + WidthStep * t;
            if (id >= total)
                id = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                auto ptr = reinterpret_cast<const Record *>(cache + id * 128 + j * 32 + pos);
                pending[t][j] = Read & 1 ? __ldcs(ptr) : *ptr;
            }
        }
    };
    if constexpr (Advance)
        fetch(base);
    for (; base < total; base += stride) {
        if constexpr (!Advance)
            fetch(base);
        float key[Rows][4][W];
#pragma unroll
        for (int t = 0; t < Rows; t++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
#pragma unroll
                for (int h = 0; h < W; h++)
                    key[t][j][h] = float(reinterpret_cast<B *>(&pending[t][j])[h]);
            }
        }
        if constexpr (Advance)
            if (base + stride < total)
                fetch(base + stride);
