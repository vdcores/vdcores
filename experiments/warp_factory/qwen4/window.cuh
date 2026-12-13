// Factor a common, immutable register packet out of parallel dot products.
// Each output reduces in the original FP32 tree with a private accumulator.
template <int Cols, int Split, int T> D void project_run(Window w) {
    constexpr int chunks = Cols / 256;
    int row = (int(blockIdx.x / T) * nt / 32 + warp) / Split;
    int first = blockIdx.x % T;
    Args a = w.values[first];
    start(a);
    uint4 payload[chunks];
    int k = warp % Split;
#pragma unroll
    for (int j = 0; j < chunks; j++)
        if (row < a.n)
            payload[j] = load(a.get(0) + (row * Split + k) * Cols + 256 * j + 8 * lane);
    wait_in(a);
    if (row >= a.n)
        return;
    __shared__ float partial[WINDOW / T][32];
    float values[WINDOW / T] = {};
#pragma unroll
    for (int j = 0; j < chunks; j++) {
#pragma unroll
        for (int b = 0; b < WINDOW / T; b++) {
            Args x = w.values[b * T + first];
            values[b] += dot8(payload[j], load(x.get(1) + k * Cols + 256 * j + 8 * lane));
        }
    }
#pragma unroll
    for (int b = 0; b < WINDOW / T; b++) {
        float v = sum(values[b]);
        if (!lane) {
            if constexpr (Split == 1)
                store_row<Cols>(w.values[b * T + first], row, v);
            else
                partial[b][warp] = v;
        }
    }
    if constexpr (Split > 1) {
        __syncthreads();
        if (!k && !lane) {
#pragma unroll
            for (int b = 0; b < WINDOW / T; b++) {
                float v = 0;
#pragma unroll
                for (int j = 0; j < Split; ++j)
                    v += partial[b][warp + j];
                store_row<Cols * Split>(w.values[b * T + first], row, v);
            }
        }
    }
}

// A shared immutable packet can feed several independent four-stream joins.
// Keep the reduction over residual streams in its original order.
template <int T> D void mix_run(const Window &w) {
    int first = blockIdx.x % T;
    int i = (int(blockIdx.x / T) * (nt / 32) + warp) / 4;
    int row = i + (warp % 4) * 2048;
    Args a = w.values[first];
    start(a);
    uint4 packet = load(a.get(0) + row * 256 + lane * 8);
    wait_in(a);
    __shared__ float partial[WINDOW / T][32];
#pragma unroll
    for (int j = 0; j < WINDOW / T; ++j) {
        Args x = w.values[first + T * j];
        float r = sum(dot8(packet, load(x.get(1) + lane * 8)));
        if (!lane)
            partial[j][warp] = b(float(x.get(2)[row]) * b(sig(b(r))));
    }
    __syncthreads();
    if (!lane && !(warp % 4)) {
#pragma unroll
        for (int j = 0; j < WINDOW / T; ++j) {
            float s = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                s += partial[j][warp + k];
            w.values[first + T * j].get(3)[i] = B(s * .25f);
        }
    }
}

// Replace a loop-carried copy with the last writer of this ring slot.
// Each CTA now owns one position. Expose a full record for arbitrary rollback.
D void history_run(const Window &w) {
    int j = blockIdx.x % WINDOW;
    int h = blockIdx.x / WINDOW * (nt / 32) + warp;
    Args a = w.values[j];
    start(a);
    if (h == 64) {
        int i = lane;
        float x = float(a.get(0)[12288 + i]) + float(a.get(7)[i]);
        float sp = x > 20 ? x : log1pf(__expf(x));
        a.get<float>(5)[i] = __expf(-__expf(float(a.get(6)[i])) * sp);
        a.get<float>(5)[32 + i] = b(sig(float(a.get(0)[12320 + i])));
    }
    if (h >= 64)
        return;
    const B *sources[4];
    int p = *a.get<int>(3);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int prev = j + k - 3;
        sources[k] = prev < 0 ? w.values[0].get(2) + ((p + k + 1) & 3) * 8192
                              : w.values[prev].get(0);
    }
    int base = h * 128 + lane * 4;
    float y[4], r = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        int i = base + l;
        float t = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            B x = sources[k][i];
            a.get(10)[((p + k + 1) & 3) * 8192 + i] = x;
            t += float(x) * float(a.get(1)[4 * i + k]);
        }
        y[l] = b(silu(b(t)));
        r += sq(y[l]);
    }
    float scale = h < 32 ? rsqrtf(sum(r) + 1e-6f) * (h < 16 ? 0.08838834765f : 1.f) : 1.f;
#pragma unroll
    for (int l = 0; l < 4; ++l)
        a.get<float>(4)[base + l] = y[l] * scale;
}
