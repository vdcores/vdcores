// nvcc -O3 -std=c++17 -arch=sm_90 composition.cu -o composition
// ./composition [tiles [rounds [graph_replays]]]  (one decode tile per warp)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <numeric>
#include <queue>
#include <random>
#include <string_view>
#include <vector>

#define CU(expr)                                                                                   \
    do {                                                                                           \
        cudaError_t status = (expr);                                                               \
        if (status != cudaSuccess) {                                                               \
            std::fprintf(stderr, "line %d: %s: %s\n", __LINE__, #expr,                             \
                         cudaGetErrorString(status));                                              \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

enum class Job { DenseBias, DenseSilu, Attention, NormRope };
enum class Plan {
    Registers,
    Flat,
    Balanced,
    Shared,
    Pipeline,
    Queue,
    ChunkQueue,
    Graph,
    Event,
    Pdl
};
constexpr int K = 64;
constexpr int warp = 32;
constexpr unsigned full = 0xffffffff;
constexpr int cta = 128;

struct Data {
    float *weights, *x, *side, *values, *temporary, *out;
    int *next, *depth, *offsets, *order;
    int tiles;
};

__device__ inline int lane_id() { return threadIdx.x % warp; }

__device__ inline float sum_warp(float v) {
    for (int i = warp / 2; i; i /= 2)
        v += __shfl_xor_sync(full, v, i);
    return v;
}

// All lowerings call these same two tile bodies. Inputs/outputs are lane
// registers. The lowering chooses how to transport the 32 intermediate values.
template <Job op> __device__ __forceinline__ float produce(Data d, int tile) {
    int lane = lane_id();
    if constexpr (op == Job::NormRope) {
        float x = d.weights[tile * warp + lane];
        return x * rsqrtf(sum_warp(x * x) / warp + 1e-5f) * d.x[lane];
    } else {
        float v = 0;
        auto w = d.weights + tile * warp * K + lane;
        for (int k = 0; k < d.depth[tile]; ++k)
            v = fmaf(w[k * warp], d.x[k], v);
        if constexpr (op == Job::Attention)
            v *= rsqrtf(float(d.depth[tile]));
        return v;
    }
}

template <Job op> __device__ __forceinline__ float consume(Data d, int tile, float v, float side) {
    if constexpr (op == Job::DenseBias)
        return v + side;
    if constexpr (op == Job::DenseSilu)
        return (v / (1.0f + expf(-v))) * side;
    if constexpr (op == Job::NormRope) {
        float sibling = __shfl_xor_sync(full, v, 1);
        return v * cosf(side) + ((lane_id() & 1) ? sibling : -sibling) * sinf(side);
    }
    if constexpr (op == Job::Attention) {
        float max_v = v;
        for (int i = warp / 2; i; i /= 2)
            max_v = fmaxf(max_v, __shfl_xor_sync(full, max_v, i));
        float p = expf(v - max_v);
        p /= sum_warp(p);
        float out = 0;
        for (int j = 0; j < warp; ++j)
            out =
                fmaf(__shfl_sync(full, p, j), d.values[(tile * warp + j) * warp + lane_id()], out);
        return out;
    }
}

template <Job op> __device__ __forceinline__ float prologue(Data d, int tile) {
    if constexpr (op == Job::Attention)
        return 0;
    int lane = lane_id();
    if constexpr (op == Job::NormRope)
        lane &= ~1;
    return d.side[tile * warp + lane];
}

template <Job op> __device__ inline void run_tile(Data d, int tile) {
    float side = prologue<op>(d, tile);
    float v = produce<op>(d, tile);
    d.out[tile * warp + lane_id()] = consume<op>(d, tile, v, side);
}

template <Job op, int claim> __global__ void fused(Data d) {
    if constexpr (claim == 0) {
        int first = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
        for (int t = first; t < d.tiles; t += gridDim.x * blockDim.x / warp)
            run_tile<op>(d, t);
    } else {
        while (true) {
            int first = lane_id() == 0 ? atomicAdd(d.next, claim) : 0;
            first = __shfl_sync(full, first, 0);
            if (first >= d.tiles)
                break;
            for (int t = first; t < first + claim && t < d.tiles; ++t)
                run_tile<op>(d, t);
        }
    }
}

// Offline longest-processing-time assignment. offsets/order remain constant
// across graph replays. The timed kernel includes all indirect address reads.
template <Job op> __global__ void assigned(Data d) {
    int worker = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    for (int i = d.offsets[worker]; i < d.offsets[worker + 1]; ++i)
        run_tile<op>(d, d.order[i]);
}

// Half the warps produce, half consume. A fixed slot is assigned to each pair.
// Two CTA barriers protect publication and reuse even when the last tile is partial.
template <Job op> __global__ void fixed_smem(Data d) {
    __shared__ float mailbox[cta / 2];
    int rank = threadIdx.x % (cta / 2);
    for (int group = blockIdx.x * (cta / (2 * warp)); group < d.tiles;
         group += gridDim.x * (cta / (2 * warp))) {
        int tile = group + rank / warp;
        if (threadIdx.x < cta / 2 && tile < d.tiles)
            mailbox[rank] = produce<op>(d, tile);
        __syncthreads();
        if (threadIdx.x >= cta / 2 && tile < d.tiles) {
            d.out[tile * warp + lane_id()] =
                consume<op>(d, tile, mailbox[rank], prologue<op>(d, tile));
        }
        __syncthreads();
    }
}

// In steady state producer warps write stage i while consumer warps read i-1.
// One CTA rendezvous per stage publishes the new slot and retires the old one.
template <Job op> __global__ void pipelined_smem(Data d) {
    __shared__ float mailbox[2][cta / 2];
    constexpr int pairs = cta / (2 * warp);
    int rank = threadIdx.x % (cta / 2);
    int begin = blockIdx.x * pairs;
    if (begin >= d.tiles)
        return;
    int stride = gridDim.x * pairs;
    int iterations = (d.tiles - begin + stride - 1) / stride;
    for (int i = 0; i <= iterations; ++i) {
        if (threadIdx.x < cta / 2) {
            int tile = begin + i * stride + rank / warp;
            if (tile < d.tiles)
                mailbox[i & 1][rank] = produce<op>(d, tile);
        } else if (i > 0) {
            int tile = begin + (i - 1) * stride + rank / warp;
            if (tile < d.tiles)
                d.out[tile * warp + lane_id()] =
                    consume<op>(d, tile, mailbox[(i - 1) & 1][rank], prologue<op>(d, tile));
        }
        __syncthreads();
    }
}

template <Job op, bool early> __global__ void producer(Data d) {
    if constexpr (early)
        cudaTriggerProgrammaticLaunchCompletion();
    int tile = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (tile < d.tiles)
        d.temporary[tile * warp + lane_id()] = produce<op>(d, tile);
}

template <Job op, bool early> __global__ void consumer(Data d) {
    int tile = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (tile >= d.tiles)
        return;
    float side = prologue<op>(d, tile);
    if constexpr (early)
        cudaGridDependencySynchronize();
    d.out[tile * warp + lane_id()] =
        consume<op>(d, tile, d.temporary[tile * warp + lane_id()], side);
}

const char *plan_name(Plan p) {
    constexpr const char *names[] = {
        "registers", "registers_grid", "offline_balanced", "fixed_smem", "pipe_smem", "queue_1",
        "queue_8",   "graph",          "event_graph",      "pdl_graph"};
    return names[int(p)];
}

template <Job op>
cudaGraphExec_t make_graph(Plan plan, Data d, int sms, cudaStream_t a, cudaStream_t b,
                           cudaEvent_t ready, cudaEvent_t done) {
    constexpr int consumer_cta = 64;
    const unsigned producer_grid = (d.tiles + cta / warp - 1) / (cta / warp);
    const unsigned consumer_grid = (d.tiles + consumer_cta / warp - 1) / (consumer_cta / warp);
    cudaGraph_t graph;
    CU(cudaStreamBeginCapture(a, cudaStreamCaptureModeGlobal));
    if (plan == Plan::Registers)
        fused<op, 0><<<sms, cta, 0, a>>>(d);
    if (plan == Plan::Flat)
        fused<op, 0><<<producer_grid, cta, 0, a>>>(d);
    if (plan == Plan::Balanced)
        assigned<op><<<sms, cta, 0, a>>>(d);
    if (plan == Plan::Pipeline)
        pipelined_smem<op><<<sms, cta, 0, a>>>(d);
    if (plan == Plan::Shared)
        fixed_smem<op><<<sms, cta, 0, a>>>(d);
    if (plan == Plan::Queue || plan == Plan::ChunkQueue) {
        CU(cudaMemsetAsync(d.next, 0, sizeof(int), a));
        if (plan == Plan::Queue)
            fused<op, 1><<<sms, cta, 0, a>>>(d);
        else
            fused<op, 8><<<sms, cta, 0, a>>>(d);
    }
    if (plan == Plan::Graph || plan == Plan::Event) {
        producer<op, false><<<producer_grid, cta, 0, a>>>(d);
        if (plan == Plan::Event) {
            CU(cudaEventRecord(ready, a));
            CU(cudaStreamWaitEvent(b, ready));
        }
        cudaStream_t consumer_stream = plan == Plan::Event ? b : a;
        consumer<op, false><<<consumer_grid, consumer_cta, 0, consumer_stream>>>(d);
        if (plan == Plan::Event) {
            CU(cudaEventRecord(done, b));
            CU(cudaStreamWaitEvent(a, done));
        }
    }
    if (plan == Plan::Pdl) {
        producer<op, true><<<producer_grid, cta, 0, a>>>(d);
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attribute.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(consumer_grid);
        config.blockDim = dim3(consumer_cta);
        config.stream = a;
        config.attrs = &attribute;
        config.numAttrs = 1;
        CU(cudaLaunchKernelEx(&config, consumer<op, true>, d));
    }
    CU(cudaGetLastError());
    CU(cudaStreamEndCapture(a, &graph));
    if (plan == Plan::Pdl) {
        size_t n = 0;
        CU(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &n));
        if (n != 1) {
            std::fprintf(stderr, "expected one PDL graph edge\n");
            std::exit(1);
        }
        cudaGraphEdgeData edge{};
        cudaGraphNode_t from, to;
        CU(cudaGraphGetEdges(graph, &from, &to, &edge, &n));
        if (edge.type != cudaGraphDependencyTypeProgrammatic ||
            edge.from_port != cudaGraphKernelNodePortProgrammatic) {
            std::fprintf(stderr, "driver did not capture requested PDL edge\n");
            std::exit(1);
        }
    }
    cudaGraphExec_t exec;
    CU(cudaGraphInstantiate(&exec, graph, 0));
    CU(cudaGraphDestroy(graph));
    return exec;
}

template <typename T> T *alloc(size_t n) {
    T *ptr;
    CU(cudaMalloc(&ptr, n * sizeof(T)));
    return ptr;
}

template <typename T> T *upload(const std::vector<T> &host) {
    T *ptr = alloc<T>(host.size());
    CU(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

struct Inputs {
    std::vector<float> weights, x, side, values;
    std::vector<int> depth;
};

// Predict arithmetic cost from K. Uniform weights give deterministic stripes.
void balance(Data d, const std::vector<int> &depth, int workers) {
    using Load = std::pair<int, int>;
    std::priority_queue<Load, std::vector<Load>, std::greater<Load>> available;
    std::vector<std::vector<int>> assignments(workers);
    std::vector<int> ids(depth.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return depth[a] > depth[b]; });
    for (int w = 0; w < workers; ++w)
        available.emplace(0, w);
    for (int t : ids) {
        auto [used, worker] = available.top();
        available.pop();
        assignments[worker].push_back(t);
        available.emplace(used + depth[t], worker);
    }
    std::vector<int> offsets = {0}, order;
    for (const auto &list : assignments) {
        order.insert(order.end(), list.begin(), list.end());
        offsets.push_back(static_cast<int>(order.size()));
    }
    CU(cudaMemcpy(d.offsets, offsets.data(), offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d.order, order.data(), order.size() * sizeof(int), cudaMemcpyHostToDevice));
}

template <Job op> std::vector<float> reference(const Inputs &h) {
    std::vector<float> result(h.depth.size() * warp);
    for (size_t t = 0; t < h.depth.size(); ++t) {
        std::array<double, warp> v{};
        if constexpr (op == Job::NormRope) {
            double sq = 0;
            for (int l = 0; l < warp; ++l) {
                double x = h.weights[t * warp + l];
                sq += x * x;
            }
            for (int l = 0; l < warp; ++l)
                v[l] = h.weights[t * warp + l] * h.x[l] / std::sqrt(sq / warp + 1e-5);
        } else {
            for (int l = 0; l < warp; ++l) {
                for (int k = 0; k < h.depth[t]; ++k)
                    v[l] += double(h.weights[(t * K + k) * warp + l]) * h.x[k];
                if constexpr (op == Job::Attention)
                    v[l] /= std::sqrt(double(h.depth[t]));
            }
        }
        if constexpr (op == Job::Attention) {
            double max_v = *std::max_element(v.begin(), v.end()), sum = 0;
            for (double &score : v) {
                score = std::exp(score - max_v);
                sum += score;
            }
            for (int l = 0; l < warp; ++l) {
                double out = 0;
                for (int j = 0; j < warp; ++j)
                    out += v[j] / sum * h.values[(t * warp + j) * warp + l];
                result[t * warp + l] = out;
            }
        } else {
            for (int l = 0; l < warp; ++l) {
                double side = h.side[t * warp + l];
                if constexpr (op == Job::DenseBias)
                    result[t * warp + l] = v[l] + side;
                if constexpr (op == Job::DenseSilu)
                    result[t * warp + l] = v[l] / (1 + std::exp(-v[l])) * side;
                if constexpr (op == Job::NormRope) {
                    double angle = h.side[t * warp + (l & ~1)];
                    result[t * warp + l] =
                        v[l] * std::cos(angle) + ((l & 1) ? 1 : -1) * v[l ^ 1] * std::sin(angle);
                }
            }
        }
    }
    return result;
}

template <Job op>
void sweep(const char *job, const char *distribution, Data d, const Inputs &h, int sms, int rounds,
           int replays, bool pdl) {
    auto expected = reference<op>(h);
    std::vector<float> actual(expected.size());
    std::vector<Plan> plans = {Plan::Registers,  Plan::Flat,     Plan::Balanced,
                               Plan::Shared,     Plan::Pipeline, Plan::Queue,
                               Plan::ChunkQueue, Plan::Graph,    Plan::Event};
    if (pdl)
        plans.push_back(Plan::Pdl);
    std::vector<cudaGraphExec_t> graphs;
    cudaStream_t a, b;
    CU(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
    CU(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
    cudaEvent_t start, stop, ready, done;
    CU(cudaEventCreate(&start));
    CU(cudaEventCreate(&stop));
    CU(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    CU(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    for (auto p : plans) {
        auto graph = make_graph<op>(p, d, sms, a, b, ready, done);
        graphs.push_back(graph);
        CU(cudaMemsetAsync(d.temporary, 0xff, actual.size() * sizeof(float), a));
        CU(cudaMemsetAsync(d.out, 0xff, actual.size() * sizeof(float), a));
        CU(cudaGraphLaunch(graph, a));
        CU(cudaStreamSynchronize(a));
        CU(cudaMemcpy(actual.data(), d.out, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t j = 0; j < expected.size(); ++j) {
            if (!(std::abs(actual[j] - expected[j]) <= 1e-5f * (1 + std::abs(expected[j])))) {
                std::fprintf(stderr, "%s/%s/%s index %zu got %g expected %g\n", job, distribution,
                             plan_name(p), j, actual[j], expected[j]);
                std::exit(2);
            }
        }
        for (int i = 0; i < 5; ++i)
            CU(cudaGraphLaunch(graph, a));
        CU(cudaStreamSynchronize(a));
    }
    // Interleave modes to limit temperature/clock and fixed-order bias.
    std::vector<unsigned> order(plans.size());
    for (unsigned i = 0; i < plans.size(); ++i)
        order[i] = i;
    std::mt19937 rng(1979);
    for (int r = 0; r < rounds; ++r) {
        std::shuffle(order.begin(), order.end(), rng);
        for (unsigned i : order) {
            CU(cudaEventRecord(start, a));
            for (int j = 0; j < replays; ++j)
                CU(cudaGraphLaunch(graphs[i], a));
            CU(cudaEventRecord(stop, a));
            CU(cudaEventSynchronize(stop));
            float ms;
            CU(cudaEventElapsedTime(&ms, start, stop));
            std::printf("%s,%s,%s,%d,%d,%d,%.4f\n", job, distribution, plan_name(plans[i]), d.tiles,
                        r, replays, ms * 1000 / replays);
        }
    }
    std::fflush(stdout);
    for (auto graph : graphs)
        CU(cudaGraphExecDestroy(graph));
    CU(cudaEventDestroy(ready));
    CU(cudaEventDestroy(done));
    CU(cudaEventDestroy(start));
    CU(cudaEventDestroy(stop));
    CU(cudaStreamDestroy(a));
    CU(cudaStreamDestroy(b));
}

int main(int argc, char **argv) {
    int tiles = argc > 1 ? std::atoi(argv[1]) : 4099, rounds = argc > 2 ? std::atoi(argv[2]) : 7,
        replays = argc > 3 ? std::atoi(argv[3]) : 30;
    if (argc > 4 || tiles < 1 || tiles > 131072 || rounds < 1 || replays < 1) {
        std::fprintf(stderr, "usage: %s [tiles 1..131072 [rounds [replays]]]\n", argv[0]);
        return 1;
    }
    cudaDeviceProp props;
    CU(cudaGetDeviceProperties(&props, 0));
    std::fprintf(stderr, "%s sm_%d%d SMs=%d tiles=%d rounds=%d replays=%d\n", props.name,
                 props.major, props.minor, props.multiProcessorCount, tiles, rounds, replays);
    std::mt19937 rng(812);
    std::uniform_real_distribution<float> gen(-1, 1);
    Inputs h;
    h.weights.resize(size_t(tiles) * warp * K);
    h.x.resize(K);
    h.side.resize(size_t(tiles) * warp);
    h.values.resize(size_t(tiles) * warp * warp);
    h.depth.resize(tiles, K);
    for (auto vec : {&h.weights, &h.x, &h.side, &h.values})
        for (auto &x : *vec)
            x = gen(rng);
    Data d{upload(h.weights),
           upload(h.x),
           upload(h.side),
           upload(h.values),
           alloc<float>(h.side.size()),
           alloc<float>(h.side.size()),
           alloc<int>(1),
           upload(h.depth),
           alloc<int>(props.multiProcessorCount * cta / warp + 1),
           alloc<int>(tiles),
           tiles};
    std::puts("job,distribution,plan,tiles,round,graph_replays,us");
    for (std::string_view name : {"uniform", "skew", "shuffled"}) {
        int workers = props.multiProcessorCount * cta / warp;
        if (name == "skew")
            for (int t = 0; t < tiles; ++t)
                h.depth[t] = t % workers < std::max(1, workers / 8) ? K : K / 8;
        if (name == "shuffled")
            std::shuffle(h.depth.begin(), h.depth.end(), rng);
        CU(cudaMemcpy(d.depth, h.depth.data(), tiles * sizeof(int), cudaMemcpyHostToDevice));
        balance(d, h.depth, workers);
        bool pdl = props.major >= 9;
        sweep<Job::DenseBias>("dense_bias", name.data(), d, h, props.multiProcessorCount, rounds,
                              replays, pdl);
        sweep<Job::DenseSilu>("dense_silu", name.data(), d, h, props.multiProcessorCount, rounds,
                              replays, pdl);
        sweep<Job::Attention>("attention", name.data(), d, h, props.multiProcessorCount, rounds,
                              replays, pdl);
        if (name == "uniform")
            sweep<Job::NormRope>("norm_rope", name.data(), d, h, props.multiProcessorCount, rounds,
                                 replays, pdl);
    }
    CU(cudaFree(d.weights));
    CU(cudaFree(d.x));
    CU(cudaFree(d.side));
    CU(cudaFree(d.values));
    CU(cudaFree(d.temporary));
    CU(cudaFree(d.out));
    CU(cudaFree(d.next));
    CU(cudaFree(d.depth));
    CU(cudaFree(d.offsets));
    CU(cudaFree(d.order));
}
