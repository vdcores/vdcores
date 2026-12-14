// CUDA 13.0 CUPTI helper for profile_plan.py. Snapshot graph metadata on the
// host during capture, then collect concurrent-kernel activity on one replay.
#include <cupti.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
std::unordered_set<cudaGraphNode_t> before;
std::mutex lock;
std::unordered_map<uint64_t, std::string> labels;
FILE* output{};
size_t dropped{};
CUptiResult callback_error{CUPTI_SUCCESS};

void CUPTIAPI request(uint8_t** buffer, size_t* size, size_t* count) {
    *size = 1024 * 1024;
    *count = 0;
    *buffer = static_cast<uint8_t*>(std::malloc(*size));
}

void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t* buffer, size_t, size_t valid) {
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity* activity{};
    CUptiResult status;
    while ((status = cuptiActivityGetNextRecord(buffer, valid, &activity)) == CUPTI_SUCCESS) {
        if (!output || activity->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        auto* k = reinterpret_cast<CUpti_ActivityKernel10*>(activity);
        if (!k->graphNodeId) continue;
        auto found = labels.find(uint32_t(k->graphNodeId));
#ifdef WF_RESOURCE_TRACE
        std::fprintf(output, "%llu\t%llu\t%s\t%u\t%u\t%u\t%u\t%u\t%u\t%s\n",
                     (unsigned long long)k->start, (unsigned long long)k->end,
                     found == labels.end() ? "framework" : found->second.c_str(),
                     unsigned(k->gridX*k->gridY*k->gridZ), unsigned(k->blockX*k->blockY*k->blockZ),
                     unsigned(k->registersPerThread), unsigned(k->staticSharedMemory+k->dynamicSharedMemory),
                     unsigned(k->localMemoryPerThread), unsigned(k->clusterX*k->clusterY*k->clusterZ), k->name);
#else
        std::fprintf(output, "%llu\t%llu\t%u\t%llu\t%u\t%s\t%s\n",
                     (unsigned long long)k->start, (unsigned long long)k->end, k->graphId,
                     (unsigned long long)k->graphNodeId, k->streamId,
                     found == labels.end() ? "framework" : found->second.c_str(), k->name);
#endif
    }
    if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) callback_error = status;
    size_t missing{};
    status = cuptiActivityGetNumDroppedRecords(context, stream, &missing);
    if (status != CUPTI_SUCCESS) callback_error = status;
    dropped += missing;
    std::free(buffer);
}
} // namespace

extern "C" int attach() {
    return cuptiActivityRegisterCallbacks(request, complete);
}
// Snapshot the source graph on the host, without appending CUDA graph nodes.
// CUDA encodes the graph ID in the upper 32 bits and the per-graph node ID
// in the lower 32 bits. Instantiation preserves the latter, as in PyTorch's
// CUDAGraph.get_graph_data(). Only one graph is traced at a time.
extern "C" int snapshot(cudaStream_t stream, const char* name, bool start) {
    cudaStreamCaptureStatus status{};
    cudaGraph_t graph{};
    auto err = cudaStreamGetCaptureInfo(stream,&status,nullptr,&graph);
    if(err != cudaSuccess || status != cudaStreamCaptureStatusActive) return -3;
    size_t count=0;
    err=cudaGraphGetNodes(graph,nullptr,&count);
    if(err != cudaSuccess) return -3;
    std::vector<cudaGraphNode_t> nodes(count);
    if(count) err=cudaGraphGetNodes(graph,nodes.data(),&count);
    if(err != cudaSuccess) return -3;
    if(start) {
        before.clear();
        before.insert(nodes.begin(),nodes.end());
    } else {
        for(auto n:nodes) if(before.find(n)==before.end()) {
            uint64_t id{};
            auto rc=cuptiGetGraphNodeId(n,&id);
            if(rc!=CUPTI_SUCCESS) return rc;
            labels[uint32_t(id)]=name;
        }
    }
    return 0;
}
extern "C" void reset_labels() { labels.clear(); }
extern "C" int begin_trace(const char* path) {
    output = std::fopen(path, "w");
    if (!output) return -1;
    dropped = 0;
    return cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
}
extern "C" int end_trace() {
    auto rc = cuptiActivityFlushAll(0);
    auto end = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    std::fclose(output);
    output = nullptr;
    if (rc != CUPTI_SUCCESS) return rc;
    if (end != CUPTI_SUCCESS) return end;
    if (callback_error != CUPTI_SUCCESS) return callback_error;
    return dropped ? -2 : 0;
}
extern "C" const char* reason(int rc) {
    if (rc == -1) return "cannot open output path";
    if (rc == -3) return "CUDA graph snapshot failed";
    if (rc == -2) return "activity records dropped";
    const char* description{};
    cuptiGetResultString(static_cast<CUptiResult>(rc), &description);
    return description;
}

// A read-only HBM reference for the single-pass projection and KV byte models.
// Every coalesced 16-byte input contributes to a live checksum. The small
// output is reused across passes. Random input avoids compressible zero pages.
__global__ void read_stream(const uint4* data, unsigned* sums, size_t count) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    uint4 sum{};
    for (size_t i=idx; i<count; i+=stride) {
        uint4 v = __ldcg(data+i);
        sum.x ^= v.x; sum.y ^= v.y; sum.z ^= v.z; sum.w ^= v.w;
    }
    sums[idx] = (sum.x ^ sum.y) ^ (sum.z ^ sum.w);
}
extern "C" int reference_read(const void* in, void* out, size_t nbytes, int blocks, cudaStream_t s) {
    read_stream<<<blocks,256,0,s>>>(static_cast<const uint4*>(in),static_cast<unsigned*>(out),nbytes/16);
    return cudaGetLastError();
}
