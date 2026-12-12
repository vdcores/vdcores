#pragma once
#include <cuda_runtime.h>
#include <cstdint>

extern "C" int build_decode_block(cudaGraph_t step, int width, cudaGraphExec_t* output) {
    cudaGraph_t graph;
    cudaError_t rc = cudaGraphCreate(&graph, 0);
    if (rc != cudaSuccess) return rc;
    cudaGraphNode_t previous = nullptr;
    for (int i = 0; i < width && rc == cudaSuccess; ++i) {
        cudaGraphNode_t node;
        rc = cudaGraphAddChildGraphNode(&node, graph, i ? &previous : nullptr, i ? 1 : 0, step);
        if (rc == cudaSuccess) previous = node;
    }
    if (rc == cudaSuccess) rc = cudaGraphInstantiate(output, graph, 0);
    cudaGraphDestroy(graph);
    return rc;
}

__global__ void continue_decode(cudaGraphConditionalHandle handle, const int* position,
                                const int64_t* token, const int* stop, int stop_count, int region_end) {
    bool more = *position < stop[0] && *position < region_end;
    if (*position != stop[1]) {  // A prompt token, unlike a sampled token, cannot end the request.
        for (int i = 0; i < stop_count; ++i) more &= *token != stop[i + 2];
    }
    cudaGraphSetConditional(handle, more);
}

// The cursor only grows during a request. Visit each region once, with a
// conditional loop per body. A skipped region or EOS never advances the cursor.
extern "C" int build_decode_loop(cudaGraph_t* steps, const int* ends, int count,
                                 const int* position, const int64_t* token,
                                 const int* stop, int stop_count, cudaGraphExec_t* output) {
    cudaGraph_t graph;
    cudaError_t rc = cudaGraphCreate(&graph, 0);
    if (rc != cudaSuccess) return rc;
    cudaGraphNode_t previous = nullptr;
    for (int i = 0; i < count && rc == cudaSuccess; ++i) {
        int region_end = ends[i];
        cudaGraphConditionalHandle condition;
        rc = cudaGraphConditionalHandleCreate(&condition, graph, 1, cudaGraphCondAssignDefault);
        cudaGraphNodeParams loop{};
        loop.type = cudaGraphNodeTypeConditional;
        loop.conditional.type = cudaGraphCondTypeWhile;
        loop.conditional.size = 1;
        cudaGraphNode_t seed_node, loop_node, step_node, check_node;
        void* args[] = {&condition, &position, &token, &stop, &stop_count, &region_end};
        cudaKernelNodeParams check{};
        check.func = reinterpret_cast<void*>(continue_decode);
        check.gridDim = check.blockDim = dim3(1);
        check.kernelParams = args;
        if (rc == cudaSuccess)
            rc = cudaGraphAddKernelNode(&seed_node, graph, i ? &previous : nullptr, i ? 1 : 0, &check);
        if (rc == cudaSuccess) {
            loop.conditional.handle = condition;
            rc = cudaGraphAddNode(&loop_node, graph, &seed_node, nullptr, 1, &loop);
        }
        if (rc == cudaSuccess) {
            cudaGraph_t body = loop.conditional.phGraph_out[0];
            rc = cudaGraphAddChildGraphNode(&step_node, body, nullptr, 0, steps[i]);
            if (rc == cudaSuccess)
                rc = cudaGraphAddKernelNode(&check_node, body, &step_node, 1, &check);
        }
        if (rc == cudaSuccess) previous = loop_node;
    }
    if (rc == cudaSuccess) rc = cudaGraphInstantiate(output, graph, 0);
    cudaGraphDestroy(graph);
    return rc;
}

extern "C" int release_decode_block(cudaGraphExec_t graph) {
    return cudaGraphExecDestroy(graph);
}

extern "C" int upload_decode_graph(cudaGraphExec_t graph, cudaStream_t stream) {
    return cudaGraphUpload(graph, stream);
}

extern "C" int launch_decode_steps(cudaGraphExec_t single, cudaGraphExec_t block, int width,
                                   cudaStream_t stream, int steps) {
    while (steps >= width) {
        cudaError_t rc = cudaGraphLaunch(block, stream);
        if (rc != cudaSuccess) return rc;
        steps -= width;
    }
    for (int i = 0; i < steps; ++i) {
        cudaError_t rc = cudaGraphLaunch(single, stream);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}
