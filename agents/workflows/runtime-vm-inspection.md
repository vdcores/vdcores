# Runtime VM Inspection Workflow

Use this when a task asks for VDCores runtime semantics rather than a feature change.

1. Start with the runtime shape:
   - [include/dae/context.cuh](/home1/11362/depctg/vdcores/include/dae/context.cuh)
   - [include/dae/dae2.cuh](/home1/11362/depctg/vdcores/include/dae/dae2.cuh)
2. Read the memory-side mechanics in this order:
   - [include/dae/virtualcore.cuh](/home1/11362/depctg/vdcores/include/dae/virtualcore.cuh)
   - [include/dae/queue.cuh](/home1/11362/depctg/vdcores/include/dae/queue.cuh)
   - [include/dae/allocator.cuh](/home1/11362/depctg/vdcores/include/dae/allocator.cuh)
   - [include/dae/pipeline/allocwarp.cuh](/home1/11362/depctg/vdcores/include/dae/pipeline/allocwarp.cuh)
   - [include/dae/pipeline/ldwarp.cuh](/home1/11362/depctg/vdcores/include/dae/pipeline/ldwarp.cuh)
   - [include/dae/pipeline/stwarp.cuh](/home1/11362/depctg/vdcores/include/dae/pipeline/stwarp.cuh)
3. Read compute dispatch next:
   - [include/dae/compute_dispatch.cuh](/home1/11362/depctg/vdcores/include/dae/compute_dispatch.cuh)
4. For each compute op you need, inspect the matching task header under:
   - [include/task/](/home1/11362/depctg/vdcores/include/task)
5. Cross-check the Python-side field packing:
   - [python/dae/instructions.py](/home1/11362/depctg/vdcores/python/dae/instructions.py)
   - [python/dae/launcher.py](/home1/11362/depctg/vdcores/python/dae/launcher.py)
6. Check the current build-selection layer before claiming an op is runnable:
   - [build/generated/dae/selected_compute_ops.inc](/home1/11362/depctg/vdcores/build/generated/dae/selected_compute_ops.inc)
   - [build/generated/dae/dynamic_compute_handlers.inc](/home1/11362/depctg/vdcores/build/generated/dae/dynamic_compute_handlers.inc)
7. Persist the results in `agents/knowledge/runtime/`:
   - one VM-model note for stable runtime structure
   - one operator-semantics note for opcode-by-opcode behavior
   - update [agents/knowledge/runtime/README.md](/home1/11362/depctg/vdcores/agents/knowledge/runtime/README.md) if the load order changes

## Questions To Answer Explicitly

- How many normal slots, special slots, queues, and warps exist?
- What is the exact meaning of each queue payload?
- How are normal slots allocated and returned?
- What do `gpr[0]` and `gpr[1]` do?
- How do `REPEAT`, `JUMP`, `LOOP`, and `GROUP` interact?
- Which operators are source-defined versus actually selected in the current build?


## Checking resident execution

Build the UMA opcode selection with `make pyext DAE_COMPUTE_OPS_FILE=app/python/uma/compute_ops.txt`. Run `tests/script/check_resident.py` to check distinct owner and client PIDs, new operands and shapes, alternating client bindings, and one launch across repeated restarts and ring wraps. The stream handoff regression suspends the owner CPU while exercising a delayed sensor and a delayed consumer. A second prediction must finish while the first result is still leased. For the descriptor-only row image, follow the allocation warp’s direct load and the compute group’s packed-descriptor offsets. Check that split-attention consumers clear their flags. Each resident dependency shard accumulates publications across generations. Verify that the binding reload initializes the counters and the per-shard producer counts. For the released model, start `app.python.uma.worker` in an independent process and point the client at its shared-ring endpoint. Run `app.python.uma.bench_flow --count-launches` with the recorded sample to check zero DAE2 launches in the client and one new owner generation. Run upstream and CUDA Graph timing controls with the owner stopped. Use `app.python.uma.profile_solve` separately for instrumentation. [Commands and environment](../../app/python/uma/README.md)

For UMA placement measurements, compare the default 384-thread owner (two compute warpgroups, four memory warps), `--compute-warpgroups 1` (the original 256 threads) and `--memory-warps 1` (288 threads) on the same GPU. Run the upstream and camera-batched CUDA Graph controls with the owner stopped. Use `--prepared-frame --placement-csv FILE` to record the first assigned VDCore, participating block count, scheduled tiles and grid-stride passes for every instruction occurrence. Run stage instrumentation separately. When moving CTAs between camera and geometry, measure complete frames up to their join. Compare placements against identical input, seed and checkpoint, then check changed frames, missing sensors and both 32-seed prompt fixtures. [Benchmark and owner commands](../../app/python/uma/README.md)


For an SM120 UMA cross-build, run `make pyext DAE_CUDA_ARCH=120`, then `PYTHONPATH=. python tests/script/check_uma_sm120.py`. The check reads the linked device code with `cuobjdump` and adds the reported static footprint to the requested dynamic shared memory. Include the cubin's system reservation when checking a block against the 99 KiB limit. For normal slot requests, inspect both the initial availability mask and the allocator's special-ID boundary. SM120 exposes eleven physical slots and starts special IDs at twelve, which makes an eleven-slot standalone transfer a normal allocation. For H100 comparisons, rebuild with `DAE_ROW_BACKEND=mma` and with the default WGMMA backend and UMA manifest. Keep the worker shape, prompt, seed and synchronization boundary fixed across the pair.
