#pragma once

#include "virtualcore.cuh"
#include <cuda/barrier>
#include <chrono>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

template<typename M2LD_Type, typename M2C_Type>
__device__ __forceinline__ void ldwarp_execute_singlethread(
    M2LD_Type &m2ld, M2C_Type &m2c,
    unsigned port_id,
    cuda::barrier<cuda::thread_scope_block>& bench_bar,
    uint64_t* bench_samples, 
    unsigned bench_capacity,
    const MInst *st_insts,
    const void *smem_base, const CUtensorMap *tma_descs, int *bars) {

  __ldprint("[LD Warp] Start LD warp execution");

  int regFile[4];
  m2ld.wait();
  LdCmd cmd { .raw = m2ld.data[m2ld.ptr] };

  unsigned sample_index = 0; 

  while (cmd.slot != SLOT_END) {
    auto &slot = cmd.slot;
    auto inst = st_insts[slot];

    m2ld.advance();

    auto &opcode = cmd.opcode;
    auto &bar = cmd.bar;

    __ldprint("Receive LD cmd: slot=%d bar=%d opcode=%d", slot, bar, op(opcode));

    // If its a readbar, we do the readbar
    // TODO(zhiyuang): wait bar here if bar is set
    if ((opcode & MEM_OP_FLAGS_BARRIER) && !(opcode & MEM_OP_FLAGS_WRITEBACK)) {
      volatile int *bar = bars + inst.bar();
      // bool first_wait = true;
      // if (blockIdx.x == 0 && first_wait) {
      //   printf("[LD][sm=%d] check bar=%d bars[bar]=%d\n", blockIdx.x, inst.bar(), *bar);
      // }
      while (*bar != 0) {
        // busy wait
        __nanosleep(barrierPollSleepCycles);
        // if (blockIdx.x == 0 && first_wait) {
        //   printf("[LD][sm=%d] waiting bar=%d bars[bar]=%d\n", blockIdx.x, inst.bar(), *bar);
        //   first_wait = false;
        // }
      }
      __ldprint("wait for global barrier before load: bar=%d", inst.bar());
    };

    // TODO(zhiyuang): change location?
    switch(op(opcode)) {
      case op(OP_PAGED_LOAD_1D): {
        #if DAE_PAGED_LOAD_BENCH
            const uint64_t start = cuda::ptx::get_sreg_globaltimer();
            auto& completion_bar = bench_bar;
        #else
            auto& completion_bar = m2c.barriers[bar];
        #endif

        // Inst.size = token_id, Inst.arg = session_id
        const auto& config = *reinterpret_cast<const PagedLoadConfig*>(inst.address); 
        const auto token_id = (uint32_t) inst.size; const auto session_id = (uint32_t) inst.arg; 
        const auto pages_per_session = config.kv_seq_len / config.tokens_per_page; 

        // Compute address in global memory
        const auto page_index = token_id / config.tokens_per_page; 
        const auto page_offset = token_id % config.tokens_per_page;
        const auto page_id = config.context_table[uint64_t(session_id) * pages_per_session + page_index];
        const auto* maps = config.page_maps + page_id * 2;
        const auto tile_bytes = config.token_bytes / 2;
        auto* destination = static_cast<char*>(get_slot_address(smem_base, slot));

        cuda::device::barrier_expect_tx(
          completion_bar,
          config.token_bytes
        );
        
        for (int kv = 0; kv < 2; ++kv) {
          asm volatile(
            "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
            "[%0], [%1, {0, 0, %2, %3}], [%4];\n"
            :
            : "r"((uint32_t)__cvta_generic_to_shared(destination + kv * tile_bytes)),
              "l"((const void*)(maps + kv)),
              "r"(page_offset), "r"(session_id),
              "r"((uint32_t)__cvta_generic_to_shared(cuda::device::barrier_native_handle(completion_bar)))
            : "memory");
        }

        #if DAE_PAGED_LOAD_BENCH
            completion_bar.arrive_and_wait();
            const uint64_t end = cuda::ptx::get_sreg_globaltimer();

            if (sample_index < bench_capacity) {
                bench_samples[sample_index++] = end - start;
            }
        #endif

        break;
      }
      case op(OP_PAGED_LOAD_RETARGET_1D): {
        #if DAE_PAGED_LOAD_BENCH
            const uint64_t start = cuda::ptx::get_sreg_globaltimer();
            auto& completion_bar = bench_bar;
        #else
            auto& completion_bar = m2c.barriers[bar];
        #endif

        // Inst.size = token_id, Inst.arg = session_id
        const auto& config = *reinterpret_cast<const PagedRetargetConfig*>(inst.address);
        const auto token_id = (uint32_t) inst.size; const auto session_id = (uint32_t) inst.arg;
        const auto pages_per_session = config.kv_seq_len / config.tokens_per_page;

        // Compute address in global memory
        const auto page_index = token_id / config.tokens_per_page;
        const auto page_offset = token_id % config.tokens_per_page;
        const auto page_id = config.context_table[uint64_t(session_id) * pages_per_session + page_index];

        assert(blockIdx.x < config.num_sms && port_id < 2);
        auto* maps = config.port_maps + (uint64_t(blockIdx.x) * 2 + port_id) * 2;

        // The prior command waited for descriptor consumption before reuse.
        // Geometry is fixed; only the physical K/V base addresses change.
        for (int kv = 0; kv < 2; ++kv) {
          cute::tma_descriptor_replace_addr_in_global_mem(
            reinterpret_cast<const cute::TmaDescriptor*>(maps + kv),
            reinterpret_cast<const void*>(config.page_addresses[uint64_t(page_id) * 2 + kv]));
        }
        cute::tma_descriptor_fence_release();
        for (int kv = 0; kv < 2; ++kv) {
          cute::tma_descriptor_fence_acquire(
            reinterpret_cast<const cute::TmaDescriptor*>(maps + kv));
        }

        const auto tile_bytes = config.token_bytes / 2;
        auto* destination = static_cast<char*>(get_slot_address(smem_base, slot));

        cuda::device::barrier_expect_tx(
          completion_bar,
          config.token_bytes
        );

        for (int kv = 0; kv < 2; ++kv) {
          asm volatile(
            "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
            "[%0], [%1, {0, 0, %2, %3}], [%4];\n"
            :
            : "r"((uint32_t)__cvta_generic_to_shared(destination + kv * tile_bytes)),
              "l"((const void*)(maps + kv)),
              "r"(page_offset), "r"(session_id),
              "r"((uint32_t)__cvta_generic_to_shared(cuda::device::barrier_native_handle(completion_bar)))
            : "memory");
        }

        // Wait only for descriptor reads. Payload completion remains on the
        // transaction barrier, allowing it to overlap subsequent commands.
        cute::tma_desc_commit_group();
        cute::tma_desc_wait_group();

        #if DAE_PAGED_LOAD_BENCH
            completion_bar.arrive_and_wait();
            const uint64_t end = cuda::ptx::get_sreg_globaltimer();

            if (sample_index < bench_capacity) {
                bench_samples[sample_index++] = end - start;
            }
        #endif

        break;
      }
      case op(OP_ALLOC_TMA_LOAD_1D): {
        __ldprint("TMA 1D Load: size=%d", inst.size);
        // We need to get a slot ID first, as we will use its barrier
        cuda::device::memcpy_async_tx(
            (char *)(get_slot_address(smem_base, slot)),
            (char *)(inst.address),
            cuda::aligned_size_t<16>(inst.size),
            m2c.barriers[bar]
        );
        cuda::device::barrier_expect_tx(
          m2c.barriers[bar],
          cuda::aligned_size_t<16>(inst.size)
        );
        break; }
      case op(OP_ALLOC_TMA_LOAD_TENSOR_1D): {
        __ldprint("TMA Tensor 1D Load: size=%d", inst.size);
        asm volatile(
          "cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes"
          "[%0], [%1, {%2}], [%3];\n"
          :
          : "r"((uint32_t)__cvta_generic_to_shared(get_slot_address(smem_base, slot))),
            "l"((void *)(tma_descs + inst.arg)),
            "r"((uint32_t)inst.address),
            "r"((uint32_t)__cvta_generic_to_shared(
              m2c.native_bar(bar)
            ))
          : "memory");
        cuda::device::barrier_expect_tx(
          m2c.barriers[bar],
          cuda::aligned_size_t<16>(inst.size)
        );
        break; }
      case op(OP_ALLOC_TMA_LOAD_2D): {
        const uint16_t *cord = inst.coords;
        __ldprint("TMA 2D Load: desc_idx=%d size=%d cord=(%d,%d)", inst.arg, inst.size, cord[0], cord[1]);
        asm volatile(
          "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
          "[%0], [%1, {%2, %3}], [%4];\n"
          :
          : "r"((uint32_t)__cvta_generic_to_shared(get_slot_address(smem_base, slot))),
            "l"((void *)(tma_descs + inst.arg)),
            "r"((int)cord[0]),
            "r"((int)cord[1]),
            "r"((uint32_t)__cvta_generic_to_shared(
              m2c.native_bar(bar)
            ))
          : "memory");
        cuda::device::barrier_expect_tx(
          m2c.barriers[bar],
          cuda::aligned_size_t<16>(inst.size)
        );
        break; }
      case op(OP_ALLOC_TMA_LOAD_3D): {
        const uint16_t *cord = inst.coords;
        __ldprint("TMA 3D Load: desc_idx=%d size=%d cord=(%d,%d,%d)", inst.arg, inst.size, cord[0], cord[1], cord[2]);
        asm volatile(
          "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
          "[%0], [%1, {%2, %3, %4}], [%5];\n"
          :
          : "r"((uint32_t)__cvta_generic_to_shared(get_slot_address(smem_base, slot))),
            "l"((void *)(tma_descs + inst.arg)),
            "r"((int)cord[0]),
            "r"((int)cord[1]),
            "r"((int)cord[2]),
            "r"((uint32_t)__cvta_generic_to_shared(
              m2c.native_bar(bar)
            ))
          : "memory");
        cuda::device::barrier_expect_tx(
          m2c.barriers[bar],
          cuda::aligned_size_t<16>(inst.size)
        );
        break; }
      case op(OP_ALLOC_TMA_LOAD_4D): {
        const uint16_t *cord = inst.coords;
        __ldprint("TMA 4D Load: desc_idx=%d size=%d cord=(%d,%d,%d,%d)",
          inst.arg, inst.size, cord[0], cord[1], cord[2], cord[3]);
        asm volatile(
          "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes"
          "[%0], [%1, {%2, %3, %4, %5}], [%6];\n"
          :
          : "r"((uint32_t)__cvta_generic_to_shared(get_slot_address(smem_base, slot))),
            "l"((void *)(tma_descs + inst.arg)),
            "r"((int)cord[0]),
            "r"((int)cord[1]),
            "r"((int)cord[2]),
            "r"((int)cord[3]),
            "r"((uint32_t)__cvta_generic_to_shared(
              m2c.native_bar(bar)
            ))
          : "memory");
        cuda::device::barrier_expect_tx(
          m2c.barriers[bar],
          cuda::aligned_size_t<16>(inst.size)
        );
        break; }
      case op(OP_ALLOC_TMA_LOAD_5D_FIX0): {
        const uint16_t *cord = inst.coords;
        // hardcode first coord to be 0
        __ldprint("TMA 5D Load: desc_idx=%d size=%d cord=(0,%d,%d,%d,%d)",
          inst.arg, inst.size, cord[0], cord[1], cord[2], cord[3]);
        asm volatile(
          "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes"
          "[%0], [%1, {0, %2, %3, %4, %5}], [%6];\n"
          :
          : "r"((uint32_t)__cvta_generic_to_shared(get_slot_address(smem_base, slot))),
            "l"((void *)(tma_descs + inst.arg)),
            "r"((int)cord[0]),
            "r"((int)cord[1]),
            "r"((int)cord[2]),
            "r"((int)cord[3]),
            "r"((uint32_t)__cvta_generic_to_shared(
              m2c.native_bar(bar)
            ))
          : "memory");
        cuda::device::barrier_expect_tx(
          m2c.barriers[bar],
          cuda::aligned_size_t<16>(inst.size)
        );
        break; }
      case op(OP_ALLOC_WB_REG_STORE): {
        // TODO(zhiyuang): recalculate the mask or read from smem?
        int slotMask = mkSlotMask(slot, inst.nslot());
        m2c.data[bar] = slotMask | 0x80000000U; // set high bit to invalidate the writeback
        regFile[inst.size] = slotMask;
        __ldprint("[REG] store: reg_id=%d slot=%d nslot=%d bar=%d slotMask=0x%X",
          inst.size, slot, inst.nslot(), bar, slotMask);
        break;
      }
      case op(OP_ALLOC_REG_LOAD): {
        m2c.data[bar] = regFile[inst.size];
        __ldprint("[REG] load: reg_id=%d bar=%d slotMask=0x%X", inst.size, bar, regFile[inst.size]);
        break;
      }
    }

    // m2c data should be prepared in the CFU
    (void)m2c.barriers[bar].arrive();

    m2ld.wait();
    cmd.raw = m2ld.data[m2ld.ptr];
  } // End of LD warp loop

  __ldprint("End of LD warp execution");
  // __print(0, "End of LD warp execution");
}
