#pragma once

#include "context.cuh"

#include "task/argmax.cuh"
#include "task/attention.cuh"
#include "task/gemv.cuh"
#include "task/rms_norm.cuh"
#include "task/silu.cuh"
#include "task/row_tasks.cuh"
#include "task/uma_rows.cuh"
#include "task/pointnet.cuh"
#include "task/point_geometry.cuh"
#include "task/depth_sample.cuh"
#include "task/flow_prepare.cuh"
#include "task/uma_observation.cuh"
#include "task/prompt.cuh"
#include "task/row_mask.cuh"
#include "task/wgmma.cuh"

#include <type_traits>

#define DAE_COMPUTE_OP_PARAMS \
  int sm_id, \
  int thread_id, \
  uint32_t &pc, \
  uint32_t *count, \
  bool &finish, \
  const CInst &inst, \
  void *smem_base, \
  uint64_t *scratch_space, \
  MInst *st_insts, \
  M2CQueue &m2c, \
  C2MQueue &c2m, \
  uint64_t *g_events

#define DAE_COMPUTE_HANDLER_NAME(opname) dae_compute_handler_##opname

#define DAE_COMPUTE_OP_HANDLER(opname) \
  template <typename M2CQueue, typename C2MQueue> \
  static __device__ __forceinline__ void DAE_COMPUTE_HANDLER_NAME(opname)(DAE_COMPUTE_OP_PARAMS)

template <typename... Args>
static __device__ __forceinline__ void dae_ignore(Args const &...) {}

#define DAE_UNUSED(...) dae_ignore(__VA_ARGS__)

DAE_COMPUTE_OP_HANDLER(OP_TILED_LINEAR_TF32) {
  row_tasks::execute<row_tasks::linear>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_ROW_LAYERNORM_AFFINE_F32) {
  row_tasks::execute<row_tasks::norm>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_MASKED_AXPY_F32) {
  row_tasks::execute<row_tasks::combine>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_MASKED_ATTENTION_D32_F32) {
  row_tasks::execute<row_tasks::attention>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_PATCHIFY_RGB_F32) {
  row_tasks::execute<row_tasks::vision_patchify>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_SAMPLE_PATCHES_F32) {
  row_tasks::execute<row_tasks::vision_sample>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_DENSE_ATTENTION_D64_F32) {
  row_tasks::execute<row_tasks::vision_attention>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_UMA_OUTPUT_F32) {
  row_tasks::execute<row_tasks::uma_output>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_WRIST_CONTEXT_F32) {
  row_tasks::execute<row_tasks::wrist_context>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_POINT_CONTEXT_F32) {
  row_tasks::execute<row_tasks::point_context>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_OBSERVATION_IMAGE) {
  row_tasks::execute<row_tasks::observation_image>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_OBSERVATION_CAMERA) {
  row_tasks::execute<row_tasks::observation_camera>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_OBSERVATION_MOTION) {
  row_tasks::execute<row_tasks::observation_motion>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_OBSERVATION_STATE) {
  row_tasks::execute<row_tasks::observation_state>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_OBSERVATION_VALID) {
  row_tasks::execute<row_tasks::observation_valid>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_PREPARE_PHILOX) {
  row_tasks::execute<row_tasks::prepare_philox>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_FLOW_NOISE) {
  row_tasks::execute<row_tasks::flow_noise>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_FLOW_INPUTS) {
  row_tasks::execute<row_tasks::flow_inputs>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_DEPTH_RUNS) {
  row_tasks::execute<row_tasks::depth_runs>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_DEPTH_MERGE) {
  row_tasks::execute<row_tasks::depth_merge>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_DEPTH_POINTS) {
  row_tasks::execute<row_tasks::depth_points>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_POINT_FARTHEST) {
  row_tasks::execute<row_tasks::point_farthest>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_POINT_PROJECT) {
  row_tasks::execute<row_tasks::point_project>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_POINT_NEIGHBORS) {
  row_tasks::execute<row_tasks::point_neighbors>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_POINT_GROUP_F32) {
  row_tasks::execute<row_tasks::point_group>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_POINT_MAX_F32) {
  row_tasks::execute<row_tasks::point_max>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_PROMPT_ATTENTION_D64) {
  row_tasks::execute<row_tasks::prompt_attention>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_PROMPT_LAYOUT) {
  row_tasks::execute<row_tasks::prompt_layout>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_ROW_MASK_WORDS) {
  row_tasks::execute<row_tasks::mask_words>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_ROW_MASK_PANELS) {
  row_tasks::execute<row_tasks::mask_panels>(smem_base, m2c, c2m, inst);
}

DAE_COMPUTE_OP_HANDLER(OP_DUMMY) {
  DAE_UNUSED(sm_id, pc, count, finish, smem_base, scratch_space, st_insts, g_events);
  for (int i = 0; i < inst.args[0]; i++) {
    __cprint("[Dummy][i=%d] before wait", i);
    auto slot_id = m2c.pop();
    __nanosleep(inst.args[1]);
    __cprint("[Dummy][i=%d] after pop slot_id=%d", i, slot_id);
    c2m.template push<0>(thread_id, slot_id);
  }
}

DAE_COMPUTE_OP_HANDLER(OP_COPY) {
  DAE_UNUSED(sm_id, pc, count, finish, scratch_space, st_insts, g_events);
  for (int i = 0; i < inst.args[0]; i++) {
    __cprint("[Copy][i=%d] before wait", i);
    auto read_slot = m2c.pop();
    uint32_t *read_data = (uint32_t *)get_slot_address(smem_base, extract(read_slot));
    auto write_slot = m2c.pop();
    uint32_t *write_data = (uint32_t *)get_slot_address(smem_base, extract(write_slot));

    __cprint("[Copy][i=%d] after pop read_slot=%d, write_slot=%d", i, read_slot, write_slot);
    for (int j = thread_id; j < inst.args[1]; j += 128) {
      write_data[j] = read_data[j];
    }

    c2m.template push<0, true>(thread_id, write_slot);
    c2m.push(thread_id, read_slot);
  }
}

DAE_COMPUTE_OP_HANDLER(OP_GEMV_M64N8_MMA) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, scratch_space, st_insts, g_events);
  task_gemv_mma<64, 8, 256>(inst.args[0], smem_base, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_GEMM_M64N64) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, scratch_space, st_insts, g_events);
  using gemm_atom = cute::SM90_64x64x16_F32BF16BF16_SS<cute::GMMA::Major::K, cute::GMMA::Major::K>;
  task_gemm<gemm_atom, 64, 64, 128, 1, false>(inst.args[0], smem_base, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_GEMM_M64N64K64) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, scratch_space, st_insts, g_events);
  using gemm_atom = cute::SM90_64x64x16_F32BF16BF16_SS<cute::GMMA::Major::K, cute::GMMA::Major::K>;
  task_gemm<gemm_atom, 64, 64, 64, 1, false>(inst.args[0], smem_base, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_GEMM_M64N128K64) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, scratch_space, st_insts, g_events);
  using gemm_atom = cute::SM90_64x128x16_F32BF16BF16_SS<cute::GMMA::Major::K, cute::GMMA::Major::K>;
  task_gemm<gemm_atom, 64, 128, 64, 1, false>(inst.args[0], smem_base, m2c, c2m);
}

template <int HeadDim, bool SplitKv, typename KernelQK, typename KernelPV, typename M2CQueue, typename C2MQueue>
static __device__ __forceinline__ void handle_attention_common(
  const CInst &inst,
  const uint32_t *count,
  void *smem_base,
  uint64_t *scratch_space,
  MInst *st_insts,
  M2CQueue &m2c,
  C2MQueue &c2m
) {
  if constexpr (SplitKv) {
    const int num_kv_blocks = inst.args[0] & 0xFFF;
    const int split_idx = (inst.args[0] >> 12) & 0xF;
    const int num_active_q = inst.args[1] & 0xFF;
    const int last_kv_active_token_len = (inst.args[1] >> 8) & 0xFF;
    const int kv_start_idx = inst.args[2];
    if constexpr (std::is_same_v<KernelQK, cute::SM80_16x8x16_F32BF16BF16F32_TN>) {
      task_attention_fwd_flash3_grouped_mma<HeadDim, 64, 64, true, 16, false, false, KernelQK, KernelPV>(
        num_kv_blocks,
        split_idx,
        num_active_q,
        last_kv_active_token_len,
        kv_start_idx,
        false,
        false,
        smem_base,
        (float *)scratch_space,
        st_insts,
        m2c,
        c2m
      );
    } else {
      task_attention_fwd_flash3_grouped<HeadDim, 64, 64, true, 16, false, false, KernelQK, KernelPV>(
        num_kv_blocks,
        split_idx,
        num_active_q,
        last_kv_active_token_len,
        kv_start_idx,
        false,
        false,
        smem_base,
        (float *)scratch_space,
        st_insts,
        m2c,
        c2m
      );
    }
    return;
  }

  const int num_active_q = inst.args[1] & 0xFF;
  int num_kv_blocks = inst.args[0];
  int last_kv_active_token_len = (inst.args[1] >> 8) & 0xFF;
  const bool need_norm = inst.args[2] & 0x1;
  const bool need_rope = inst.args[2] & 0x2;
  if (inst.args[2] & 0x8) {
    const int counter_reg = (inst.args[2] >> 4) & 0xF;
    num_kv_blocks += count[counter_reg];
  }
  if (inst.args[2] & 0x4) {
    const int counter_reg = (inst.args[2] >> 8) & 0xFF;
    last_kv_active_token_len += count[counter_reg];
  }
  if constexpr (std::is_same_v<KernelQK, cute::SM80_16x8x16_F32BF16BF16F32_TN>) {
    task_attention_fwd_flash3_grouped_mma<HeadDim, 64, 64, false, 0, false, false, KernelQK, KernelPV>(
      num_kv_blocks,
      0,
      num_active_q,
      last_kv_active_token_len,
      0,
      need_norm,
      need_rope,
      smem_base,
      (float *)scratch_space,
      st_insts,
      m2c,
      c2m
    );
  } else {
    task_attention_fwd_flash3_grouped<HeadDim, 64, 64, false, 0, false, false, KernelQK, KernelPV>(
      num_kv_blocks,
      0,
      num_active_q,
      last_kv_active_token_len,
      0,
      need_norm,
      need_rope,
      smem_base,
      (float *)scratch_space,
      st_insts,
      m2c,
      c2m
    );
  }
}

DAE_COMPUTE_OP_HANDLER(OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, g_events);
  using kernel_qk = cute::SM90_64x64x16_F32BF16BF16_SS<cute::GMMA::Major::K, cute::GMMA::Major::K>;
  using kernel_pv = cute::SM90_64x64x16_F32BF16BF16_RS<cute::GMMA::Major::K, cute::GMMA::Major::MN>;
  handle_attention_common<128, false, kernel_qk, kernel_pv>(inst, count, smem_base, scratch_space, st_insts, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim_split) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, g_events);
  using kernel_qk = cute::SM90_64x64x16_F32BF16BF16_SS<cute::GMMA::Major::K, cute::GMMA::Major::K>;
  using kernel_pv = cute::SM90_64x64x16_F32BF16BF16_RS<cute::GMMA::Major::K, cute::GMMA::Major::MN>;
  handle_attention_common<128, true, kernel_qk, kernel_pv>(inst, count, smem_base, scratch_space, st_insts, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_ATTN_SPLIT_POST_REDUCE) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, g_events);
  task_split_post_reduce<128, 4, 64, 16, 32>(inst.args[0], smem_base, (float *)scratch_space, st_insts, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim64) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, g_events);
  using kernel_qk = cute::SM90_64x64x16_F32BF16BF16_SS<cute::GMMA::Major::K, cute::GMMA::Major::K>;
  using kernel_pv = cute::SM90_64x64x16_F32BF16BF16_RS<cute::GMMA::Major::K, cute::GMMA::Major::MN>;
  handle_attention_common<64, false, kernel_qk, kernel_pv>(inst, count, smem_base, scratch_space, st_insts, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim_MMA) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, g_events);
  using kernel_qk = cute::SM80_16x8x16_F32BF16BF16F32_TN;
  using kernel_pv = cute::SM80_16x8x16_F32BF16BF16F32_TN;
  handle_attention_common<128, false, kernel_qk, kernel_pv>(inst, count, smem_base, scratch_space, st_insts, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim_split_MMA) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, g_events);
  using kernel_qk = cute::SM80_16x8x16_F32BF16BF16F32_TN;
  using kernel_pv = cute::SM80_16x8x16_F32BF16BF16F32_TN;
  handle_attention_common<128, true, kernel_qk, kernel_pv>(inst, count, smem_base, scratch_space, st_insts, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim64_MMA) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, g_events);
  using kernel_qk = cute::SM80_16x8x16_F32BF16BF16F32_TN;
  using kernel_pv = cute::SM80_16x8x16_F32BF16BF16F32_TN;
  const int num_active_q = inst.args[1] & 0xFF;
  int num_kv_blocks = inst.args[0];
  int last_kv_active_token_len = (inst.args[1] >> 8) & 0xFF;
  const bool need_norm = inst.args[2] & 0x1;
  const bool need_rope = inst.args[2] & 0x2;
  if (inst.args[2] & 0x8) {
    const int counter_reg = (inst.args[2] >> 4) & 0xF;
    num_kv_blocks += count[counter_reg];
  }
  if (inst.args[2] & 0x4) {
    const int counter_reg = (inst.args[2] >> 8) & 0xFF;
    last_kv_active_token_len += count[counter_reg];
  }
  task_attention_fwd_flash3_grouped_mma<64, 64, 16, false, 0, false, false, kernel_qk, kernel_pv>(
    num_kv_blocks,
    0,
    num_active_q,
    last_kv_active_token_len,
    0,
    need_norm,
    need_rope,
    smem_base,
    (float *)scratch_space,
    st_insts,
    m2c,
    c2m
  );
}

DAE_COMPUTE_OP_HANDLER(OP_SILU_MUL_SHARED_BF16_K_4096_INTER) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, scratch_space, st_insts, g_events);
  task_silu_smem_1D<6144>(inst.args[0], smem_base, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_SILU_MUL_SHARED_BF16_K_64_SW128) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, scratch_space, st_insts, g_events);
  const int num_token = inst.args[0];
  auto layout_sv = tile_to_shape(
    GMMA::Layout_MN_SW128_Atom<__nv_bfloat162>{},
    make_shape(Int<32>{}, num_token)
  );
  task_silu_smem<64>(num_token, layout_sv, smem_base, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_RMS_NORM_F16_K_4096_SMEM) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, st_insts, g_events);
  task_rms_norm_f16_from_smem<4096, __nv_bfloat16>(
    smem_base,
    inst.args[0],
    *reinterpret_cast<const __nv_bfloat16 *>(inst.args + 1),
    (float *)scratch_space,
    m2c,
    c2m
  );
}

DAE_COMPUTE_OP_HANDLER(OP_RMS_NORM_F16_K_2048_SMEM) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, st_insts, g_events);
  task_rms_norm_f16_from_smem<2048, __nv_bfloat16>(
    smem_base,
    inst.args[0],
    *reinterpret_cast<const __nv_bfloat16 *>(inst.args + 1),
    (float *)scratch_space,
    m2c,
    c2m
  );
}

DAE_COMPUTE_OP_HANDLER(OP_RMS_NORM_F16_K_5120_SMEM) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, st_insts, g_events);
  task_rms_norm_f16_from_smem<5120, __nv_bfloat16>(
    smem_base,
    inst.args[0],
    *reinterpret_cast<const __nv_bfloat16 *>(inst.args + 1),
    (float *)scratch_space,
    m2c,
    c2m
  );
}

DAE_COMPUTE_OP_HANDLER(OP_RMS_NORM_F16_K_128_SMEM) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, st_insts, g_events);
  task_rms_norm_f16_from_smem<128, __nv_bfloat16>(
    smem_base,
    inst.args[0],
    *reinterpret_cast<const __nv_bfloat16 *>(inst.args + 1),
    (float *)scratch_space,
    m2c,
    c2m
  );
}

DAE_COMPUTE_OP_HANDLER(OP_ARGMAX_PARTIAL_bf16_1152_50688_132) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, g_events);
  task_argmax_partial<1152, 50688, 132, __nv_bfloat16>(inst.args[0], smem_base, st_insts, (void *)scratch_space, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_ARGMAX_REDUCE_bf16_1152_132) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, g_events);
  task_argmax_reduce_kernel<1152, 132, __nv_bfloat16>(inst.args[0], smem_base, st_insts, (void *)scratch_space, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_ARGMAX_PARTIAL_bf16_1024_65536_128) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, g_events);
  task_argmax_partial<1024, 65536, 128, __nv_bfloat16>(inst.args[0], smem_base, st_insts, (void *)scratch_space, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_ARGMAX_REDUCE_bf16_1024_128) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, g_events);
  task_argmax_reduce_kernel<1024, 128, __nv_bfloat16>(inst.args[0], smem_base, st_insts, (void *)scratch_space, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_ROPE_INTERLEAVE_512) {
  DAE_UNUSED(sm_id, thread_id, pc, count, finish, inst, scratch_space, st_insts, g_events);
  task_rope_interleaved<512>(smem_base, m2c, c2m);
}

DAE_COMPUTE_OP_HANDLER(OP_LOOPC) {
  DAE_UNUSED(sm_id, thread_id, finish, smem_base, scratch_space, st_insts, m2c, c2m, g_events);
  const int counter_reg = inst.args[2];
  if (++count[counter_reg] < inst.args[0]) {
    pc = inst.args[1];
    __cprint("LOOPC back to PC %d, reg=%d count=%d", pc, counter_reg, count[counter_reg]);
  } else {
    count[counter_reg] = 0;
    __cprint("LOOPC finished, reg=%d count=%d", counter_reg, count[counter_reg]);
  }
  row_tasks::instruction_sync();
}

DAE_COMPUTE_OP_HANDLER(OP_TERMINATEC) {
  DAE_UNUSED(pc, count, inst, smem_base, scratch_space, st_insts, m2c);
  finish = true;
  c2m.template push<0, true>(thread_id, 0);
  if (thread_id == 0) {
    int event_base = sm_id * numProfileEvents;
    g_events[event_base + 1] = cuda::ptx::get_sreg_globaltimer();
  }
  __cprint("TERMINATE from comptue: c2m.ptr=%d", c2m.ptr);
}

#if __has_include("dae/dynamic_compute_handlers.inc")
  #include "dae/dynamic_compute_handlers.inc"
#endif

#undef DAE_COMPUTE_OP_HANDLER

template <typename M2CQueue, typename C2MQueue>
static __device__ __forceinline__ void dispatch_compute_instruction(
  int sm_id,
  int thread_id,
  uint32_t &pc,
  uint32_t *count,
  bool &finish,
  const CInst &inst,
  void *smem_base,
  uint64_t *scratch_space,
  MInst *st_insts,
  M2CQueue &m2c,
  C2MQueue &c2m,
  uint64_t *g_events
) {
  switch (inst.opcode) {
    #define DAE_COMPUTE_OP(name) \
      case name: \
        DAE_COMPUTE_HANDLER_NAME(name)(sm_id, thread_id, pc, count, finish, inst, smem_base, scratch_space, st_insts, m2c, c2m, g_events); \
        break;
      #include "dae/selected_compute_ops.inc"
    #undef DAE_COMPUTE_OP
    default:
      __cprint("Unknown compute opcode: %d\n", inst.opcode);
      assert(false && "Unknown compute opcode");
  }
}

#undef DAE_UNUSED
#undef DAE_COMPUTE_HANDLER_NAME
#undef DAE_COMPUTE_OP_PARAMS
