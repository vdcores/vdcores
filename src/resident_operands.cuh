// Bind the producer's GPU views to an iteration of the resident grid. Ring
// pages have a stable VA in each process for the lifetime of the owner.
#include <limits>

namespace resident_operands {
using Packet = RowOperandPacket;

static void pack(torch::Tensor bytes, const std::vector<at::Tensor> &operands,
                 at::Tensor frame, uint64_t ownerFrame, uint64_t ownerPacket) {
  TORCH_CHECK(bytes.device().is_cpu() && bytes.is_contiguous() && bytes.nbytes() >= sizeof(Packet)
              && reinterpret_cast<uintptr_t>(bytes.data_ptr()) % alignof(Packet) == 0,
              "invalid resident operand packet");
  TORCH_CHECK(frame.is_cuda() && frame.is_contiguous() && frame.scalar_type() == torch::kUInt8,
              "invalid resident data slot");
  TORCH_CHECK(operands.size() <= maxRowOperands, "too many resident operands");
  auto &p = *static_cast<Packet *>(bytes.data_ptr());
  bool used_inline = false;
  for (size_t i = 0; i < operands.size(); ++i) {
    const at::Tensor &x = operands[i];
    RowOperand &view = p.views[i];
    TORCH_CHECK(x.dim() <= 4 && x.numel() <= std::numeric_limits<int32_t>::max(),
                "resident operand exceeds the row index range");
    view.layout = x.is_contiguous() ? 0 : 2;
    size_t span = x.numel() ? x.element_size() : 0;
    for (int d = 0; d < 4; ++d) {
      view.shape[d] = d < x.dim() ? x.size(d) : 1;
      view.strides[d] = d < x.dim() ? x.stride(d) : 0;
      if (x.numel()) span += size_t(view.shape[d] - 1) * view.strides[d] * x.element_size();
    }
    view.batch_elements = view.shape[0] ? x.numel() / view.shape[0] : 0;
    if (view.layout && x.size(0) && !x.stride(0) && x.select(0, 0).is_contiguous())
      view.layout = 1;
    if (!x.numel()) { view.address = 0; continue; }
    if (!x.is_cuda()) {
      TORCH_CHECK(!used_inline && x.device().is_cpu() && x.is_contiguous()
                  && x.nbytes() <= sizeof(p.inlineData), "invalid inline host operand");
      std::memcpy(p.inlineData, x.const_data_ptr(), x.nbytes());
      view.address = ownerPacket + offsetof(Packet, inlineData);
      used_inline = true;
      continue;
    }
    const auto offset = reinterpret_cast<uintptr_t>(x.const_data_ptr()) -
                        reinterpret_cast<uintptr_t>(frame.const_data_ptr());
    TORCH_CHECK(x.device() == frame.device() && offset <= frame.nbytes() &&
                span <= frame.nbytes() - offset, "operand must reside in the active data slot");
    view.address = ownerFrame + offset;
  }
}

static uint64_t mapped_address(torch::Tensor bytes) {
  TORCH_CHECK(bytes.device().is_cpu() && bytes.is_contiguous() && bytes.nbytes() >= sizeof(Packet),
              "invalid resident packet");
  void *device;
  cuda_check(cudaHostGetDevicePointer(&device, bytes.data_ptr(), 0));
  return reinterpret_cast<uintptr_t>(device);
}
} // namespace resident_operands
