#pragma once

#include <cstdint>

constexpr int maxRowOperands = 16;

// A row descriptor can name a per-generation operand by index and byte offset.
// The producer resolves each slot offset against the owner's published addresses.
struct RowOperand {
  uint64_t address;
  int64_t strides[4];
  int32_t shape[4];
  int32_t layout; // 0 contiguous, 1 broadcast batch of contiguous rows, 2 strided
  int32_t batch_elements;
};
static_assert(sizeof(RowOperand) == 64);

struct RowOperandPacket {
  RowOperand views[maxRowOperands];
  uint64_t inlineData[12];
  int completed;
};

__device__ inline const RowOperand *&row_packet() {
  __shared__ const RowOperand *packet;
  return packet;
}

// Observation operators read strided public data through pointer fields 0, 1
// and 4. Cache their layout once per CTA before the compute-group rendezvous.
struct RowInputLayouts {
  RowOperand view[3];
  bool strided[3];
};
__device__ inline RowInputLayouts &row_input_layouts() {
  __shared__ RowInputLayouts layouts;
  return layouts;
}
