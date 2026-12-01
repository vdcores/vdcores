#pragma once
#include "task/row_tasks.cuh"

namespace row_tasks {

// The query/key maps hold logical row IDs after any permutation or padding.
// Storage contains packed mask words, byte occupancy flags, then per-64-row panels.
__device__ inline void mask_words(const Task &t, float *scratch) {
  const int rows = t.a[1], keys = t.a[2], total = t.a[3], live = t.a[4];
  const int qr = (rows + 15) / 16, kc = (keys + 63) / 64;
  const int tid = row_thread(), lane = tid % 32, warp = tid / 32;
  auto *words = t.ptr<unsigned>(2);
  auto *occupied = t.ptr<unsigned char>(2) + t.a[8];
  auto *flags = reinterpret_cast<int *>(scratch);
  for (int tile = t.rank(); tile < t.a[0] * qr * kc; tile += t.stride()) {
    int kpanel = tile % kc, qpanel = (tile / kc) % qr, b = tile / (qr * kc);
    bool nonempty = false;
    for (int pair = warp; pair < 32; pair += 4) {
      int q = qpanel * 16 + pair / 2, half = pair % 2, k = kpanel * 64 + half * 32 + lane;
      bool allowed = false;
      if (q < rows && k < keys) {
        int qi = t.ptr<int>(3)[b * rows + q], ki = t.ptr<int>(4)[b * keys + k];
        if (ki >= 0) {
          bool valid = ki >= live && ki < live + t.a[6] ? t.ptr<bool>(5)[b * t.a[6] + ki - live]
                                                        : t.ptr<bool>(1)[b * total + ki];
          int key = t.ptr<int>(0)[b * total + ki], query = t.ptr<int>(0)[b * total + qi];
          allowed = qi == ki || (valid && (query == key || key == t.a[7]) &&
                                 !(t.a[5] && qi >= live && ki < live));
        }
      }
      unsigned bits = __ballot_sync(0xffffffff, allowed);
      if (!lane)
        words[((b * qr * 16 + q) * kc + kpanel) * 2 + half] = bits;
      nonempty |= bits != 0;
    }
    if (!lane)
      flags[warp] = nonempty;
    group_sync();
    if (!tid)
      occupied[tile] = flags[0] | flags[1] | flags[2] | flags[3];
    group_sync();
  }
}

__device__ inline void mask_panels(const Task &t, float *) {
  int rows = t.a[1], keys = t.a[2], kc = (keys + 63) / 64, qr = (rows + 15) / 16 * 16,
      panels = (rows + 63) / 64;
  if (kc > 32 || !keys)
    return;
  int lane = row_thread() % 32;
  for (int job = t.rank() * 4 + row_thread() / 32; job < t.a[0] * panels; job += t.stride() * 4) {
    int b = job / panels, q0 = job % panels * 64;
    bool used = false, full = lane < kc;
    if (lane < kc)
      for (int r = q0; r < q0 + 64; ++r) {
        uint2 pair = r < qr ? t.ptr<uint2>(0)[(b * qr + r) * kc + lane] : make_uint2(0, 0);
        used |= (pair.x | pair.y) != 0;
        full &= (pair.x & pair.y) == 0xffffffff;
      }
    unsigned u = __ballot_sync(0xffffffff, used), f = __ballot_sync(0xffffffff, full);
    if (!lane)
      reinterpret_cast<uint2 *>(t.ptr<unsigned char>(2) + t.a[9])[job] = make_uint2(u, f);
  }
}
} // namespace row_tasks
