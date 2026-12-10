"""Four successive K actions share three coalesced 128-bit loads per lane."""

import ctypes
from dataclasses import dataclass

import packed
import torch


def build_library():
    lib = packed.load_library("packed_packet")
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.wf_packet.argtypes = [i, p, packed.View, p, p, p, p, *([i] * 8), p]
    lib.wf_packet_lane_pack.argtypes = [p, p, p, p, i, i, i, p]
    lib.wf_packet_lane_pack.restype = i
    lib.wf_packet.restype = i
    return lib


def prepare(weight, rows, cols, kw):
    if weight.mode != 1 or weight.stripe or cols % (kw * 64):
        raise ValueError(
            "Packets require two regular sentinel planes and a whole number of four-step K groups"
        )
    tiles, groups = rows // 16, cols // (kw * 64)
    low = weight.low.view(tiles, groups, 4, kw, 32, 2)
    codes = weight.codes.view(tiles, groups, 4, kw, 32)
    tiles4 = torch.empty(
        (tiles, groups, kw, 3, 32, 4), dtype=torch.int32, device=weight.low.device
    )
    for step in range(4):
        tiles4[:, :, :, step // 2, :, 2 * (step % 2) : 2 * (step % 2) + 2] = low[
            :, :, step
        ]
        tiles4[:, :, :, 2, :, step] = codes[:, :, step]
    return tiles4


def project(
    lib,
    mode,
    stream,
    weight,
    x,
    out,
    partial,
    residual,
    rows,
    cols,
    batch,
    kw,
    splits,
    prefetch,
    b_layout,
    defer_collect=False,
):
    packed._call(
        lib.wf_packet,
        x.device,
        mode,
        stream,
        weight.view(),
        x,
        out,
        partial,
        residual,
        rows,
        cols,
        batch,
        kw,
        splits,
        prefetch,
        int(b_layout),
        int(defer_collect),
    )


@dataclass
class PacketWeight:
    packets: torch.Tensor
    fallback: torch.Tensor
    kw: int

    @property
    def nbytes(self):
        return self.packets.nbytes + self.fallback.nbytes

    def view(self):
        return packed.View(None, None, None, self.fallback.data_ptr())


def prepare_from_dense(codec_lib, lane_weight, kw, *, lane_repair=False):
    """Prepare persistent weights from the ordinary wf_pack(..., stripe=0) output."""
    rows, cols = lane_weight.shape
    if lane_repair:
        lib = build_library()
        device = lane_weight.device
        counts = torch.zeros(32, device=device, dtype=torch.int32)
        packed._call(
            lib.wf_packet_lane_pack,
            device,
            lane_weight,
            None,
            None,
            counts,
            rows,
            cols,
            kw,
        )
        capacity = int(counts.max().item())
        fallback = torch.empty((capacity, 32, 4), device=device, dtype=torch.int32)
        payload = torch.empty(
            (rows // 16, cols // (kw * 64), kw, 3, 32, 4),
            device=device,
            dtype=torch.int32,
        )
        counts.zero_()
        packed._call(
            lib.wf_packet_lane_pack,
            device,
            lane_weight,
            payload,
            fallback,
            counts,
            rows,
            cols,
            kw,
        )
        return PacketWeight(payload, fallback, kw)
    encoded = packed.prepare(codec_lib, lane_weight, mode=1)
    payload = prepare(encoded, rows, cols, kw)
    return PacketWeight(payload, encoded.fallback, kw)


def prepare_planar_from_dense(codec_lib, lane_weight, *, stripe=0):
    """Build explicit-descriptor planes with sparse eight-word raw repairs."""
    rows, cols = lane_weight.shape
    weight = prepare_from_dense(codec_lib, lane_weight, 8, lane_repair=True)
    tiles, groups = rows // 16, cols // (8 * 64)
    shape = tiles, groups, 4, 8, 32
    codes = torch.empty(shape, dtype=torch.int32, device=lane_weight.device)
    low = torch.empty((*shape, 2), dtype=torch.int32, device=lane_weight.device)
    for step in range(4):
        low[:, :, step] = weight.packets[
            :, :, :, step // 2, :, 2 * (step % 2) : 2 * (step % 2) + 2
        ]
        codes[:, :, step] = weight.packets[:, :, :, 2, :, step]
    codes = codes.view(-1)
    dirty = (codes.view(-1, 32) == -1).any(-1)
    exceptions = torch.where(dirty, 0x7FFFFFFF, -1).to(torch.int32)
    return packed.Weight(low.view(-1, 2), codes, exceptions, weight.fallback, 0, stripe)


def run(
    lib,
    weight,
    x,
    out,
    partial,
    residual,
    rows,
    cols,
    batch,
    splits,
    prefetch=2,
    b_layout=False,
    defer_collect=False,
):
    project(
        lib,
        2,
        weight.packets,
        weight,
        x,
        out,
        partial,
        residual,
        rows,
        cols,
        batch,
        weight.kw,
        splits,
        prefetch,
        b_layout,
        defer_collect,
    )
