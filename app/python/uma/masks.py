"""Generate decoder attention masks from fresh validity inside the resident grid."""

from dataclasses import dataclass

import torch
from dae.row_tasks import RowTasks, TileMask

MASK_OPS = ["OP_ROW_MASK_WORDS", "OP_ROW_MASK_PANELS"]


@dataclass
class MaskPlan:
    slab: torch.Tensor
    ids: torch.Tensor
    valid: torch.Tensor
    queries: torch.Tensor
    keys: torch.Tensor
    live: int
    isolate: bool
    wildcard: int
    flags_offset: int
    panels_offset: int


def mask_layout(plans, ids, valid, queries, keys, live, isolate, wildcard):
    b, q = queries.shape
    k = keys.size(1)
    qt, kt = (q + 15) // 16, (k + 63) // 64
    nq = (q + 63) // 64
    flags = b * qt * 16 * kt * 8
    panels = (flags + b * qt * kt + 7) // 8 * 8
    slab = torch.empty(panels + b * nq * 8, dtype=torch.uint8, device=ids.device)
    mask = TileMask.__new__(TileMask)
    mask.shape = (b, q, k)
    mask.words = slab[:flags].view(torch.int32).reshape(b, qt * 16, kt * 2)
    mask.nonempty = (
        slab[flags : flags + b * qt * kt].view(torch.bool).reshape(b, qt, kt)
    )
    mask.panels = (
        slab[panels:].view(torch.int32).reshape(b, nq, 2)
        if q and 0 < kt <= 32
        else None
    )
    mask.order = mask.scatter_mask = None
    plans.append(
        MaskPlan(
            slab,
            ids.int().contiguous(),
            valid.contiguous(),
            queries.int().contiguous(),
            keys.int().contiguous(),
            live,
            isolate,
            wildcard,
            flags,
            panels,
        )
    )
    return mask


def lower_masks(plans, scene_valid):
    program = RowTasks()
    for plan in plans:
        b, q = plan.queries.shape
        meta = [
            b,
            q,
            plan.keys.size(1),
            plan.ids.size(1),
            plan.live,
            int(plan.isolate),
            scene_valid.size(1),
            plan.wildcard,
            plan.flags_offset,
            plan.panels_offset,
        ]
        program._add(
            MASK_OPS[0],
            (plan.ids, plan.valid, plan.slab, plan.queries, plan.keys, scene_valid),
            meta,
        )
        program._add(MASK_OPS[1], (plan.slab, None, plan.slab), meta)
    for _ in range(len(plans), 4):
        program.idle(MASK_OPS, scene_valid.device)
    return program.tasks
