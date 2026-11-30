"""Depth subsampling with the released actor's per-pixel Philox keys."""

import torch

RUN = 512
# The released camera context contains 224 by 224 depth maps.
MERGES = 7
DEPTH_IMAGE = ["OP_DEPTH_RUNS", *(["OP_DEPTH_MERGE"] * MERGES), "OP_DEPTH_POINTS"]


def depth_rows(program, depths, camera, state, points, motion):
    scene, reference = depths
    batch, height, width = scene.shape
    n = height * width
    if reference.shape != scene.shape or n > RUN * (1 << MERGES) or not 0 < points <= n:
        raise ValueError("unsupported camera depth dimensions or sampled point count")
    count = batch * (2 if motion else 1)
    runs = (n + RUN - 1) // RUN
    length = RUN

    def keys(shape):
        return torch.empty(shape, device=scene.device, dtype=torch.int64)

    ordered = keys((count, runs, length))
    program._add(
        DEPTH_IMAGE[0], (scene, state, ordered, reference), [count, n, 1, batch]
    )
    for _ in range(MERGES):
        if runs == 1:
            program.idle(["OP_DEPTH_MERGE"], scene.device)
            continue
        groups = (runs + 1) // 2
        keep = min(points, 2 * length)
        merged = keys((count, groups, keep))
        program._add(
            "OP_DEPTH_MERGE",
            (ordered, None, merged),
            [count, groups, keep, length, runs],
        )
        runs, length, ordered = groups, keep, merged
    cloud = scene.new_empty(count, points, 4)
    program._add(
        DEPTH_IMAGE[-1],
        (ordered, scene, cloud, reference, camera),
        [count, points, 4, height, width, batch, length],
    )
    return cloud
