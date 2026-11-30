"""PointNet++ set abstraction over prefix-valid sampled clouds."""

import torch
from dae.row_tasks import _bits

NEIGHBORS = "OP_POINT_NEIGHBORS"
GROUP = "OP_POINT_GROUP_F32"
MAX = "OP_POINT_MAX_F32"
LINEAR = "OP_TILED_LINEAR_TF32"


def pointnet_image():
    return [NEIGHBORS, GROUP, LINEAR, LINEAR, LINEAR, MAX, LINEAR] * 3


def geometry_rows(program, network, cloud, camera, camera_valid, size, view_batch):
    batch, points = cloud.shape[:2]
    queries = network.sa_layers[0].group_num
    rows = network.sa_layers[-1].group_num
    # Larger clouds use an additional nearest-distance workspace after the centers.
    extra = batch * points if points > 2048 else 0
    storage = cloud.new_empty(batch * queries * 4 + extra)
    centers = storage[: batch * queries * 4].view(batch, queries, 4)
    program._add("OP_POINT_FARTHEST", (cloud, None, storage), [batch, points, queries])
    n = batch * rows
    xy_offset = (3 * n + 1) // 2 * 2
    flags_offset = xy_offset + 2 * n
    projection = cloud.new_empty(flags_offset + (n + 3) // 4)
    xyz = projection[: 3 * n].view(batch, rows, 3)
    xy = projection[xy_offset:flags_offset].view(batch, rows, 2)
    valid = projection[flags_offset:].view(torch.bool)[:n].view(batch, rows)
    use_tf32 = view_batch == 1 and torch.get_float32_matmul_precision() != "highest"
    program._add(
        "OP_POINT_PROJECT",
        (centers, camera, projection, camera_valid),
        [batch, rows, 3, queries, *size, int(use_tf32)],
    )
    return centers, xyz, xy, valid


def pointnet_rows(program, network, cloud, centers):
    batch = cloud.size(0)
    positions = cloud
    features = None
    for layer in network.sa_layers:
        queries, k = layer.group_num, layer.group_max_points
        radius = _bits(layer.group_radius)
        # Later abstraction levels take a prefix of the first level's FPS order.
        query = centers[:, :queries]
        indices = torch.empty(
            (batch, queries, k), dtype=torch.int32, device=cloud.device
        )
        program._add(
            NEIGHBORS,
            (positions, query, indices),
            [
                batch,
                queries,
                k,
                positions.size(1),
                positions.stride(0) // 4,
                query.stride(0) // 4,
                radius,
            ],
        )
        channels = 3 if features is None else features.size(-1)
        width = ((channels + 3 + 31) // 32) * 32
        grouped = cloud.new_empty(batch, queries * k, width)
        program._add(
            GROUP,
            (indices, positions, grouped, query, features),
            [
                batch,
                queries * k,
                width,
                k,
                channels,
                positions.stride(0) // 4,
                query.stride(0) // 4,
                features.stride(0) if features is not None else 0,
                radius,
            ],
        )
        layers = layer.set_dp3.encoder.encoder
        pooled = cloud.new_empty(batch, queries, layers[-1].mlp[0].out_features)
        for j, block in enumerate(layers):
            op, norm, activation = block.mlp
            if not isinstance(norm, torch.nn.Identity):
                raise TypeError("expected identity normalization in PointNet++")
            weight = op.weight
            if j == 0:
                weight = torch.nn.functional.pad(weight, (0, width - weight.size(1)))
            # Each 64-row output tile owns complete neighborhoods. Reduce the
            # final affine result there before writing the per-center features.
            fuse_pool = (
                j == len(layers) - 1
                and isinstance(activation, torch.nn.Identity)
                and 64 % k == 0
                and queries * k >= 64
                and weight.size(0) % 64 == 0
                and weight.size(1) % 64 == 0
            )
            if fuse_pool:
                program._add(
                    LINEAR,
                    (grouped, weight, op.bias, pooled, None, None, indices),
                    [
                        batch,
                        queries * k,
                        weight.size(1),
                        weight.size(0),
                        *grouped.stride()[:2],
                        *pooled.stride()[:2],
                        0,
                        4,
                        k,
                    ],
                )
                program.idle([MAX], cloud.device)
            else:
                next_rows = cloud.new_empty(batch, queries * k, op.out_features)
                program.linear(
                    grouped,
                    weight,
                    op.bias,
                    next_rows,
                    "relu" if isinstance(activation, torch.nn.ReLU) else None,
                )
                grouped = next_rows
                if j == len(layers) - 1:
                    program._add(MAX, (grouped, indices, pooled), [*pooled.shape, k])
        projection = layer.set_dp3.projection.linear
        features = cloud.new_empty(batch, queries, projection.out_features)
        program.linear(pooled, projection.weight, projection.bias, features)
        positions = query
    return features
