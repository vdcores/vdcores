"""Lower UMA's unnormalization and action-frame transform after the Euler loop."""

import torch
from dae.row_tasks import RowTasks

OUTPUT_OP = "OP_UMA_OUTPUT_F32"


def normalization_key(actor):
    std = actor.action_position_std
    return (
        actor.obs_horizon,
        actor.pred_horizon,
        tuple(actor.additional_times),
        actor.action_clip_position,
        actor.flow_clip_position,
        actor.max_gripper_velocity,
        actor.max_flow_velocity,
        (id(std), std._version)
        if std is not None and not std.is_inference()
        else id(std),
    )


def output_tasks(actor, obs, extrinsics, world_points=False):
    device = extrinsics.device
    times = (
        torch.cat(
            (
                torch.arange(
                    1 - actor.obs_horizon, actor.pred_horizon + 1, device=device
                ),
                actor._additional_times_on(device),
            )
        )
        .abs()
        .add(1)
        .float()
    )
    flow_std, action_std, action_clip, flow_clip = actor._normalization(
        times, times.sqrt()
    )
    program = RowTasks()
    result = {}
    constants = []
    for name, std, clip in (
        ("action", action_std, action_clip),
        ("flow", flow_std, flow_clip),
    ):
        src = obs[name]["token_data"]
        mean = obs[name + "_mean"]
        batch, length = src.shape[:2]
        points = 1 if name == "action" else src.shape[2]
        if clip is None:
            clip = torch.full_like(std, float("inf"))
        table = torch.stack((std.reshape(length), clip.reshape(length)), dim=1)
        dst = torch.empty_like(src)
        program._add(
            OUTPUT_OP,
            (src, mean, dst, table, extrinsics),
            [
                batch,
                length * points,
                src.size(-1),
                points,
                1 if name == "action" else 2 * int(world_points),
                mean.size(-1),
                extrinsics.stride(0),
                int(batch == 1 and torch.get_float32_matmul_precision() != "highest"),
            ],
        )
        result[name] = dst
        constants.append(table)
    return program.tasks, result, constants
