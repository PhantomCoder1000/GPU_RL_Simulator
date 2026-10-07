"""Vectorized CPU/CUDA geometry. No host reads or environment loops."""

import torch


def collision_mask(
    positions: torch.Tensor, proposed: torch.Tensor, obstacles: torch.Tensor,
    obstacle_valid: torch.Tensor, world_size: torch.Tensor, robot_radius: float,
) -> torch.Tensor:
    boundary = ((proposed <= robot_radius) | (proposed >= world_size - robot_radius)).any(-1)
    motion = proposed - positions
    length_sq = (motion * motion).sum(-1, keepdim=True).clamp_min(
        torch.finfo(positions.dtype).tiny
    )
    relative = obstacles[None, :, :2] - positions[:, None, :]
    fraction = ((relative * motion[:, None, :]).sum(-1) / length_sq).clamp(0.0, 1.0)
    closest = relative - fraction[:, :, None] * motion[:, None, :]
    distance_sq = (closest * closest).sum(-1)
    expanded_radius_sq = (obstacles[None, :, 2] + robot_radius).square()
    obstacle_hit = ((distance_sq <= expanded_radius_sq) & obstacle_valid[None, :]).any(-1)
    return boundary | obstacle_hit


def write_observations(
    output: torch.Tensor, positions: torch.Tensor, targets: torch.Tensor,
    obstacles: torch.Tensor, obstacle_valid: torch.Tensor,
    world_size: torch.Tensor, radius_scale: float,
) -> torch.Tensor:
    output[:, :2].copy_(positions / world_size)
    output[:, 2:4].copy_((targets - positions) / world_size)
    padding = output[:, 4:].view(positions.shape[0], obstacles.shape[0], 4)
    padding[:, :, :2].copy_((obstacles[None, :, :2] - positions[:, None, :]) / world_size)
    padding[:, :, 2].copy_(obstacles[:, 2] / radius_scale)
    padding[:, :, 3].copy_(obstacle_valid)
    padding.mul_(obstacle_valid[None, :, None])
    return output
