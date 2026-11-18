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
    *, slot_size: int = 4, velocities: torch.Tensor | None = None,
    velocity_scale: float = 1.0,
) -> torch.Tensor:
    output[:, :2].copy_(positions / world_size)
    output[:, 2:4].copy_((targets - positions) / world_size)
    geometry = obstacles if obstacles.ndim == 3 else obstacles.unsqueeze(0)
    padding = output[:, 4:].view(positions.shape[0], geometry.shape[1], slot_size)
    padding[:, :, :2].copy_((geometry[:, :, :2] - positions[:, None, :]) / world_size)
    padding[:, :, 2].copy_(geometry[:, :, 2] / radius_scale)
    padding[:, :, 3].copy_(obstacle_valid)
    if slot_size == 6:
        if velocities is None:
            padding[:, :, 4:6].zero_()
        else:
            padding[:, :, 4:6].copy_(velocities / velocity_scale)
    padding.mul_(obstacle_valid[None, :, None])
    return output


def advance_obstacles(obstacles, velocities, lower, upper, timestep):
    """One linear segment per tick; clamp at a limit and reverse for NEXT tick.

    Unused travel after reaching a limit is discarded (no within-tick bounce).
    That explicit model makes the swept relative segment exact for each tick.
    """
    proposed = obstacles[:, :, :2] + velocities * timestep
    centers = torch.maximum(lower, torch.minimum(upper, proposed))
    reversed_velocity = torch.where(
        (proposed <= lower) | (proposed >= upper), -velocities, velocities,
    )
    return centers, reversed_velocity


def moving_collision_mask(positions, proposed, obstacles, new_centers,
                          obstacle_valid, world_size, robot_radius):
    """Swept circle collision in relative coordinates, including stationary robots."""
    boundary = ((proposed <= robot_radius) | (proposed >= world_size - robot_radius)).any(-1)
    relative = obstacles[:, :, :2] - positions[:, None, :]
    relative_motion = (proposed - positions)[:, None, :] - (new_centers - obstacles[:, :, :2])
    length_sq = relative_motion.square().sum(-1).clamp_min(torch.finfo(positions.dtype).tiny)
    fraction = ((relative * relative_motion).sum(-1) / length_sq).clamp(0.0, 1.0)
    closest = relative - fraction[:, :, None] * relative_motion
    hit = (closest.square().sum(-1) <= (obstacles[:, :, 2] + robot_radius).square())
    return boundary | (hit & obstacle_valid[None, :]).any(-1)


def write_route_observations(output, positions, indices, targets, valid, world_size, count):
    """Normalized progress plus the ordered padded route; all tensors stay local."""
    output[:, 0].copy_(indices / count)
    output[:, 1].fill_(count / valid.shape[0])
    slots = output[:, 2:].view(positions.shape[0], valid.shape[0], 3)
    slots[:, :, :2].copy_(torch.where(
        valid[None, :, None], ((targets if targets.ndim == 3 else targets[None]) - positions[:, None]) / world_size, 0.0,
    ))
    slots[:, :, 2].copy_(valid)
