"""Device-local persistent state; host geometry is uploaded only at setup."""

from dataclasses import dataclass

import torch

from gpu_robot_platform.environments.specs import EnvironmentConfig


@dataclass
class TensorState:
    robot_positions: torch.Tensor
    target_positions: torch.Tensor
    episode_steps: torch.Tensor
    running_returns: torch.Tensor
    obstacles: torch.Tensor
    obstacle_valid: torch.Tensor
    start_pool: torch.Tensor
    target_pool: torch.Tensor
    world_size: torch.Tensor

    @classmethod
    def allocate(
        cls, config: EnvironmentConfig, num_envs: int, device: torch.device,
    ) -> "TensorState":
        m = config.observations.max_obstacles
        obstacles = torch.zeros((m, 3), dtype=torch.float32, device=device)
        valid = torch.zeros(m, dtype=torch.bool, device=device)
        count = len(config.map.obstacles)
        if count:
            # This host loop handles immutable map geometry once, not environments.
            geometry = [
                (circle.center.x, circle.center.y, circle.radius)
                for circle in config.map.obstacles
            ]
            obstacles[:count].copy_(torch.tensor(geometry, dtype=torch.float32, device=device))
            valid[:count] = True
        return cls(
            torch.zeros((num_envs, 2), dtype=torch.float32, device=device),
            torch.zeros((num_envs, 2), dtype=torch.float32, device=device),
            torch.zeros(num_envs, dtype=torch.int64, device=device),
            torch.zeros(num_envs, dtype=torch.float32, device=device),
            obstacles, valid,
            torch.tensor([(p.x, p.y) for p in config.map.start_pool],
                         dtype=torch.float32, device=device),
            torch.tensor([(p.x, p.y) for p in config.map.target_pool],
                         dtype=torch.float32, device=device),
            torch.tensor((config.map.width, config.map.height),
                         dtype=torch.float32, device=device),
        )
