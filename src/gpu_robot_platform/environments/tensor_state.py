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
    obstacle_velocities: torch.Tensor | None = None
    initial_obstacles: torch.Tensor | None = None
    initial_velocities: torch.Tensor | None = None
    obstacle_lower: torch.Tensor | None = None
    obstacle_upper: torch.Tensor | None = None
    route_targets: torch.Tensor | None = None
    route_indices: torch.Tensor | None = None
    padded_route_targets: torch.Tensor | None = None
    route_valid: torch.Tensor | None = None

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
        state = cls(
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
        if config.map.dynamic_obstacles:
            moving = config.map.dynamic_obstacles
            total = count + len(moving)
            obstacles[count:total] = torch.tensor(
                [(o.center.x, o.center.y, o.radius) for o in moving],
                dtype=torch.float32, device=device,
            )
            valid[count:total] = True
            velocity = torch.zeros((m, 2), dtype=torch.float32, device=device)
            velocity[count:total] = torch.tensor(
                [(o.velocity.x, o.velocity.y) for o in moving],
                dtype=torch.float32, device=device,
            )
            lower = obstacles[:, :2].clone()
            upper = lower.clone()
            lower[count:total] = torch.tensor([(o.lower.x, o.lower.y) for o in moving],
                                             dtype=torch.float32, device=device)
            upper[count:total] = torch.tensor([(o.upper.x, o.upper.y) for o in moving],
                                             dtype=torch.float32, device=device)
            state.initial_obstacles = obstacles.clone()
            state.initial_velocities = velocity
            state.obstacles = obstacles.unsqueeze(0).expand(num_envs, -1, -1).clone()
            state.obstacle_velocities = velocity.unsqueeze(0).expand(num_envs, -1, -1).clone()
            state.obstacle_lower, state.obstacle_upper = lower, upper
        if config.route is not None:
            geometry = [(p.x, p.y) for p in config.route.destinations]
            state.route_targets = torch.tensor(geometry, dtype=torch.float32, device=device)
            state.route_indices = torch.zeros(num_envs, dtype=torch.int64, device=device)
            state.padded_route_targets = torch.zeros((config.observations.max_destinations, 2),
                                                     dtype=torch.float32, device=device)
            state.padded_route_targets[:len(geometry)].copy_(state.route_targets)
            state.route_valid = torch.arange(config.observations.max_destinations, device=device) < len(geometry)
        return state
