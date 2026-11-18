"""Two interacting robots per world; batched device-only transition arithmetic."""
from dataclasses import dataclass
from math import hypot, sqrt
from types import SimpleNamespace

import torch

from gpu_robot_platform.environments.tensor_state import TensorState
from gpu_robot_platform.environments.tensor_kernels import advance_obstacles, moving_collision_mask
from gpu_robot_platform.environments.tensors import TensorSpec, TensorDType, TeamTensorLayout
from gpu_robot_platform.utils.validation import integer


@dataclass(frozen=True)
class TeamStepResult:
    step_observations: torch.Tensor
    next_observations: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    success: torch.Tensor
    episode_returns: torch.Tensor
    episode_lengths: torch.Tensor
    destination_reached: torch.Tensor
    episode_destinations_reached: torch.Tensor
    active: torch.Tensor
    robot_completed: torch.Tensor
    episode_robot_completed: torch.Tensor
    robot_collisions: torch.Tensor
    obstacle_collisions: torch.Tensor


    def validate_metadata(self, layout, *, device):
        for spec in layout.step_fields:
            spec.validate(getattr(self, spec.name), device=device)


class TeamEnvironment:
    """N independent worlds, exactly two physical robots in each. See Stage 3 docs."""
    robots_per_world = 2

    def __init__(self, config, num_envs, device, seed=0):
        integer("num_envs", num_envs, minimum=1)
        self.config, self.num_envs, self.device = config, num_envs, torch.device(device)
        self._closed = False
        n, m, k = num_envs, config.observations.max_obstacles, config.observations.max_destinations
        self.layout = TeamTensorLayout(n, config.observations.dimension, m)
        # Upload shared geometry once using the existing geometry allocator.
        from dataclasses import replace
        geometry_config = replace(config, team=None, episode_layouts=(), observations=replace(
            config.observations, include_other_robot=False, max_destinations=0))
        geometry = TensorState.allocate(geometry_config, n, self.device)
        self.state = SimpleNamespace(
            robot_positions=torch.zeros(n, 2, 2, device=self.device),
            velocities=torch.zeros(n, 2, 2, device=self.device),
            route_indices=torch.zeros(n, 2, dtype=torch.int64, device=self.device),
            episode_steps=torch.zeros(n, dtype=torch.int64, device=self.device),
            running_returns=torch.zeros(n, device=self.device),
            obstacles=geometry.obstacles if geometry.obstacles.ndim == 3 else geometry.obstacles[None].expand(n, -1, -1).clone(),
            obstacle_velocities=(geometry.obstacle_velocities if geometry.obstacle_velocities is not None
                                 else torch.zeros(n, m, 2, device=self.device)),
        )
        # Always store world-local obstacle state, even on static custom maps.
        if self.state.obstacle_velocities.ndim == 2:
            self.state.obstacle_velocities = self.state.obstacle_velocities[None].expand(n, -1, -1).clone()
        self.world_size = geometry.world_size
        self.valid = geometry.obstacle_valid
        self.lower = geometry.obstacle_lower if geometry.obstacle_lower is not None else geometry.obstacles[:, :2]
        self.upper = geometry.obstacle_upper if geometry.obstacle_upper is not None else geometry.obstacles[:, :2]
        self.initial_obstacles = self.state.obstacles.clone()
        self.initial_velocities = self.state.obstacle_velocities.clone()
        self.starts = torch.tensor([(p.x, p.y) for p in config.team.starts], device=self.device)
        self.counts = torch.tensor([len(r.destinations) for r in config.team.routes], device=self.device)
        self.routes = torch.zeros(2, k, 2, device=self.device)
        self.route_valid = torch.arange(k, device=self.device)[None] < self.counts[:, None]
        for robot, route in enumerate(config.team.routes):  # Immutable setup, never worlds.
            self.routes[robot, :len(route.destinations)] = torch.tensor(
                [(p.x, p.y) for p in route.destinations], device=self.device)
        q = 1 / sqrt(2)
        self.directions = torch.tensor(((0,0),(1,0),(q,q),(0,1),(-q,q),(-1,0),(-q,-q),(0,-1),(q,-q)), device=self.device)
        self._robot_indices = torch.arange(2, device=self.device)[None]
        self._all = torch.ones(n, dtype=torch.bool, device=self.device)
        self._diagonal = hypot(config.map.width, config.map.height)
        self.bank = None
        self._rng = torch.Generator(device=self.device)
        if config.episode_layouts:
            from gpu_robot_platform.environments.layout_bank import TensorLayoutBank
            self.bank = TensorLayoutBank(config, n, self.device)
            self.starts = self.bank.starts[0].expand(n, -1, -1).clone()
            self.routes = self.bank.routes[0].expand(n, -1, -1, -1).clone()
            self.lower = self.bank.lower[0].expand(n, -1, -1).clone()
            self.upper = self.bank.upper[0].expand(n, -1, -1).clone()
        self.reset(seed)

    @property
    def active(self):
        return self.state.route_indices < self.counts

    def _check_open(self):
        if self._closed:
            raise RuntimeError("environment is closed")

    def targets(self):
        indices = torch.minimum(self.state.route_indices, self.counts - 1)
        if self.routes.ndim == 4:
            return self.routes.gather(2, indices[:, :, None, None].expand(-1,-1,1,2)).squeeze(2)
        return self.routes[self._robot_indices, indices]

    def observe(self):
        s, c = self.state, self.config
        pos, target = s.robot_positions, self.targets()
        basic = torch.cat((pos / self.world_size, (target - pos) / self.world_size), -1)
        relative = (s.obstacles[:, None, :, :2] - pos[:, :, None]) / self.world_size
        radii = (s.obstacles[:, None, :, 2:3] / min(c.map.width, c.map.height)).expand(-1, 2, -1, -1)
        valid = self.valid[None, None, :, None].expand(self.num_envs, 2, -1, -1)
        obstacle_parts = [relative, radii, valid]
        if c.observations.include_obstacle_velocity:
            obstacle_parts.append((s.obstacle_velocities[:, None] / c.robot.speed).expand(-1, 2, -1, -1))
        obstacles = torch.cat(obstacle_parts, -1) * valid
        waypoints = torch.cat((((self.routes if self.routes.ndim == 4 else self.routes[None]) - pos[:, :, None]) / self.world_size,
                               self.route_valid[None, :, :, None].expand(self.num_envs, -1, -1, -1)), -1)
        waypoints = waypoints * self.route_valid[None, :, :, None]
        progress = torch.stack((s.route_indices / self.counts,
                                (self.counts / c.observations.max_destinations).expand(self.num_envs, -1)), -1)
        # Own last realized velocity, own active flag, other's relative position,
        # other's last realized velocity, other's completion flag.
        other = torch.cat((s.velocities / c.robot.speed, self.active[:, :, None],
                           (pos.flip(1) - pos) / self.world_size,
                           s.velocities.flip(1) / c.robot.speed, (~self.active).flip(1)[:, :, None]), -1)
        return torch.cat((basic, obstacles.flatten(2), progress, waypoints.flatten(2), other), -1)

    def _apply_reset(self, mask):
        s = self.state
        if self.bank is not None:
            self.bank.select(mask, self._rng, getattr(self, "_forced_layout_ids", None))
            self.bank.masked(self.starts, self.bank.starts, mask)
            self.bank.masked(self.routes, self.bank.routes, mask)
            self.bank.masked(self.lower, self.bank.lower, mask)
            self.bank.masked(self.upper, self.bank.upper, mask)
            self.bank.masked(s.obstacles, self.bank.obstacles, mask)
            self.bank.masked(s.obstacle_velocities, self.bank.velocities, mask)
        s.robot_positions.copy_(torch.where(mask[:, None, None], self.starts, s.robot_positions))
        s.velocities.masked_fill_(mask[:, None, None], 0)
        s.route_indices.masked_fill_(mask[:, None], 0)
        s.episode_steps.masked_fill_(mask, 0)
        s.running_returns.masked_fill_(mask, 0)
        if self.bank is None:
            s.obstacles.copy_(torch.where(mask[:, None, None], self.initial_obstacles, s.obstacles))
            s.obstacle_velocities.copy_(torch.where(mask[:, None, None], self.initial_velocities, s.obstacle_velocities))

    @torch.no_grad()
    def reset(self, seed=None):
        self._check_open()
        if seed is not None:
            integer("seed", seed)
            self._rng.manual_seed(seed)
            if self.bank is not None:
                self.bank.ids.fill_(-1)
        self._apply_reset(self._all)
        return self.observe()

    def set_layout_ids(self, ids):
        if self.bank is None:
            raise ValueError("environment has no layout bank")
        TensorSpec("layout_ids", (self.num_envs,), TensorDType.INT64).validate(ids, device=self.device)
        self._forced_layout_ids = ids
        self._apply_reset(self._all)
        self._forced_layout_ids = None
        return self.observe()

    @torch.no_grad()
    def reset_mask(self, mask):
        self._check_open()
        self.layout.reset_mask.validate(mask, device=self.device)
        self._apply_reset(mask)
        return self.observe()

    @torch.no_grad()
    def step(self, actions):
        self._check_open()
        self.layout.actions.validate(actions, device=self.device)
        s, c = self.state, self.config
        active = self.active
        old_target = self.targets()
        old_distance = torch.linalg.vector_norm(old_target - s.robot_positions, dim=-1)
        motion = self.directions.index_select(0, actions.flatten()).reshape(self.num_envs, 2, 2)
        motion = motion * (c.robot.speed * c.robot.timestep) * active[:, :, None]
        proposed = s.robot_positions + motion
        centers, velocities = advance_obstacles(s.obstacles, s.obstacle_velocities, self.lower, self.upper, c.robot.timestep)
        # Flatten the robot axis only for reuse of the existing swept obstacle kernel.
        geometry = s.obstacles[:, None].expand(-1, 2, -1, -1).reshape(self.num_envs * 2, s.obstacles.shape[1], 3)
        new_centers = centers[:, None].expand(-1, 2, -1, -1).reshape(self.num_envs * 2, centers.shape[1], 2)
        obstacle = moving_collision_mask(s.robot_positions.flatten(0,1), proposed.flatten(0,1),
            geometry, new_centers, self.valid, self.world_size, c.robot.radius).reshape(self.num_envs, 2).any(-1)
        # Exactly one unordered pair: no self-pairs or duplicate events.
        relative = s.robot_positions[:, 1] - s.robot_positions[:, 0]
        relative_motion = motion[:, 0] - motion[:, 1]
        fraction = ((relative * relative_motion).sum(-1) /
                    relative_motion.square().sum(-1).clamp_min(torch.finfo(torch.float32).tiny)).clamp(0, 1)
        pair = (relative - fraction[:, None] * relative_motion).square().sum(-1) <= (2 * c.robot.radius) ** 2
        collision = obstacle | pair
        # A world collision rolls back BOTH proposed robot moves. Obstacles advance.
        realized = torch.where(collision[:, None, None], 0., motion)
        s.robot_positions.add_(realized)
        s.velocities.copy_(realized / c.robot.timestep)
        s.obstacles[:, :, :2].copy_(centers)
        s.obstacle_velocities.copy_(velocities)
        distance = torch.linalg.vector_norm(old_target - s.robot_positions, dim=-1)
        arrival = active & ~collision[:, None] & (distance <= c.goal_radius)
        s.route_indices.add_(arrival)
        completed = ~self.active
        newly_completed = active & completed
        success = completed.all(-1) & ~collision
        terminated = collision | success
        s.episode_steps.add_(1)
        truncated = ~terminated & (s.episode_steps >= c.max_episode_steps)
        ended = terminated | truncated
        r = c.rewards
        rewards = active * (r.progress_weight * (old_distance - distance) / self._diagonal - r.step_cost
                             - r.collision_penalty * collision[:, None])
        rewards = rewards + r.success_bonus * newly_completed + r.intermediate_bonus * (arrival & ~newly_completed)
        s.running_returns.add_(rewards.sum(-1))
        step_obs = self.observe()
        result = TeamStepResult(step_obs, step_obs, rewards, terminated, truncated, success,
            torch.where(ended, s.running_returns, 0.), torch.where(ended, s.episode_steps, 0), arrival,
            torch.where(ended[:, None], s.route_indices, 0), active, newly_completed,
            ended[:, None] & completed, pair, obstacle)
        self._apply_reset(ended)
        return TeamStepResult(**{**result.__dict__, "next_observations": self.observe()})

    @torch.no_grad()
    def set_state(self, robot_positions, *, route_indices=None, episode_steps=None, running_returns=None):
        self._check_open()
        fields = (("robot_positions", robot_positions, (self.num_envs,2,2), TensorDType.FLOAT32),
                  ("route_indices", route_indices, (self.num_envs,2), TensorDType.INT64),
                  ("episode_steps", episode_steps, (self.num_envs,), TensorDType.INT64),
                  ("running_returns", running_returns, (self.num_envs,), TensorDType.FLOAT32))
        for name, value, shape, dtype in fields:
            if value is not None:
                TensorSpec(name, shape, dtype).validate(value, device=self.device)
        for name, value, _, _ in fields:
            if value is not None:
                getattr(self.state, name).copy_(value)
        self.state.velocities.zero_()
        if episode_steps is None:
            self.state.episode_steps.zero_()
        if running_returns is None:
            self.state.running_returns.zero_()

    def snapshot(self, indices):
        self._check_open()
        if not isinstance(indices, tuple) or len(set(indices)) != len(indices):
            raise ValueError("snapshot indices must be a unique tuple")
        for i in indices:
            integer("snapshot index", i)
            if i >= self.num_envs:
                raise ValueError("snapshot index outside batch")
        selected = torch.tensor(indices, dtype=torch.int64, device=self.device)
        def copied(tensor):
            return tensor.index_select(0, selected).detach().cpu().tolist()
        positions, targets = copied(self.state.robot_positions), copied(self.targets())
        progress, steps = copied(self.state.route_indices), copied(self.state.episode_steps)
        geometry = copied(self.state.obstacles[:, :len(self.config.map.obstacles) + len(self.config.map.dynamic_obstacles)])
        return SimpleNamespace(indices=indices, robot_positions=tuple(tuple(p[0]) for p in positions),
            target_positions=tuple(tuple(p[0]) for p in targets), episode_steps=tuple(steps),
            obstacle_geometry=tuple(tuple(tuple(c) for c in row) for row in geometry), route_progress=(),
            team_positions=positions, team_targets=targets, team_progress=progress,
            layout_ids=tuple(copied(self.bank.ids)) if self.bank is not None else (),
            routes=copied(self.routes) if self.bank is not None else (),
            starts=copied(self.starts) if self.bank is not None else ())

    def close(self):
        self._closed = True
        self.state = None
