"""Shared batched implementation; CPU and CUDA wrappers select placement only."""

from math import hypot, sqrt

import torch

from gpu_robot_platform.environments.api import EnvironmentSnapshot, StepResult
from gpu_robot_platform.environments.specs import EnvironmentConfig
from gpu_robot_platform.environments.tensor_kernels import (
    collision_mask, write_observations, advance_obstacles, moving_collision_mask,
    write_route_observations,
)
from gpu_robot_platform.environments.tensor_state import TensorState
from gpu_robot_platform.environments.tensors import EnvironmentTensorLayout, TensorDType, TensorSpec
from gpu_robot_platform.utils.validation import integer


class TensorEnvironment:
    """A single owner manages a whole batch. Returned buffers are borrowed.

    Full-size reset candidates are generated every step to avoid data-dependent
    shapes/host branches. An all-false mask preserves visible simulation state
    but advances the private RNG. CPU and CUDA RNG streams need not match.
    """

    def __init__(
        self, config: EnvironmentConfig | None, num_envs: int,
        device: torch.device, seed: int,
    ):
        self.config = EnvironmentConfig() if config is None else config
        if not isinstance(self.config, EnvironmentConfig):
            raise ValueError("config must be EnvironmentConfig")
        integer("num_envs", num_envs, minimum=1)
        self._device = torch.device(device)
        self._num_envs = num_envs
        self._layout = EnvironmentTensorLayout(
            num_envs, self.config.observations.dimension,
            self.config.observations.max_obstacles,
            include_obstacle_velocity=self.config.observations.include_obstacle_velocity,
            dynamic_obstacles=bool(self.config.map.dynamic_obstacles),
            max_destinations=self.config.observations.max_destinations, per_world_geometry=bool(self.config.episode_layouts),
        )
        self._dynamic = bool(self.config.map.dynamic_obstacles) or bool(self.config.episode_layouts)
        self._route_count = len(self.config.route.destinations) if self.config.route else 0
        self._closed = False
        self.state = TensorState.allocate(self.config, num_envs, self.device)
        self._rng = torch.Generator(device=self.device)
        q = 1.0 / sqrt(2.0)
        self._directions = torch.tensor(
            ((0, 0), (1, 0), (q, q), (0, 1), (-q, q), (-1, 0),
             (-q, -q), (0, -1), (q, -q)),
            dtype=torch.float32, device=self.device,
        )
        self._motion = torch.empty((num_envs, 2), dtype=torch.float32, device=self.device)
        self._start_indices = torch.empty(num_envs, dtype=torch.int64, device=self.device)
        self._target_indices = torch.empty_like(self._start_indices)
        self._start_candidates = torch.empty_like(self.state.robot_positions)
        self._target_candidates = torch.empty_like(self.state.target_positions)
        self._all_reset = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self._result = StepResult(**{
            spec.name: torch.empty(spec.shape, dtype=getattr(torch, spec.dtype.value),
                                   device=self.device)
            for spec in self.layout.step_fields
        })
        self._diagonal = hypot(self.config.map.width, self.config.map.height)
        self._radius_scale = min(self.config.map.width, self.config.map.height)
        self.bank = None
        if self.config.episode_layouts:
            from gpu_robot_platform.environments.layout_bank import TensorLayoutBank
            self.bank = TensorLayoutBank(self.config, num_envs, self.device)
            state = self.state
            state.obstacles = self.bank.obstacles[0].expand(num_envs, -1, -1).clone()
            state.obstacle_velocities = self.bank.velocities[0].expand(num_envs, -1, -1).clone()
            state.obstacle_lower = self.bank.lower[0].expand(num_envs, -1, -1).clone()
            state.obstacle_upper = self.bank.upper[0].expand(num_envs, -1, -1).clone()
            if self._route_count:
                state.route_targets = self.bank.routes[0, 0, :self._route_count].expand(num_envs, -1, -1).clone()
                state.padded_route_targets = self.bank.routes[0, 0].expand(num_envs, -1, -1).clone()
        self.reset(seed)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def layout(self) -> EnvironmentTensorLayout:
        return self._layout

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("environment is closed")

    def _observe(self, output: torch.Tensor) -> torch.Tensor:
        state = self.state
        base_dim = 4 + self.config.observations.slot_size * self.config.observations.max_obstacles
        write_observations(
            output[:, :base_dim], state.robot_positions, state.target_positions,
            state.obstacles, state.obstacle_valid, state.world_size, self._radius_scale,
            slot_size=self.config.observations.slot_size,
            velocities=state.obstacle_velocities, velocity_scale=self.config.robot.speed,
        )
        if self._route_count:
            write_route_observations(
                output[:, base_dim:], state.robot_positions, state.route_indices,
                state.padded_route_targets, state.route_valid, state.world_size, self._route_count,
            )
        return output

    def _route_targets(self):
        indices = self.state.route_indices.clamp(max=self._route_count - 1)
        targets = self.state.route_targets
        if targets.ndim == 3:
            return targets.gather(1, indices[:, None, None].expand(-1, 1, 2)).squeeze(1)
        return targets.index_select(0, indices)

    def set_layout_ids(self, ids):
        """Explicit evaluation/test boundary; values must be valid bank indices."""
        if self.bank is None:
            raise ValueError("environment has no layout bank")
        TensorSpec("layout_ids", (self.num_envs,), TensorDType.INT64).validate(ids, device=self.device)
        self.bank.ids.copy_(ids)
        # Reapply chosen IDs through the ordinary masked reset without sampling.
        self._forced_layout_ids = ids
        self._apply_reset(self._all_reset)
        self._forced_layout_ids = None
        return self._observe(self._result.next_observations)

    def _apply_reset(self, mask: torch.Tensor) -> None:
        state = self.state
        if self.bank is not None:
            self.bank.select(mask, self._rng, getattr(self, "_forced_layout_ids", None))
            self.bank.masked(state.robot_positions, self.bank.starts[:, 0], mask)
            self.bank.masked(state.target_positions, self.bank.targets[:, 0], mask)
            self.bank.masked(state.obstacles, self.bank.obstacles, mask)
            self.bank.masked(state.obstacle_velocities, self.bank.velocities, mask)
            self.bank.masked(state.obstacle_lower, self.bank.lower, mask)
            self.bank.masked(state.obstacle_upper, self.bank.upper, mask)
            if self._route_count:
                self.bank.masked(state.route_targets, self.bank.routes[:, 0, :self._route_count], mask)
                self.bank.masked(state.padded_route_targets, self.bank.routes[:, 0], mask)
                state.route_indices.masked_fill_(mask, 0)
            state.episode_steps.masked_fill_(mask, 0)
            state.running_returns.masked_fill_(mask, 0)
            return
        # out tensors fix placement; these calls generate directly on the device.
        torch.randint(state.start_pool.shape[0], (self.num_envs,),
                      generator=self._rng, out=self._start_indices)
        torch.randint(state.target_pool.shape[0], (self.num_envs,),
                      generator=self._rng, out=self._target_indices)
        torch.index_select(state.start_pool, 0, self._start_indices, out=self._start_candidates)
        torch.index_select(state.target_pool, 0, self._target_indices, out=self._target_candidates)
        if self._route_count:
            state.route_indices.masked_fill_(mask, 0)
            self._target_candidates.copy_(state.route_targets[0].expand_as(self._target_candidates))
        state.robot_positions.copy_(torch.where(
            mask[:, None], self._start_candidates, state.robot_positions
        ))
        state.target_positions.copy_(torch.where(
            mask[:, None], self._target_candidates, state.target_positions
        ))
        state.episode_steps.masked_fill_(mask, 0)
        state.running_returns.masked_fill_(mask, 0.0)
        if self._dynamic:
            state.obstacles.copy_(torch.where(
                mask[:, None, None], state.initial_obstacles, state.obstacles,
            ))
            state.obstacle_velocities.copy_(torch.where(
                mask[:, None, None], state.initial_velocities, state.obstacle_velocities,
            ))

    @torch.no_grad()
    def reset(self, seed: int | None = None) -> torch.Tensor:
        self._check_open()
        if seed is not None:
            integer("seed", seed)
            if seed > 2**63 - 1:
                raise ValueError("seed must be <= 2**63 - 1")
            self._rng.manual_seed(seed)
            if self.bank is not None:
                self.bank.ids.fill_(-1)
        self._apply_reset(self._all_reset)
        return self._observe(self._result.next_observations)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> torch.Tensor:
        self._check_open()
        self.layout.reset_mask.validate(mask, device=self.device)
        self._apply_reset(mask)
        return self._observe(self._result.next_observations)

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> StepResult:
        self._check_open()
        self.layout.actions.validate(actions, device=self.device)
        state, result, config = self.state, self._result, self.config
        previous_distance = torch.linalg.vector_norm(
            state.target_positions - state.robot_positions, dim=-1
        )
        # index_select rejects negative indices rather than wrapping them.
        # Valid [0,8] actions are the API precondition; no host value read here.
        torch.index_select(self._directions, 0, actions, out=self._motion)
        self._motion.mul_(config.robot.speed * config.robot.timestep)
        proposed = state.robot_positions + self._motion
        if self._dynamic:
            centers, velocities = advance_obstacles(
                state.obstacles, state.obstacle_velocities,
                state.obstacle_lower, state.obstacle_upper, config.robot.timestep,
            )
            collision = moving_collision_mask(
                state.robot_positions, proposed, state.obstacles, centers,
                state.obstacle_valid, state.world_size, config.robot.radius,
            )
            state.obstacles[:, :, :2].copy_(centers)
            state.obstacle_velocities.copy_(velocities)
        else:
            collision = collision_mask(
                state.robot_positions, proposed, state.obstacles, state.obstacle_valid,
                state.world_size, config.robot.radius,
            )
        state.robot_positions.copy_(torch.where(
            collision[:, None], state.robot_positions, proposed
        ))
        distance = torch.linalg.vector_norm(
            state.target_positions - state.robot_positions, dim=-1
        )
        arrival = ~collision & (distance <= config.goal_radius)
        if self._route_count:
            arrival = arrival & (state.route_indices < self._route_count)
            result.destination_reached.copy_(arrival)
            state.route_indices.add_(arrival)
            result.success.copy_(arrival & (state.route_indices == self._route_count))
        else:
            result.success.copy_(arrival)
        result.terminated.copy_(collision | result.success)
        state.episode_steps.add_(1)
        result.truncated.copy_(~result.terminated & (state.episode_steps >= config.max_episode_steps))
        reward = config.rewards
        result.rewards.copy_(
            reward.progress_weight * (previous_distance - distance) / self._diagonal
            - reward.step_cost + reward.success_bonus * result.success
            - reward.collision_penalty * collision
        )
        if self._route_count:
            # Both distances above used the OLD target. Switching cannot create progress reward.
            result.rewards.add_(reward.intermediate_bonus * (arrival & ~result.success))
            state.target_positions.copy_(self._route_targets())
        state.running_returns.add_(result.rewards)
        ended = result.terminated | result.truncated
        result.episode_returns.copy_(torch.where(ended, state.running_returns, 0.0))
        result.episode_lengths.copy_(torch.where(ended, state.episode_steps, 0))
        if self._route_count:
            result.episode_destinations_reached.copy_(torch.where(ended, state.route_indices, 0))
        self._observe(result.step_observations)
        self._apply_reset(ended)
        self._observe(result.next_observations)
        return result

    @torch.no_grad()
    def set_state(
        self, robot_positions: torch.Tensor, *, target_positions: torch.Tensor | None = None,
        episode_steps: torch.Tensor | None = None, running_returns: torch.Tensor | None = None,
        route_indices: torch.Tensor | None = None,
    ) -> None:
        """Device-local debug/test loading, outside timed blocks.

        Missing counters are zeroed; missing route_indices preserve progress.
        Route indices must be int64 values in [0, route length]. Geometric/value validity is a caller
        precondition; this method deliberately does not synchronize for it.
        """
        self._check_open()
        if robot_positions is None:
            raise ValueError("robot_positions must be a tensor")
        if self._route_count and target_positions is not None:
            raise ValueError("route targets are derived from route_indices")
        if not self._route_count and route_indices is not None:
            raise ValueError("route_indices require a route")
        fields = (
            ("robot_positions", robot_positions, (self.num_envs, 2), TensorDType.FLOAT32),
            ("target_positions", target_positions, (self.num_envs, 2), TensorDType.FLOAT32),
            ("episode_steps", episode_steps, (self.num_envs,), TensorDType.INT64),
            ("running_returns", running_returns, (self.num_envs,), TensorDType.FLOAT32),
            ("route_indices", route_indices, (self.num_envs,), TensorDType.INT64),
        )
        # Loop over four fields, never over environments. Validate before mutation.
        for name, tensor, shape, dtype in fields:
            if tensor is not None:
                TensorSpec(name, shape, dtype).validate(tensor, device=self.device)
        for name, tensor, _, _ in fields:
            if tensor is not None:
                getattr(self.state, name).copy_(tensor)
        if episode_steps is None:
            self.state.episode_steps.zero_()
        if running_returns is None:
            self.state.running_returns.zero_()
        if self._route_count:
            self.state.target_positions.copy_(self._route_targets())

    def snapshot(self, indices: tuple[int, ...]) -> EnvironmentSnapshot:
        """The only explicit display transfer boundary; never called by step."""
        self._check_open()
        if not isinstance(indices, tuple) or len(set(indices)) != len(indices):
            raise ValueError("indices must be a tuple of unique environment indices")
        for index in indices:
            integer("snapshot index", index)
            if index >= self.num_envs:
                raise ValueError("snapshot index is outside the batch")
        selected = torch.tensor(indices, dtype=torch.int64, device=self.device)
        positions = self.state.robot_positions.index_select(0, selected).detach().cpu().tolist()
        targets = self.state.target_positions.index_select(0, selected).detach().cpu().tolist()
        steps = self.state.episode_steps.index_select(0, selected).detach().cpu().tolist()
        geometry = ()
        progress = ()
        if self._route_count:
            progress = tuple(self.state.route_indices.index_select(0, selected).detach().cpu().tolist())
        if self._dynamic:
            count = len(self.config.map.obstacles) + len(self.config.map.dynamic_obstacles)
            sampled = self.state.obstacles.index_select(0, selected)[:, :count].detach().cpu().tolist()
            geometry = tuple(tuple(tuple(circle) for circle in row) for row in sampled)
        layout_ids = ()
        routes = ()
        starts = ()
        if self.bank is not None:
            layout_ids = tuple(self.bank.ids.index_select(0, selected).cpu().tolist())
            routes = tuple(self.bank.routes.index_select(0, self.bank.ids.index_select(0, selected))[:, 0, :self._route_count].cpu().tolist())
            starts = tuple(self.bank.starts.index_select(0, self.bank.ids.index_select(0, selected))[:, 0].cpu().tolist())
        return EnvironmentSnapshot(
            indices, tuple(map(tuple, positions)), tuple(map(tuple, targets)), tuple(steps),
            obstacle_geometry=geometry,
            route_progress=progress, layout_ids=layout_ids, routes=routes, starts=starts,
        )

    def close(self) -> None:
        self._closed = True
        for name in (
            "state", "_result", "_directions", "_motion", "_start_indices", "_target_indices",
            "_start_candidates", "_target_candidates", "_all_reset", "_rng", "bank",
        ):
            setattr(self, name, None)
