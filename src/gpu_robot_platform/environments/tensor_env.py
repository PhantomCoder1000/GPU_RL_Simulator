"""Shared batched implementation; CPU and CUDA wrappers select placement only."""

from math import hypot, sqrt

import torch

from gpu_robot_platform.environments.api import EnvironmentSnapshot, StepResult
from gpu_robot_platform.environments.specs import EnvironmentConfig
from gpu_robot_platform.environments.tensor_kernels import collision_mask, write_observations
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
        )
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
        return write_observations(
            output, state.robot_positions, state.target_positions,
            state.obstacles, state.obstacle_valid, state.world_size, self._radius_scale,
        )

    def _apply_reset(self, mask: torch.Tensor) -> None:
        state = self.state
        # out tensors fix placement; these calls generate directly on the device.
        torch.randint(state.start_pool.shape[0], (self.num_envs,),
                      generator=self._rng, out=self._start_indices)
        torch.randint(state.target_pool.shape[0], (self.num_envs,),
                      generator=self._rng, out=self._target_indices)
        torch.index_select(state.start_pool, 0, self._start_indices, out=self._start_candidates)
        torch.index_select(state.target_pool, 0, self._target_indices, out=self._target_candidates)
        state.robot_positions.copy_(torch.where(
            mask[:, None], self._start_candidates, state.robot_positions
        ))
        state.target_positions.copy_(torch.where(
            mask[:, None], self._target_candidates, state.target_positions
        ))
        state.episode_steps.masked_fill_(mask, 0)
        state.running_returns.masked_fill_(mask, 0.0)

    @torch.no_grad()
    def reset(self, seed: int | None = None) -> torch.Tensor:
        self._check_open()
        if seed is not None:
            integer("seed", seed)
            if seed > 2**63 - 1:
                raise ValueError("seed must be <= 2**63 - 1")
            self._rng.manual_seed(seed)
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
        result.success.copy_(~collision & (distance <= config.goal_radius))
        result.terminated.copy_(collision | result.success)
        state.episode_steps.add_(1)
        result.truncated.copy_(~result.terminated & (state.episode_steps >= config.max_episode_steps))
        reward = config.rewards
        result.rewards.copy_(
            reward.progress_weight * (previous_distance - distance) / self._diagonal
            - reward.step_cost + reward.success_bonus * result.success
            - reward.collision_penalty * collision
        )
        state.running_returns.add_(result.rewards)
        ended = result.terminated | result.truncated
        result.episode_returns.copy_(torch.where(ended, state.running_returns, 0.0))
        result.episode_lengths.copy_(torch.where(ended, state.episode_steps, 0))
        self._observe(result.step_observations)
        self._apply_reset(ended)
        self._observe(result.next_observations)
        return result

    @torch.no_grad()
    def set_state(
        self, robot_positions: torch.Tensor, *, target_positions: torch.Tensor | None = None,
        episode_steps: torch.Tensor | None = None, running_returns: torch.Tensor | None = None,
    ) -> None:
        """Device-local debug/test loading, outside timed blocks.

        Missing counters are zeroed. Geometric/value validity is a caller
        precondition; this method deliberately does not synchronize for it.
        """
        self._check_open()
        if robot_positions is None:
            raise ValueError("robot_positions must be a tensor")
        fields = (
            ("robot_positions", robot_positions, (self.num_envs, 2), TensorDType.FLOAT32),
            ("target_positions", target_positions, (self.num_envs, 2), TensorDType.FLOAT32),
            ("episode_steps", episode_steps, (self.num_envs,), TensorDType.INT64),
            ("running_returns", running_returns, (self.num_envs,), TensorDType.FLOAT32),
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
        return EnvironmentSnapshot(
            indices, tuple(map(tuple, positions)), tuple(map(tuple, targets)), tuple(steps),
        )

    def close(self) -> None:
        self._closed = True
        for name in (
            "state", "_result", "_directions", "_motion", "_start_indices", "_target_indices",
            "_start_candidates", "_target_candidates", "_all_reset", "_rng",
        ):
            setattr(self, name, None)
