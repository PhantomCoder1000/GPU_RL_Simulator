"""Independent scalar oracle: Python geometry and NumPy observations only."""

from dataclasses import dataclass
from math import hypot, sqrt

import numpy as np

from gpu_robot_platform.environments.specs import EnvironmentConfig
from gpu_robot_platform.utils.validation import integer, number


@dataclass(frozen=True)
class ScalarStepResult:
    step_observations: np.ndarray
    next_observations: np.ndarray
    rewards: float
    terminated: bool
    truncated: bool
    success: bool
    episode_returns: float
    episode_lengths: int


class ReferenceEnvironment:
    """One scalar environment, with the same same-step autoreset semantics."""

    def __init__(self, config: EnvironmentConfig | None = None, *, seed: int = 0):
        self.config = EnvironmentConfig() if config is None else config
        if not isinstance(self.config, EnvironmentConfig):
            raise ValueError("config must be EnvironmentConfig")
        self._closed = False
        self.reset(seed)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("environment is closed")

    def reset(self, seed: int | None = None) -> np.ndarray:
        self._check_open()
        if seed is not None:
            integer("seed", seed)
            if seed > 2**63 - 1:
                raise ValueError("seed must be <= 2**63 - 1")
            self._rng = np.random.default_rng(seed)
        self.position = self._choose(self.config.map.start_pool)
        self.target = self._choose(self.config.map.target_pool)
        self.episode_steps = 0
        self.running_return = 0.0
        return self.observations()

    def _choose(self, pool) -> tuple[float, float]:
        point = pool[int(self._rng.integers(len(pool)))]
        return float(point.x), float(point.y)

    def set_state(
        self, position: tuple[float, float], *, target: tuple[float, float] | None = None,
        episode_steps: int = 0, running_return: float = 0.0,
    ) -> None:
        """Explicit deterministic debug/test state; callers supply valid geometry."""
        self._check_open()
        target = self.target if target is None else target
        for name, value in (("position", position), ("target", target)):
            if not isinstance(value, tuple) or len(value) != 2:
                raise ValueError(f"{name} must be a coordinate pair")
            number(name + " x", value[0])
            number(name + " y", value[1])
        integer("episode_steps", episode_steps)
        number("running_return", running_return)
        self.position = tuple(float(x) for x in position)
        self.target = tuple(float(x) for x in target)
        self.episode_steps = episode_steps
        self.running_return = float(running_return)

    def observations(self) -> np.ndarray:
        self._check_open()
        world = self.config.map
        x, y = self.position
        tx, ty = self.target
        result = np.zeros(self.config.observations.dimension, dtype=np.float32)
        result[:4] = (x / world.width, y / world.height,
                      (tx - x) / world.width, (ty - y) / world.height)
        for index, obstacle in enumerate(world.obstacles):
            offset = 4 + 4 * index
            result[offset:offset + 4] = (
                (obstacle.center.x - x) / world.width,
                (obstacle.center.y - y) / world.height,
                obstacle.radius / min(world.width, world.height), 1.0,
            )
        return result

    def _collides(self, proposed: tuple[float, float]) -> bool:
        world, radius = self.config.map, self.config.robot.radius
        px, py = proposed
        if (px <= radius or py <= radius
                or px >= world.width - radius or py >= world.height - radius):
            return True
        x, y = self.position
        dx, dy = px - x, py - y
        length_sq = dx * dx + dy * dy
        for obstacle in world.obstacles:
            ox, oy = obstacle.center.x - x, obstacle.center.y - y
            fraction = 0.0 if length_sq == 0.0 else min(
                1.0, max(0.0, (ox * dx + oy * dy) / length_sq)
            )
            distance = hypot(ox - fraction * dx, oy - fraction * dy)
            if distance <= radius + obstacle.radius:
                return True
        return False

    def step(self, action: int) -> ScalarStepResult:
        self._check_open()
        integer("action", action)
        if action >= 9:
            raise ValueError("action must be in [0, 8]")
        diagonal = 1.0 / sqrt(2.0)
        # Deliberately independent of the tensor implementation's direction table.
        directions = (
            (0.0, 0.0), (1.0, 0.0), (diagonal, diagonal), (0.0, 1.0),
            (-diagonal, diagonal), (-1.0, 0.0), (-diagonal, -diagonal),
            (0.0, -1.0), (diagonal, -diagonal),
        )
        dx, dy = directions[action]
        stride = self.config.robot.speed * self.config.robot.timestep
        proposed = (self.position[0] + stride * dx, self.position[1] + stride * dy)
        previous_distance = hypot(
            self.target[0] - self.position[0], self.target[1] - self.position[1]
        )
        collision = self._collides(proposed)
        if not collision:
            self.position = proposed
        distance = hypot(self.target[0] - self.position[0], self.target[1] - self.position[1])
        success = not collision and distance <= self.config.goal_radius
        self.episode_steps += 1
        terminated = collision or success
        truncated = not terminated and self.episode_steps >= self.config.max_episode_steps
        reward_spec = self.config.rewards
        reward = (
            reward_spec.progress_weight * (previous_distance - distance)
            / hypot(self.config.map.width, self.config.map.height)
            - reward_spec.step_cost
            + (reward_spec.success_bonus if success else 0.0)
            - (reward_spec.collision_penalty if collision else 0.0)
        )
        self.running_return += reward
        final_observation = self.observations()
        ended = terminated or truncated
        episode_return = self.running_return if ended else 0.0
        episode_length = self.episode_steps if ended else 0
        next_observation = self.reset() if ended else final_observation.copy()
        return ScalarStepResult(
            final_observation, next_observation, reward, terminated, truncated,
            success, episode_return, episode_length,
        )

    def close(self) -> None:
        self._closed = True
