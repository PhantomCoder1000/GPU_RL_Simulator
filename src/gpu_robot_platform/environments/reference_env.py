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
    destination_reached: bool | None = None
    episode_destinations_reached: int | None = None


class ReferenceEnvironment:
    """One scalar environment, with the same same-step autoreset semantics."""

    def __new__(cls, config=None, *, seed=0):
        if isinstance(config, EnvironmentConfig) and config.team is not None:
            from gpu_robot_platform.environments.team_reference import TeamReferenceEnvironment
            return TeamReferenceEnvironment(config, seed=seed)
        return super().__new__(cls)

    def __init__(self, config: EnvironmentConfig | None = None, *, seed: int = 0):
        self.config = EnvironmentConfig() if config is None else config
        if not isinstance(self.config, EnvironmentConfig):
            raise ValueError("config must be EnvironmentConfig")
        self._closed = False
        self._layout_source = self.config
        self.layout_id = -1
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
        if self._layout_source.episode_layouts:
            count = len(self._layout_source.episode_layouts)
            high = count - count // 4
            if seed is not None:
                self.layout_id = -1
            candidate = int(self._rng.integers(high - 1))
            self.layout_id = candidate + int(candidate >= self.layout_id) if self.layout_id >= 0 else int(self._rng.integers(high))
            self.config = self._layout_source.episode_layouts[self.layout_id]
        self.position = self._choose(self.config.map.start_pool)
        self.target = self._choose(self.config.map.target_pool)
        self.route_index = 0
        if self.config.route:
            point = self.config.route.destinations[0]
            self.target = (point.x, point.y)
        self.episode_steps = 0
        self.running_return = 0.0
        self.dynamic_positions = [(o.center.x, o.center.y) for o in self.config.map.dynamic_obstacles]
        self.dynamic_velocities = [(o.velocity.x, o.velocity.y) for o in self.config.map.dynamic_obstacles]
        return self.observations()

    def set_layout_id(self, index):
        self.layout_id = index
        self.config = self._layout_source.episode_layouts[index]
        self.position = self._choose(self.config.map.start_pool)
        self.target = self._choose(self.config.map.target_pool)
        self.route_index = 0
        if self.config.route:
            point = self.config.route.destinations[0]
            self.target = (point.x, point.y)
        self.episode_steps = 0
        self.running_return = 0.
        self.dynamic_positions = [(o.center.x, o.center.y) for o in self.config.map.dynamic_obstacles]
        self.dynamic_velocities = [(o.velocity.x, o.velocity.y) for o in self.config.map.dynamic_obstacles]
        return self.observations()

    def _choose(self, pool) -> tuple[float, float]:
        point = pool[int(self._rng.integers(len(pool)))]
        return float(point.x), float(point.y)

    def set_state(
        self, position: tuple[float, float], *, target: tuple[float, float] | None = None,
        episode_steps: int = 0, running_return: float = 0.0,
        route_index: int | None = None,
    ) -> None:
        """Explicit deterministic debug/test state; callers supply valid geometry."""
        self._check_open()
        if self.config.route:
            if target is not None:
                raise ValueError("route target is derived from route_index")
            if route_index is not None:
                integer("route_index", route_index)
                if route_index > len(self.config.route.destinations):
                    raise ValueError("route_index exceeds route length")
            route_index = self.route_index if route_index is None else route_index
            point = self.config.route.destinations[min(route_index, len(self.config.route.destinations) - 1)]
            target = (point.x, point.y)
        elif route_index is not None:
            raise ValueError("route_index requires a route")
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
        if route_index is not None:
            self.route_index = route_index

    def observations(self) -> np.ndarray:
        self._check_open()
        world = self.config.map
        x, y = self.position
        tx, ty = self.target
        result = np.zeros(self.config.observations.dimension, dtype=np.float32)
        result[:4] = (x / world.width, y / world.height,
                      (tx - x) / world.width, (ty - y) / world.height)
        for index, obstacle in enumerate(world.obstacles):
            offset = 4 + self.config.observations.slot_size * index
            result[offset:offset + 4] = (
                (obstacle.center.x - x) / world.width,
                (obstacle.center.y - y) / world.height,
                obstacle.radius / min(world.width, world.height), 1.0,
            )
        for index, obstacle in enumerate(world.dynamic_obstacles):
            ox, oy = self.dynamic_positions[index]
            vx, vy = self.dynamic_velocities[index]
            offset = 4 + self.config.observations.slot_size * (len(world.obstacles) + index)
            result[offset:offset + 6] = (
                (ox - x) / world.width, (oy - y) / world.height,
                obstacle.radius / min(world.width, world.height), 1.0,
                vx / self.config.robot.speed, vy / self.config.robot.speed,
            )
        if self.config.route:
            count = len(self.config.route.destinations)
            offset = 4 + self.config.observations.slot_size * self.config.observations.max_obstacles
            result[offset:offset + 2] = (self.route_index / count,
                                        count / self.config.observations.max_destinations)
            for index, point in enumerate(self.config.route.destinations):
                slot = offset + 2 + index * 3
                result[slot:slot + 3] = ((point.x - x) / world.width,
                                       (point.y - y) / world.height, 1.0)
        return result

    def _advance_dynamic(self):
        """Independent scalar movement, one linear segment and end-of-tick reversal."""
        previous = list(self.dynamic_positions)
        for index, obstacle in enumerate(self.config.map.dynamic_obstacles):
            x, y = self.dynamic_positions[index]
            vx, vy = self.dynamic_velocities[index]
            px, py = x + vx * self.config.robot.timestep, y + vy * self.config.robot.timestep
            self.dynamic_positions[index] = (
                min(obstacle.upper.x, max(obstacle.lower.x, px)),
                min(obstacle.upper.y, max(obstacle.lower.y, py)),
            )
            self.dynamic_velocities[index] = (
                -vx if px <= obstacle.lower.x or px >= obstacle.upper.x else vx,
                -vy if py <= obstacle.lower.y or py >= obstacle.upper.y else vy,
            )
        return previous

    def _dynamic_collision(self, proposed, previous):
        for index, obstacle in enumerate(self.config.map.dynamic_obstacles):
            old, new = previous[index], self.dynamic_positions[index]
            rx, ry = old[0] - self.position[0], old[1] - self.position[1]
            dx = proposed[0] - self.position[0] - (new[0] - old[0])
            dy = proposed[1] - self.position[1] - (new[1] - old[1])
            norm = dx * dx + dy * dy
            fraction = 0.0 if norm == 0 else min(1.0, max(0.0, (rx * dx + ry * dy) / norm))
            if hypot(rx - fraction * dx, ry - fraction * dy) <= self.config.robot.radius + obstacle.radius:
                return True
        return False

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
        previous_obstacles = self._advance_dynamic()
        collision = self._collides(proposed) or self._dynamic_collision(proposed, previous_obstacles)
        if not collision:
            self.position = proposed
        distance = hypot(self.target[0] - self.position[0], self.target[1] - self.position[1])
        arrival = not collision and distance <= self.config.goal_radius
        if self.config.route:
            arrival = arrival and self.route_index < len(self.config.route.destinations)
            self.route_index += int(arrival)
            success = arrival and self.route_index == len(self.config.route.destinations)
        else:
            success = arrival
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
        if self.config.route:
            reward += reward_spec.intermediate_bonus if arrival and not success else 0.0
            point = self.config.route.destinations[min(self.route_index, len(self.config.route.destinations) - 1)]
            self.target = (point.x, point.y)
        self.running_return += reward
        final_observation = self.observations()
        ended = terminated or truncated
        episode_return = self.running_return if ended else 0.0
        episode_length = self.episode_steps if ended else 0
        destinations_reached = self.route_index if ended else 0
        next_observation = self.reset() if ended else final_observation.copy()
        return ScalarStepResult(
            final_observation, next_observation, reward, terminated, truncated,
            success, episode_return, episode_length,
            arrival if self.config.route else None,
            destinations_reached if self.config.route else None,
        )

    def close(self) -> None:
        self._closed = True
