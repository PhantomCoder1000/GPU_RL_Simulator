"""Fixed-shape tensor specifications. Validation inspects metadata only."""

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from gpu_robot_platform.utils.validation import instance, integer, text

if TYPE_CHECKING:
    import torch
    from gpu_robot_platform.config.schema import ExperimentConfig


class TensorDType(str, Enum):
    FLOAT32 = "float32"
    INT64 = "int64"
    BOOL = "bool"


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: TensorDType

    def __post_init__(self) -> None:
        text("tensor name", self.name)
        if not isinstance(self.shape, tuple):
            raise ValueError("tensor shape must be a tuple")
        for dimension in self.shape:
            integer("tensor dimension", dimension)
        instance("dtype", self.dtype, TensorDType)

    def validate(self, tensor: "torch.Tensor", *, device: "torch.device") -> None:
        """No value reductions, transfers, or CUDA synchronization are performed."""
        import torch

        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{self.name} must be a torch.Tensor")
        if tuple(tensor.shape) != self.shape:
            raise ValueError(f"{self.name}: expected shape {self.shape}, got {tuple(tensor.shape)}")
        if tensor.dtype != getattr(torch, self.dtype.value):
            raise ValueError(f"{self.name}: expected dtype {self.dtype.value}")
        expected = torch.device(device)
        if tensor.device.type != expected.type or (
            expected.index is not None and tensor.device.index != expected.index
        ):
            raise ValueError(f"{self.name}: expected device {expected}, got {tensor.device}")


@dataclass(frozen=True)
class EnvironmentTensorLayout:
    num_envs: int
    observation_dim: int
    max_obstacles: int
    action_count: int = 9
    include_obstacle_velocity: bool = False
    dynamic_obstacles: bool = False
    max_destinations: int = 0
    per_world_geometry: bool = False

    def __post_init__(self) -> None:
        integer("num_envs", self.num_envs, minimum=1)
        integer("observation_dim", self.observation_dim, minimum=1)
        integer("max_obstacles", self.max_obstacles)
        integer("max_destinations", self.max_destinations)
        if type(self.action_count) is not int or self.action_count != 9:
            raise ValueError("version 1 defines exactly nine discrete actions")
        if (type(self.include_obstacle_velocity) is not bool
                or type(self.dynamic_obstacles) is not bool):
            raise ValueError("layout flags must be bool")
        if self.dynamic_obstacles and not self.include_obstacle_velocity:
            raise ValueError("dynamic layout requires velocities")
        route_size = 2 + 3 * self.max_destinations if self.max_destinations else 0
        if self.observation_dim != 4 + (6 if self.include_obstacle_velocity else 4) * self.max_obstacles + route_size:
            raise ValueError("observation_dim does not match the selected obstacle layout")

    @classmethod
    def from_config(cls, config: "ExperimentConfig") -> "EnvironmentTensorLayout":
        observations = config.environment.observations
        if config.environment.team:
            return TeamTensorLayout(config.num_envs, observations.dimension, observations.max_obstacles)
        return cls(config.num_envs, observations.dimension, observations.max_obstacles,
                   include_obstacle_velocity=observations.include_obstacle_velocity,
                   dynamic_obstacles=bool(config.environment.map.dynamic_obstacles),
                   max_destinations=observations.max_destinations, per_world_geometry=bool(config.environment.episode_layouts))

    @property
    def actions(self) -> TensorSpec:
        return TensorSpec("actions", (self.num_envs,), TensorDType.INT64)

    @property
    def observations(self) -> TensorSpec:
        return TensorSpec(
            "observations", (self.num_envs, self.observation_dim), TensorDType.FLOAT32
        )

    @property
    def reset_mask(self) -> TensorSpec:
        return TensorSpec("reset_mask", (self.num_envs,), TensorDType.BOOL)

    @property
    def step_fields(self) -> tuple[TensorSpec, ...]:
        n, d = self.num_envs, self.observation_dim
        common = (
            TensorSpec("step_observations", (n, d), TensorDType.FLOAT32),
            TensorSpec("next_observations", (n, d), TensorDType.FLOAT32),
            TensorSpec("rewards", (n,), TensorDType.FLOAT32),
            TensorSpec("terminated", (n,), TensorDType.BOOL),
            TensorSpec("truncated", (n,), TensorDType.BOOL),
            TensorSpec("success", (n,), TensorDType.BOOL),
            TensorSpec("episode_returns", (n,), TensorDType.FLOAT32),
            TensorSpec("episode_lengths", (n,), TensorDType.INT64),
        )
        return common + ((TensorSpec("destination_reached", (n,), TensorDType.BOOL),
                          TensorSpec("episode_destinations_reached", (n,), TensorDType.INT64))
                         if self.max_destinations else ())

    @property
    def state_fields(self) -> tuple[TensorSpec, ...]:
        n, m = self.num_envs, self.max_obstacles
        common = (
            TensorSpec("robot_positions", (n, 2), TensorDType.FLOAT32),
            TensorSpec("target_positions", (n, 2), TensorDType.FLOAT32),
            TensorSpec("episode_steps", (n,), TensorDType.INT64),
            TensorSpec("running_returns", (n,), TensorDType.FLOAT32),
            # Static maps share geometry; moving maps own geometry per lane.
            TensorSpec("obstacles", (n, m, 3) if self.dynamic_obstacles or self.per_world_geometry else (m, 3), TensorDType.FLOAT32),
            TensorSpec("obstacle_valid", (m,), TensorDType.BOOL),
        )
        dynamic = ((TensorSpec("obstacle_velocities", (n, m, 2), TensorDType.FLOAT32),)
                   if self.dynamic_obstacles or self.per_world_geometry else ())
        route = ((TensorSpec("route_indices", (n,), TensorDType.INT64),)
                 if self.max_destinations else ())
        return common + dynamic + route


@dataclass(frozen=True)
class TeamTensorLayout:
    """World-major layout. Episode flags are per world; policy fields per robot."""
    num_envs: int
    observation_dim: int
    max_obstacles: int
    robots_per_world: int = 2
    action_count: int = 9

    @property
    def actions(self):
        return TensorSpec("actions", (self.num_envs, 2), TensorDType.INT64)

    @property
    def observations(self):
        return TensorSpec("observations", (self.num_envs, 2, self.observation_dim), TensorDType.FLOAT32)

    @property
    def reset_mask(self):
        return TensorSpec("reset_mask", (self.num_envs,), TensorDType.BOOL)

    @property
    def step_fields(self):
        n, d = self.num_envs, self.observation_dim
        return tuple(TensorSpec(name, shape, dtype) for name, shape, dtype in (
            ("step_observations", (n,2,d), TensorDType.FLOAT32),
            ("next_observations", (n,2,d), TensorDType.FLOAT32),
            ("rewards", (n,2), TensorDType.FLOAT32),
            ("terminated", (n,), TensorDType.BOOL), ("truncated", (n,), TensorDType.BOOL),
            ("success", (n,), TensorDType.BOOL), ("episode_returns", (n,), TensorDType.FLOAT32),
            ("episode_lengths", (n,), TensorDType.INT64),
            ("destination_reached", (n,2), TensorDType.BOOL),
            ("episode_destinations_reached", (n,2), TensorDType.INT64),
            ("active", (n,2), TensorDType.BOOL), ("robot_completed", (n,2), TensorDType.BOOL),
            ("episode_robot_completed", (n,2), TensorDType.BOOL),
            ("robot_collisions", (n,), TensorDType.BOOL), ("obstacle_collisions", (n,), TensorDType.BOOL)))

    @property
    def state_fields(self):
        n, m = self.num_envs, self.max_obstacles
        return tuple(TensorSpec(name, shape, dtype) for name, shape, dtype in (
            ("robot_positions", (n,2,2), TensorDType.FLOAT32),
            ("velocities", (n,2,2), TensorDType.FLOAT32),
            ("route_indices", (n,2), TensorDType.INT64),
            ("episode_steps", (n,), TensorDType.INT64),
            ("running_returns", (n,), TensorDType.FLOAT32),
            ("obstacles", (n,m,3), TensorDType.FLOAT32),
            ("obstacle_velocities", (n,m,2), TensorDType.FLOAT32)))
