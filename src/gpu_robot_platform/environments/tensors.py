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

    def __post_init__(self) -> None:
        integer("num_envs", self.num_envs, minimum=1)
        integer("observation_dim", self.observation_dim, minimum=1)
        integer("max_obstacles", self.max_obstacles)
        if type(self.action_count) is not int or self.action_count != 9:
            raise ValueError("version 1 defines exactly nine discrete actions")
        if self.observation_dim != 4 + 4 * self.max_obstacles:
            raise ValueError("observation_dim does not match version 1 obstacle layout")

    @classmethod
    def from_config(cls, config: "ExperimentConfig") -> "EnvironmentTensorLayout":
        observations = config.environment.observations
        return cls(config.num_envs, observations.dimension, observations.max_obstacles)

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
        return (
            TensorSpec("step_observations", (n, d), TensorDType.FLOAT32),
            TensorSpec("next_observations", (n, d), TensorDType.FLOAT32),
            TensorSpec("rewards", (n,), TensorDType.FLOAT32),
            TensorSpec("terminated", (n,), TensorDType.BOOL),
            TensorSpec("truncated", (n,), TensorDType.BOOL),
            TensorSpec("success", (n,), TensorDType.BOOL),
            TensorSpec("episode_returns", (n,), TensorDType.FLOAT32),
            TensorSpec("episode_lengths", (n,), TensorDType.INT64),
        )

    @property
    def state_fields(self) -> tuple[TensorSpec, ...]:
        n, m = self.num_envs, self.max_obstacles
        return (
            TensorSpec("robot_positions", (n, 2), TensorDType.FLOAT32),
            TensorSpec("target_positions", (n, 2), TensorDType.FLOAT32),
            TensorSpec("episode_steps", (n,), TensorDType.INT64),
            TensorSpec("running_returns", (n,), TensorDType.FLOAT32),
            # One immutable map is shared by the batch in version 1.
            TensorSpec("obstacles", (m, 3), TensorDType.FLOAT32),
            TensorSpec("obstacle_valid", (m,), TensorDType.BOOL),
        )
