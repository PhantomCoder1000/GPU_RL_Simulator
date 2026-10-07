"""Compatible CPU/CUDA environment contracts, shared by the simulation backends."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from gpu_robot_platform.environments.tensors import EnvironmentTensorLayout

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class StepResult:
    """Fixed-size batch result.

    step_observations describe transitions before automatic reset.
    next_observations describe the states after automatic reset.
    Episode returns/lengths are valid only where terminated | truncated.
    success is true only for a successfully terminated transition.

    Frozen prevents field reassignment; it does not make tensors immutable.
    Results may borrow backend buffers until the next mutating API call.
    Consumers must copy transitions into owned rollout storage before then.
    """

    step_observations: "torch.Tensor"
    next_observations: "torch.Tensor"
    rewards: "torch.Tensor"
    terminated: "torch.Tensor"
    truncated: "torch.Tensor"
    success: "torch.Tensor"
    episode_returns: "torch.Tensor"
    episode_lengths: "torch.Tensor"

    def validate_metadata(
        self, layout: EnvironmentTensorLayout, *, device: "torch.device"
    ) -> None:
        for spec in layout.step_fields:
            spec.validate(getattr(self, spec.name), device=device)


@dataclass(frozen=True)
class EnvironmentSnapshot:
    """CPU-only selected display data, copied at an explicit transfer boundary."""

    indices: tuple[int, ...]
    robot_positions: tuple[tuple[float, float], ...]
    target_positions: tuple[tuple[float, float], ...]
    episode_steps: tuple[int, ...]

    def __post_init__(self) -> None:
        from gpu_robot_platform.utils.validation import integer, number

        for name in ("indices", "robot_positions", "target_positions", "episode_steps"):
            if not isinstance(getattr(self, name), tuple):
                raise ValueError(f"{name} must be a tuple")
        if not (len(self.indices) == len(self.robot_positions)
                == len(self.target_positions) == len(self.episode_steps)):
            raise ValueError("snapshot fields must have matching lengths")
        for index in self.indices:
            integer("snapshot index", index)
        if len(set(self.indices)) != len(self.indices):
            raise ValueError("snapshot indices must be unique")
        for position in self.robot_positions + self.target_positions:
            if not isinstance(position, tuple) or len(position) != 2:
                raise ValueError("snapshot positions must be coordinate pairs")
            number("snapshot x", position[0])
            number("snapshot y", position[1])
        for step in self.episode_steps:
            integer("snapshot episode step", step)


@runtime_checkable
class BatchedEnvironment(Protocol):
    """All compute tensors live on device; CPU tensors are not auto-uploaded.

    step() advances every environment, then automatically resets ended ones.
    True termination wins over time-limit truncation if both events occur.
    reset_mask() uses a same-device [N] bool mask and returns full observations.
    reset(seed) seeds at an explicit reset boundary, never on every step.
    Metadata validation can be enabled in debug mode, outside timing blocks.
    """

    @property
    def device(self) -> "torch.device": ...

    @property
    def num_envs(self) -> int: ...

    @property
    def layout(self) -> EnvironmentTensorLayout: ...

    def reset(self, seed: int | None = None) -> "torch.Tensor": ...

    def reset_mask(self, mask: "torch.Tensor") -> "torch.Tensor": ...

    def step(self, actions: "torch.Tensor") -> StepResult: ...

    def snapshot(self, indices: tuple[int, ...]) -> EnvironmentSnapshot: ...

    def close(self) -> None: ...
