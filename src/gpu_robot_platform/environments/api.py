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
    In route mode success requires the final ordered arrival. destination_reached
    marks this tick's arrival; episode_destinations_reached counts the ended
    episode's ordered arrivals (zero on continuing ticks). Both are None for
    legacy single-destination tasks. Intermediate step_observations already
    contain the newly active target, and no episode boundary is generated.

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
    destination_reached: "torch.Tensor | None" = None
    episode_destinations_reached: "torch.Tensor | None" = None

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
    obstacle_geometry: tuple[tuple[tuple[float, float, float], ...], ...] = ()
    route_progress: tuple[int, ...] = ()
    layout_ids: tuple[int, ...] = ()
    routes: tuple = ()
    starts: tuple = ()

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
        if not isinstance(self.route_progress, tuple):
            raise ValueError("route_progress must be a tuple")
        if self.route_progress and len(self.route_progress) != len(self.indices):
            raise ValueError("route progress length must match selected indices")
        for progress in self.route_progress:
            integer("route progress", progress)
        if not isinstance(self.obstacle_geometry, tuple):
            raise ValueError("snapshot obstacle_geometry must be a tuple")
        if self.obstacle_geometry:
            if len(self.obstacle_geometry) != len(self.indices):
                raise ValueError("snapshot obstacle geometry length must match indices")
            for row in self.obstacle_geometry:
                if not isinstance(row, tuple):
                    raise ValueError("snapshot obstacle row must be a tuple")
                for circle in row:
                    if not isinstance(circle, tuple) or len(circle) != 3:
                        raise ValueError("snapshot circles must be coordinate/radius triples")
                    number("obstacle x", circle[0])
                    number("obstacle y", circle[1])
                    number("obstacle radius", circle[2], positive=True)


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
