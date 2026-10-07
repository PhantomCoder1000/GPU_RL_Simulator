"""GPU-primary run configuration. Counts are requests, not capacity promises."""

from dataclasses import dataclass, field
from enum import Enum

from gpu_robot_platform.environments.specs import EnvironmentConfig
from gpu_robot_platform.utils.validation import instance, integer, number, text

SCHEMA_VERSION = 1
TARGET_ENV_COUNTS = (1, 16, 64, 256, 512, 1024, 2048, 4096)


class Backend(str, Enum):
    CUDA = "cuda"
    CPU = "cpu"


class RunPurpose(str, Enum):
    TRAINING = "training"
    VALIDATION = "validation"
    BENCHMARK = "benchmark"


@dataclass(frozen=True)
class DeviceConfig:
    backend: Backend = Backend.CUDA
    index: int | None = 0

    def __post_init__(self) -> None:
        instance("backend", self.backend, Backend)
        if self.backend is Backend.CUDA:
            integer("CUDA device index", self.index)
        elif self.index is not None:
            raise ValueError("CPU device index must be None")


@dataclass(frozen=True)
class PPOConfig:
    rollout_horizon: int = 128
    minibatch_size: int = 1024
    epochs: int = 4
    total_transitions: int = 1_048_576
    learning_rate: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_grad_norm: float = 0.5

    def __post_init__(self) -> None:
        for name in ("rollout_horizon", "minibatch_size", "epochs", "total_transitions"):
            integer(name, getattr(self, name), minimum=1)
        number("learning_rate", self.learning_rate, positive=True)
        number("gamma", self.gamma, minimum=0.0, maximum=1.0)
        number("gae_lambda", self.gae_lambda, minimum=0.0, maximum=1.0)
        number("clip_epsilon", self.clip_epsilon, positive=True, maximum=1.0)
        number("entropy_coefficient", self.entropy_coefficient, minimum=0.0)
        number("value_coefficient", self.value_coefficient, minimum=0.0)
        number("max_grad_norm", self.max_grad_norm, positive=True)


@dataclass(frozen=True)
class EvaluationConfig:
    episodes: int = 100
    interval_updates: int = 10
    success_threshold: float = 0.8
    sustained_evaluations: int = 3

    def __post_init__(self) -> None:
        for name in ("episodes", "interval_updates", "sustained_evaluations"):
            integer(name, getattr(self, name), minimum=1)
        number("success_threshold", self.success_threshold, minimum=0.0, maximum=1.0)


@dataclass(frozen=True)
class BenchmarkConfig:
    environment_counts: tuple[int, ...] = TARGET_ENV_COUNTS
    warmup_batch_steps: int = 256
    measured_batch_steps: int = 2048
    repeats: int = 5
    cpu_threads: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.environment_counts, tuple) or not self.environment_counts:
            raise ValueError("environment_counts must be a nonempty tuple")
        for count in self.environment_counts:
            integer("environment count", count, minimum=1)
        if len(set(self.environment_counts)) != len(self.environment_counts):
            raise ValueError("environment_counts must be unique")
        integer("warmup_batch_steps", self.warmup_batch_steps, minimum=1)
        integer("measured_batch_steps", self.measured_batch_steps, minimum=1)
        integer("repeats", self.repeats, minimum=2)
        if self.cpu_threads is not None:
            integer("cpu_threads", self.cpu_threads, minimum=1)


@dataclass(frozen=True)
class ExperimentConfig:
    schema_version: int = SCHEMA_VERSION
    name: str = "navigation"
    purpose: RunPurpose = RunPurpose.TRAINING
    device: DeviceConfig = field(default_factory=DeviceConfig)
    num_envs: int = 256
    seed: int = 0
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)

    def __post_init__(self) -> None:
        integer("schema_version", self.schema_version, minimum=1)
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {self.schema_version}")
        text("experiment name", self.name)
        instance("purpose", self.purpose, RunPurpose)
        for name, expected in (
            ("device", DeviceConfig), ("environment", EnvironmentConfig),
            ("ppo", PPOConfig), ("evaluation", EvaluationConfig),
            ("benchmark", BenchmarkConfig),
        ):
            instance(name, getattr(self, name), expected)
        integer("num_envs", self.num_envs, minimum=1)
        integer("seed", self.seed)
        if self.seed > 2**63 - 1:
            raise ValueError("seed must be <= 2**63 - 1")
        if self.purpose is RunPurpose.TRAINING:
            if self.device.backend is not Backend.CUDA:
                raise ValueError("training is CUDA-primary; CPU is for validation/benchmarks")
            if self.ppo.minibatch_size > self.rollout_batch_size:
                raise ValueError("minibatch_size exceeds rollout batch size")

    @property
    def rollout_batch_size(self) -> int:
        return self.num_envs * self.ppo.rollout_horizon
