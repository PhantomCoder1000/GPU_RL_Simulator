"""Batched CPU baseline for correctness and research benchmarks."""

import torch

from gpu_robot_platform.environments.specs import EnvironmentConfig
from gpu_robot_platform.environments.tensor_env import TensorEnvironment


class CPUEnvironment(TensorEnvironment):
    def __init__(
        self, config: EnvironmentConfig | None = None, num_envs: int = 1, *, seed: int = 0,
    ):
        super().__init__(config, num_envs, torch.device("cpu"), seed)
