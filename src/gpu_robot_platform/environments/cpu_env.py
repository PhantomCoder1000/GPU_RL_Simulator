"""Batched CPU baseline for correctness and research benchmarks."""

import torch

from gpu_robot_platform.environments.specs import EnvironmentConfig
from gpu_robot_platform.environments.tensor_env import TensorEnvironment


class CPUEnvironment(TensorEnvironment):
    def __new__(cls, config=None, num_envs=1, **kwargs):
        if isinstance(config, EnvironmentConfig) and config.team is not None:
            from gpu_robot_platform.environments.team_env import TeamEnvironment
            return TeamEnvironment(config, num_envs, torch.device("cpu"), kwargs.get("seed", 0))
        return super().__new__(cls)

    def __init__(
        self, config: EnvironmentConfig | None = None, num_envs: int = 1, *, seed: int = 0,
    ):
        super().__init__(config, num_envs, torch.device("cpu"), seed)
