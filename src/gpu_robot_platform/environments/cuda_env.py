"""Primary batched CUDA backend; no CPU fallback or per-step transfers."""

from gpu_robot_platform.config.schema import DeviceConfig
from gpu_robot_platform.environments.specs import EnvironmentConfig
from gpu_robot_platform.environments.tensor_env import TensorEnvironment
from gpu_robot_platform.utils.device import resolve_device


class CUDAEnvironment(TensorEnvironment):
    def __new__(cls, config=None, num_envs=256, **kwargs):
        if isinstance(config, EnvironmentConfig) and config.team is not None:
            from gpu_robot_platform.environments.team_env import TeamEnvironment
            return TeamEnvironment(config, num_envs, resolve_device(DeviceConfig(index=kwargs.get("device_index", 0))), kwargs.get("seed", 0))
        return super().__new__(cls)

    def __init__(
        self, config: EnvironmentConfig | None = None, num_envs: int = 256,
        *, seed: int = 0, device_index: int = 0,
    ):
        device = resolve_device(DeviceConfig(index=device_index))
        super().__init__(config, num_envs, device, seed)
