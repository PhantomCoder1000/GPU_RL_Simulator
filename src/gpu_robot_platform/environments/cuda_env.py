"""Primary batched CUDA backend; no CPU fallback or per-step transfers."""

from gpu_robot_platform.config.schema import DeviceConfig
from gpu_robot_platform.environments.specs import EnvironmentConfig
from gpu_robot_platform.environments.tensor_env import TensorEnvironment
from gpu_robot_platform.utils.device import resolve_device


class CUDAEnvironment(TensorEnvironment):
    def __init__(
        self, config: EnvironmentConfig | None = None, num_envs: int = 256,
        *, seed: int = 0, device_index: int = 0,
    ):
        device = resolve_device(DeviceConfig(index=device_index))
        super().__init__(config, num_envs, device, seed)
