"""Explicit device selection. Importing this module does not import torch."""

from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING

from gpu_robot_platform.config.schema import Backend, DeviceConfig

if TYPE_CHECKING:
    import torch


class DeviceUnavailableError(RuntimeError):
    """A requested device is unavailable; no fallback is performed."""


@dataclass(frozen=True)
class CUDADeviceInfo:
    index: int
    name: str
    total_memory_bytes: int
    compute_capability: tuple[int, int]


def _load_torch():
    return import_module("torch")


def resolve_device(config: DeviceConfig) -> "torch.device":
    if not isinstance(config, DeviceConfig):
        raise ValueError("config must be DeviceConfig")
    torch = _load_torch()
    if config.backend is Backend.CPU:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise DeviceUnavailableError(
            "CUDA was requested but is unavailable. No CPU fallback was performed."
        )
    count = torch.cuda.device_count()
    if config.index >= count:
        raise DeviceUnavailableError(
            f"CUDA device {config.index} was requested; available device count is {count}."
        )
    return torch.device("cuda", config.index)


def cuda_device_info(config: DeviceConfig | None = None) -> CUDADeviceInfo:
    """Query hardware only when explicitly called. This is not a capacity test."""
    request = DeviceConfig() if config is None else config
    if not isinstance(request, DeviceConfig):
        raise ValueError("config must be DeviceConfig")
    if request.backend is not Backend.CUDA:
        raise ValueError("cuda_device_info requires a CUDA device request")
    device = resolve_device(request)
    properties = _load_torch().cuda.get_device_properties(device)
    return CUDADeviceInfo(
        index=request.index,
        name=properties.name,
        total_memory_bytes=properties.total_memory,
        compute_capability=(properties.major, properties.minor),
    )
