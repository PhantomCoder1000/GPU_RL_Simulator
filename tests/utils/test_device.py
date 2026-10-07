from types import SimpleNamespace

import pytest

from gpu_robot_platform.config.schema import Backend, DeviceConfig
from gpu_robot_platform.utils import device as devices


def fake_torch(*, available=True, count=1):
    return SimpleNamespace(
        device=lambda kind, index=None: kind if index is None else f"{kind}:{index}",
        cuda=SimpleNamespace(
            is_available=lambda: available,
            device_count=lambda: count,
            get_device_properties=lambda _: SimpleNamespace(
                name="test GPU", total_memory=1234, major=8, minor=9,
            ),
        ),
    )


def test_default_device_is_explicit_cuda(monkeypatch):
    monkeypatch.setattr(devices, "_load_torch", lambda: fake_torch())
    assert devices.resolve_device(DeviceConfig()) == "cuda:0"


def test_unavailable_cuda_never_silently_falls_back(monkeypatch):
    monkeypatch.setattr(devices, "_load_torch", lambda: fake_torch(available=False))
    with pytest.raises(devices.DeviceUnavailableError, match="No CPU fallback"):
        devices.resolve_device(DeviceConfig())


def test_out_of_range_cuda_device(monkeypatch):
    monkeypatch.setattr(devices, "_load_torch", lambda: fake_torch())
    with pytest.raises(devices.DeviceUnavailableError, match="available device count"):
        devices.resolve_device(DeviceConfig(index=1))


def test_cpu_request_does_not_probe_cuda(monkeypatch):
    monkeypatch.setattr(
        devices, "_load_torch", lambda: SimpleNamespace(device=lambda kind: kind)
    )
    assert devices.resolve_device(DeviceConfig(Backend.CPU, None)) == "cpu"


def test_hardware_information_is_not_a_capacity_claim(monkeypatch):
    monkeypatch.setattr(devices, "_load_torch", lambda: fake_torch())
    info = devices.cuda_device_info()
    assert info.name == "test GPU"
    assert info.total_memory_bytes == 1234
    assert info.compute_capability == (8, 9)


def test_cuda_information_rejects_cpu_request():
    with pytest.raises(ValueError):
        devices.cuda_device_info(DeviceConfig(Backend.CPU, None))


def test_invalid_device_request():
    with pytest.raises(ValueError):
        devices.resolve_device("cuda")
