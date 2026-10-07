import pytest
import torch

from gpu_robot_platform.config.schema import ExperimentConfig
from gpu_robot_platform.environments.api import StepResult
from gpu_robot_platform.environments.tensors import (
    EnvironmentTensorLayout, TensorDType, TensorSpec,
)


def test_layout_is_derived_from_configuration():
    layout = EnvironmentTensorLayout.from_config(ExperimentConfig())
    assert layout.actions.shape == (256,)
    assert layout.actions.dtype is TensorDType.INT64
    assert layout.observations.shape == (256, 68)
    assert layout.reset_mask.dtype is TensorDType.BOOL
    assert next(s for s in layout.state_fields if s.name == "obstacles").shape == (16, 3)


def test_matching_tensor_metadata_is_accepted():
    spec = TensorSpec("observations", (2, 4), TensorDType.FLOAT32)
    spec.validate(torch.zeros(2, 4), device=torch.device("cpu"))


@pytest.mark.parametrize("tensor", [
    torch.zeros(3, 4), torch.zeros(2, 4, dtype=torch.float64),
    torch.empty(2, 4, device="meta"), [[0.0] * 4] * 2,
])
def test_shape_dtype_device_and_non_tensor_errors(tensor):
    spec = TensorSpec("observations", (2, 4), TensorDType.FLOAT32)
    with pytest.raises(ValueError):
        spec.validate(tensor, device=torch.device("cpu"))


@pytest.mark.parametrize("kwargs", [
    {"shape": (-1,)}, {"shape": (True,)}, {"shape": [1]},
    {"dtype": "float32"}, {"name": ""},
])
def test_invalid_specifications(kwargs):
    values = {"name": "x", "shape": (1,), "dtype": TensorDType.FLOAT32}
    values.update(kwargs)
    with pytest.raises(ValueError):
        TensorSpec(**values)


def test_zero_obstacle_layout_is_supported():
    layout = EnvironmentTensorLayout(2, 4, 0)
    assert next(s for s in layout.state_fields if s.name == "obstacles").shape == (0, 3)
    with pytest.raises(ValueError):
        EnvironmentTensorLayout(2, 5, 0)


def test_step_result_metadata_contract():
    layout = EnvironmentTensorLayout(2, 4, 0)
    tensors = {
        spec.name: torch.zeros(spec.shape, dtype=getattr(torch, spec.dtype.value))
        for spec in layout.step_fields
    }
    result = StepResult(**tensors)
    result.validate_metadata(layout, device=torch.device("cpu"))
    # Pre-reset and next-episode observations must be distinct fields.
    assert result.step_observations is not result.next_observations


@pytest.mark.cuda
def test_cuda_metadata_contract_without_host_transfer():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable; CPU contract tests still apply")
    device = torch.device("cuda", 0)
    spec = TensorSpec("actions", (2,), TensorDType.INT64)
    spec.validate(torch.zeros(2, dtype=torch.int64, device=device), device=device)
