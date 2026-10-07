from dataclasses import FrozenInstanceError, replace

import pytest

from gpu_robot_platform.config.schema import (
    Backend, BenchmarkConfig, DeviceConfig, EvaluationConfig, ExperimentConfig,
    PPOConfig, RunPurpose, TARGET_ENV_COUNTS,
)


def test_defaults_are_gpu_primary():
    config = ExperimentConfig()
    assert config.device == DeviceConfig(Backend.CUDA, 0)
    assert config.purpose is RunPurpose.TRAINING
    assert config.rollout_batch_size == 256 * 128


def test_configuration_is_frozen():
    with pytest.raises(FrozenInstanceError):
        ExperimentConfig().num_envs = 16


@pytest.mark.parametrize("purpose", [RunPurpose.VALIDATION, RunPurpose.BENCHMARK])
def test_cpu_is_explicitly_allowed_for_research_baselines(purpose):
    config = ExperimentConfig(
        purpose=purpose, device=DeviceConfig(Backend.CPU, None), num_envs=1
    )
    assert config.device.backend is Backend.CPU


def test_cpu_is_not_a_training_architecture():
    with pytest.raises(ValueError, match="CUDA-primary"):
        ExperimentConfig(device=DeviceConfig(Backend.CPU, None))


@pytest.mark.parametrize("kwargs", [
    {"num_envs": 0}, {"num_envs": True}, {"num_envs": 1.5},
    {"seed": -1}, {"seed": 2**63}, {"schema_version": True},
    {"schema_version": 2}, {"name": " "}, {"purpose": "training"},
    {"environment": None}, {"ppo": {}},
])
def test_invalid_experiments_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ExperimentConfig(**kwargs)


def test_training_minibatch_cannot_exceed_rollout():
    with pytest.raises(ValueError, match="minibatch_size"):
        ExperimentConfig(num_envs=1)
    assert ExperimentConfig(num_envs=1, ppo=PPOConfig(minibatch_size=64)).num_envs == 1


@pytest.mark.parametrize("kwargs", [
    {"backend": "cuda"}, {"index": -1}, {"index": True}, {"index": None},
    {"backend": Backend.CPU, "index": 0},
])
def test_invalid_devices_are_rejected(kwargs):
    with pytest.raises(ValueError):
        DeviceConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"gamma": 1.1}, {"gamma": -0.1}, {"gae_lambda": float("nan")},
    {"learning_rate": 0}, {"learning_rate": float("inf")},
    {"clip_epsilon": 0}, {"epochs": False}, {"minibatch_size": -1},
    {"entropy_coefficient": -1}, {"max_grad_norm": 0},
])
def test_invalid_ppo_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        PPOConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"environment_counts": ()}, {"environment_counts": (1, 1)},
    {"environment_counts": (0,)}, {"environment_counts": [1, 16]},
    {"warmup_batch_steps": 0}, {"measured_batch_steps": 0},
    {"repeats": 1}, {"cpu_threads": 0},
])
def test_invalid_benchmark_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        BenchmarkConfig(**kwargs)


def test_counts_are_targets_not_capacity_constraints():
    assert BenchmarkConfig().environment_counts == TARGET_ENV_COUNTS
    assert BenchmarkConfig(environment_counts=(32, 8192)).environment_counts == (32, 8192)
    assert replace(ExperimentConfig(), num_envs=4096).num_envs == 4096


def test_invalid_evaluation_threshold():
    with pytest.raises(ValueError):
        EvaluationConfig(success_threshold=1.01)
