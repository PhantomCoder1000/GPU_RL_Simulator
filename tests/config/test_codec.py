import json
from pathlib import Path

import pytest

from gpu_robot_platform.config.codec import (
    config_from_dict, config_to_dict, dumps_config, load_config, loads_config,
)
from gpu_robot_platform.config.schema import Backend, ExperimentConfig, RunPurpose


def test_complete_json_round_trip():
    original = ExperimentConfig()
    assert loads_config(dumps_config(original)) == original
    assert config_to_dict(original)["device"]["backend"] == "cuda"


def test_repository_defaults_match_schema():
    root = Path(__file__).resolve().parents[2]
    assert load_config(root / "config" / "defaults.json") == ExperimentConfig()


def test_cpu_json_does_not_require_a_cuda_index():
    config = config_from_dict({
        "schema_version": 1, "purpose": "validation", "num_envs": 1,
        "device": {"backend": "cpu"},
    })
    assert config.purpose is RunPurpose.VALIDATION
    assert config.device.backend is Backend.CPU
    assert config.device.index is None


def test_nested_geometry_round_trip():
    value = config_to_dict(ExperimentConfig())
    value["environment"]["map"]["obstacles"] = [
        {"center": {"x": 5.0, "y": 5.0}, "radius": 0.75}
    ]
    config = config_from_dict(value)
    assert loads_config(dumps_config(config)) == config
    assert config.environment.map.obstacles[0].center.x == 5.0


@pytest.mark.parametrize("value", [
    {}, [], {"schema_version": 2}, {"schema_version": 1, "typo": 10},
    {"schema_version": 1, "device": {"backend": "automatic"}},
    {"schema_version": 1, "ppo": {"gamma": 0.9, "typo": 1}},
    {"schema_version": 1, "environment": {"map": {"typo": 1}}},
    {"schema_version": 1, "environment": {"map": {"start_pool": {}}}},
    {"schema_version": 1, "environment": {"map": {"start_pool": [{}]}}},
    {"schema_version": 1, "benchmark": {"environment_counts": "1,16"}},
    {"schema_version": 1, "environment": {"robot": None}},
])
def test_malformed_or_unknown_configuration_is_rejected(value):
    with pytest.raises(ValueError):
        config_from_dict(value)


@pytest.mark.parametrize("text", [
    '{"schema_version": 1, "schema_version": 1}',
    '{"schema_version": 1, "ppo": {"gamma": 0.9, "gamma": 0.8}}',
    '{"schema_version": 1, "ppo": {"gamma": NaN}}',
    '{"schema_version": 1, "ppo": {"learning_rate": Infinity}}',
])
def test_ambiguous_or_nonstandard_json_is_rejected(text):
    with pytest.raises(ValueError):
        loads_config(text)


def test_wrong_numeric_type_is_not_coerced():
    with pytest.raises(ValueError):
        loads_config(json.dumps({"schema_version": 1, "num_envs": "256"}))
