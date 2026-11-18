"""Reproducible learning settings and fresh-policy CLI guarantees."""

from pathlib import Path

import pytest

from gpu_robot_platform.application.presentation_config import presentation_config
from gpu_robot_platform.benchmarking.scenarios import benchmark_environment
from gpu_robot_platform.config.codec import load_config
from gpu_robot_platform.rl.cli import build_parser, build_training_config

ROOT = Path(__file__).resolve().parents[2]


def test_learning_json_matches_presentation_environment_and_ppo_defaults():
    saved = load_config(ROOT / "config/learning_validation.json")
    presentation = presentation_config()
    assert saved.environment == presentation.environment
    assert saved.ppo == presentation.ppo
    assert saved.evaluation == presentation.evaluation
    assert saved.environment != benchmark_environment()
    assert saved.environment.goal_radius == benchmark_environment().goal_radius
    assert saved.environment.rewards.progress_weight == 8
    assert saved.ppo.entropy_coefficient == .01
    # Preserve the pilot task instead of altering its recorded workload.
    benchmark = benchmark_environment()
    assert len(benchmark.map.obstacles) == 4
    assert benchmark.rewards.progress_weight == 1 and benchmark.rewards.collision_penalty == 10


def test_validation_command_loads_full_settings_and_equal_pair_evaluation():
    args = build_parser().parse_args([
        "--config", str(ROOT / "config/learning_validation.json"),
        "--eval-interval", "4", "--balanced-evaluation",
        "--save-best", "models/presentation_learning_best.pt", "--stop-on-target",
    ])
    config, updates, validation = build_training_config(args)
    assert validation and updates == 512
    assert config.num_envs == 256 and config.ppo.rollout_horizon == 64
    assert config.evaluation.episodes == 128
    assert config.evaluation.episodes % 16 == 0
    assert args.load is None


def test_smoke_defaults_remain_two_updates_and_eight_evaluation_episodes():
    config, updates, validation = build_training_config(build_parser().parse_args([]))
    assert not validation and updates == 2
    assert config.ppo.rollout_horizon == 32 and config.ppo.epochs == 2
    assert config.ppo.minibatch_size == 512 and config.evaluation.episodes == 8


def test_dynamic_cli_configuration_preserves_static_defaults():
    args = build_parser().parse_args(["--scenario", "dynamic", "--updates", "2"])
    dynamic, updates, validation = build_training_config(args)
    assert dynamic.environment.map.dynamic_obstacles
    assert dynamic.environment.observations.dimension == 100
    assert dynamic.environment.goal_radius == presentation_config().environment.goal_radius
    assert not presentation_config().environment.map.dynamic_obstacles


@pytest.mark.parametrize("arguments", [
    ["--save-best", "best.pt", "--load", "old.pt"],
    ["--balanced-evaluation", "--eval-episodes", "17"],
    ["--eval-interval", "0"], ["--num-envs", "0"], ["--updates", "0"],
])
def test_invalid_or_nonfresh_validation_arguments_rejected(arguments):
    args = build_parser().parse_args(arguments)
    with pytest.raises(ValueError):
        build_training_config(args)
