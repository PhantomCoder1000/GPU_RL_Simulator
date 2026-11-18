"""Route transitions bootstrap from the NEW target without clearing GAE."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gpu_robot_platform.application.presentation_config import presentation_config
from gpu_robot_platform.config.codec import load_config
from gpu_robot_platform.config.schema import PPOConfig
from gpu_robot_platform.environments.cpu_env import CPUEnvironment
from gpu_robot_platform.environments.specs import (
    EnvironmentConfig, MapConfig, Point2D, RobotConfig, ObservationConfig, RouteConfig,
)
from gpu_robot_platform.rl.trainer import PPOTrainer
from gpu_robot_platform.rl.network import ActorCritic
from gpu_robot_platform.rl.checkpoint import save_model, load_model, check_model_compatibility
from gpu_robot_platform.rl.cli import build_parser, build_training_config
from gpu_robot_platform.rl.evaluation import evaluate


def task(max_steps=20):
    return EnvironmentConfig(
        map=MapConfig(), robot=RobotConfig(radius=.2, timestep=1),
        observations=ObservationConfig(0, max_destinations=3),
        route=RouteConfig((Point2D(2, 1), Point2D(4, 1), Point2D(6, 1))),
        max_episode_steps=max_steps, goal_radius=.2,
    )


@pytest.mark.parametrize("limit", [20, 1])
def test_trainer_and_gae_use_new_target_at_intermediate_and_timeout(limit):
    env = CPUEnvironment(task(limit), 1)
    try:
        trainer = PPOTrainer(env, PPOConfig(rollout_horizon=2, minibatch_size=2, epochs=1))
        # Controlled actions/critic are TEST FIXTURES only, never production policy hints.
        trainer.model.value = lambda obs: obs[:, 2]
        trainer.model.act = lambda obs: SimpleNamespace(
            actions=torch.ones(1, dtype=torch.int64), log_probs=torch.zeros(1), values=obs[:, 2],
        )
        assert trainer.collect()
        buffer = trainer.rollout
        assert buffer.next_values[0, 0] == pytest.approx(.2)  # old goal's displacement would be zero
        assert not buffer.terminated.any()
        delta = buffer.rewards + .99 * buffer.next_values - buffer.values
        expected = delta[0, 0] if limit == 1 else delta[0, 0] + .99 * .95 * delta[1, 0]
        assert buffer.advantages[0, 0] == pytest.approx(float(expected))
        assert buffer.truncated.all() if limit == 1 else not buffer.truncated.any()
        if limit == 20:
            assert trainer.episode_totals[0] == 0  # intermediate arrival is not an episode
            assert env.state.route_indices[0] == 1 and env.state.episode_steps[0] == 2
            assert trainer.episode_ids[0] == 0
        else:
            assert trainer.episode_totals[6] == 2  # one intermediate goal in each timed-out episode
    finally:
        env.close()


def test_evaluation_counts_only_first_complete_route_episode_per_lane():
    env = CPUEnvironment(task(), 4)
    model = ActorCritic(env.layout.observation_dim)
    # Straight-line route makes this an analytically checkable evaluation fixture.
    model.act = lambda obs, deterministic=True: SimpleNamespace(actions=torch.ones(4, dtype=torch.int64))
    try:
        result = evaluate(model, env, balanced_resets=True)
        assert result["episodes"] == result["successful_episodes"] == 4
        assert result["route_success_rate"] == result["success_rate"] == 1
        assert result["average_destinations_reached"] == 3
        assert result["destination_completion_rate"] == 1
        assert result["average_episode_length"] == 5
    finally:
        env.close()


def test_route_cli_and_checkpoint_roundtrip_reject_legacy_layouts(tmp_path):
    args = build_parser().parse_args(["--scenario", "route", "--eval-interval", "1", "--balanced-evaluation"])
    config, _, validation = build_training_config(args)
    assert validation and config.environment.route and config.environment.episode_layouts
    assert load_config("config/multiple_destinations.json").environment == config.environment
    dim, layout = config.environment.observations.dimension, config.environment.observations.layout_id
    for model in (ActorCritic(68), ActorCritic(100), ActorCritic(dim)):
        with pytest.raises(ValueError):
            check_model_compatibility(model, dim, layout)
    tagged = ActorCritic(dim)
    tagged.observation_layout = "navigation-motion-v2"
    with pytest.raises(ValueError, match="layout"):
        check_model_compatibility(tagged, dim, layout)
    env = CPUEnvironment(config.environment, 1)
    try:
        trainer = PPOTrainer(env, PPOConfig(rollout_horizon=2, minibatch_size=2, epochs=1))
        save_model(trainer.model, tmp_path / "route.pt")
        saved = load_model(tmp_path / "route.pt", "cpu")
        check_model_compatibility(saved, dim, layout)
        with pytest.raises(ValueError):
            check_model_compatibility(saved, 100, "navigation-motion-v2")
        assert trainer.preview()["route_progress"] == 0
    finally:
        env.close()
