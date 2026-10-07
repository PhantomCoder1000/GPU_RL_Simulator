"""PPO gradient direction, successful-event accounting and truthful validation."""

from dataclasses import replace

import pytest
import torch

from gpu_robot_platform.application.presentation_config import presentation_environment
from gpu_robot_platform.config.schema import PPOConfig
from gpu_robot_platform.environments.cpu_env import CPUEnvironment
from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
from gpu_robot_platform.rl.evaluation import _initial_observations, evaluate
from gpu_robot_platform.rl.network import ActorCritic
from gpu_robot_platform.rl.ppo import ppo_loss
from gpu_robot_platform.rl.trainer import PPOTrainer
from gpu_robot_platform.rl.validation import evaluation_score, train_with_validation


def test_policy_gradient_increases_positive_advantage_action_probability():
    log_probs = torch.zeros(2, requires_grad=True)
    zeros = torch.zeros(2)
    losses = ppo_loss(
        log_probs, zeros, torch.tensor([1., -1.]), zeros, zeros, zeros,
        value_coefficient=0, entropy_coefficient=0,
    )
    losses.total.backward()
    torch.testing.assert_close(log_probs.grad, torch.tensor([-.5, .5]))


def test_value_gradient_moves_prediction_toward_return():
    values = torch.zeros(1, requires_grad=True)
    zeros = torch.zeros(1)
    loss = ppo_loss(zeros, zeros, zeros, values, torch.tensor([2.]), zeros)
    loss.total.backward()
    torch.testing.assert_close(values.grad, torch.tensor([-1.]))


def test_balanced_evaluation_covers_every_reset_pair_equally():
    config = presentation_environment()
    env = CPUEnvironment(config, 32)
    try:
        observations = _initial_observations(env, 123, True)
        assert observations.shape == (32, 68)
        pairs = torch.cat((env.state.robot_positions, env.state.target_positions), dim=1)
        distinct, counts = torch.unique(pairs, dim=0, return_counts=True)
        assert distinct.shape == (16, 4)
        assert torch.equal(counts, torch.full((16,), 2))
        assert (env.state.episode_steps == 0).all()
        torch.testing.assert_close(
            observations[:, 2:4],
            (env.state.target_positions - env.state.robot_positions) / 6,
        )
    finally:
        env.close()


def test_balanced_evaluation_rejects_incomplete_pair_coverage():
    env = CPUEnvironment(presentation_environment(), 17)
    try:
        with pytest.raises(ValueError, match="multiple"):
            _initial_observations(env, 123, True)
    finally:
        env.close()


def waiting_model(dimension):
    """A deliberately failing unit-test policy; never used by production training."""
    model = ActorCritic(dimension, hidden_size=8)
    with torch.no_grad():
        model.actor.weight.zero_()
        model.actor.bias.zero_()
        model.actor.bias[0] = 100
    return model


def test_waiting_policy_has_zero_success_and_only_first_episode_is_counted():
    config = replace(presentation_environment(), max_episode_steps=3)
    env = CPUEnvironment(config, 16)
    try:
        model = waiting_model(config.observations.dimension)
        metrics = evaluate(model, env, balanced_resets=True)
        assert metrics["successful_episodes"] == 0
        assert metrics["success_rate"] == metrics["collision_rate"] == 0
        assert metrics["truncation_rate"] == 1
        assert metrics["average_episode_length"] == 3
        assert metrics["average_reward"] == pytest.approx(-.03)
    finally:
        env.close()


def test_training_metric_counts_genuine_success_before_auto_reset():
    # Controlled geometry tests event accounting for any sampled action.
    # No successful action is hard-coded and no success flag is injected.
    config = presentation_environment()
    config = replace(config, robot=replace(config.robot, timestep=.01))
    env = CPUEnvironment(config, 4)
    try:
        ppo = PPOConfig(rollout_horizon=1, minibatch_size=4, epochs=1)
        model = ActorCritic(config.observations.dimension, hidden_size=8)
        trainer = PPOTrainer(env, ppo, model=model)
        env.set_state(env.state.target_positions.clone())
        trainer.observations.copy_(env.reset_mask(torch.zeros(4, dtype=torch.bool)))
        metrics = trainer.update()
        assert trainer.rollout.terminated.all() and not trainer.rollout.truncated.any()
        assert metrics["episodes"] == metrics["successful_episodes"] == 4
        assert metrics["success_rate"] == 1
        assert metrics["average_reward"] > 4.9
        assert (env.state.episode_steps == 0).all()
    finally:
        env.close()


def test_best_policy_selection_prioritizes_success_over_shaped_reward():
    success = {"success_rate": .9, "average_reward": 1., "average_episode_length": 12.}
    reward_only = {"success_rate": 0., "average_reward": 100., "average_episode_length": 1.}
    assert evaluation_score(success) > evaluation_score(reward_only)
    with pytest.raises(ValueError):
        evaluation_score({**success, "success_rate": float("nan")})


def test_validation_reports_missed_target_and_reloads_actual_saved_policy(tmp_path):
    config = replace(presentation_environment(), max_episode_steps=2)
    train, evaluation = CPUEnvironment(config, 16), CPUEnvironment(config, 16)
    try:
        model = waiting_model(config.observations.dimension)
        ppo = PPOConfig(rollout_horizon=2, minibatch_size=16, epochs=1, learning_rate=1e-6)
        trainer = PPOTrainer(train, ppo, model=model)
        records = []
        path = tmp_path / "best.pt"
        result = train_with_validation(
            trainer, evaluation, updates=2, eval_interval=1, best_path=path,
            stop_on_target=True, emit=records.append,
        )
        assert [record["update"] for record in records if record["event"] == "evaluation"] == [0, 1, 2]
        assert result["steps"] == 64
        assert result["best_evaluation"]["success_rate"] == 0
        assert not result["target_met"] and not result["validation_passed"]
        assert path.exists() and path.with_suffix(".pt.validation.json").exists()
        assert records[-1]["event"] == "validation_result"
    finally:
        train.close()
        evaluation.close()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_balanced_cuda_evaluation_uses_cuda_observations_and_real_metrics():
    config = replace(presentation_environment(), max_episode_steps=3)
    env = CUDAEnvironment(config, 16)
    try:
        observations = _initial_observations(env, 123, True)
        assert observations.device == env.device
        model = waiting_model(config.observations.dimension).to(env.device)
        assert model.act(observations, deterministic=True).actions.device == env.device
        metrics = evaluate(model, env, balanced_resets=True)
        assert metrics["success_rate"] == 0 and metrics["truncation_rate"] == 1
    finally:
        env.close()
