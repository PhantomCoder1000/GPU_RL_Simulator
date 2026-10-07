"""Real CPU training validates PPO; CUDA tests validate the primary pipeline."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from gpu_robot_platform.config.schema import PPOConfig
from gpu_robot_platform.environments.cpu_env import CPUEnvironment
from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
from gpu_robot_platform.environments.specs import EnvironmentConfig, MapConfig, Point2D
from gpu_robot_platform.rl.checkpoint import load_model, save_model
from gpu_robot_platform.rl.evaluation import evaluate
from gpu_robot_platform.rl.network import ActorCritic, PolicyOutput
from gpu_robot_platform.rl.ppo import ppo_loss
from gpu_robot_platform.rl.trainer import PPOTrainer


def task():
    return replace(EnvironmentConfig(), max_episode_steps=3)


def settings():
    return PPOConfig(rollout_horizon=4, minibatch_size=8, epochs=2, total_transitions=16)


def test_clipped_loss_matches_hand_calculation_and_is_finite():
    old = torch.zeros(2)
    new = torch.log(torch.tensor([1.5, .5])).requires_grad_()
    losses = ppo_loss(
        new, old, torch.tensor([1., -1.]), torch.tensor([1., 3.]),
        torch.tensor([2., 1.]), torch.tensor([.4, .6]),
        clip_epsilon=.2, value_coefficient=.5, entropy_coefficient=.01,
    )
    # min(1.5,1.2)=1.2; min(-.5,-.8)=-.8 -> policy=-.2
    assert losses.policy.detach().item() == pytest.approx(-.2)
    assert losses.value.detach().item() == pytest.approx(1.25)
    assert losses.total.detach().item() == pytest.approx(.42)
    losses.total.backward()
    assert torch.isfinite(new.grad).all()


def test_real_optimizer_update_and_owned_rollout():
    env = CPUEnvironment(task(), 4)
    try:
        model = ActorCritic(env.config.observations.dimension, hidden_size=16)
        trainer = PPOTrainer(env, settings(), model=model)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        metrics = trainer.update()
        assert metrics["steps"] == 16 and metrics["updates"] == 1
        assert metrics["optimizer_steps"] == 4
        assert metrics["episodes"] >= 4
        assert metrics["average_reward"] is not None
        assert all(torch.isfinite(getattr(trainer.rollout, name)).all() for name in (
            "observations", "log_probs", "values", "next_values", "advantages", "returns",
        ))
        assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
        stored = trainer.rollout.observations.clone()
        env.reset()
        torch.testing.assert_close(trainer.rollout.observations, stored)
    finally:
        env.close()


class CoordinatePolicy(nn.Module):
    """Known V(s)=world x, independent of training, to detect reset bootstrap bugs."""
    def __init__(self, dimension, action):
        super().__init__()
        self.observation_dim, self.action_count, self.action = dimension, 9, action
        self.bias = nn.Parameter(torch.tensor(0.))
    def value(self, observations):
        return observations[:, 0] * 10 + self.bias
    def act(self, observations):
        size = observations.shape[0]
        return PolicyOutput(
            torch.full((size,), self.action, dtype=torch.int64, device=observations.device),
            torch.zeros(size, device=observations.device), self.value(observations),
        )


@pytest.mark.parametrize("terminal", [False, True])
def test_collector_bootstraps_pre_reset_truncation_but_not_termination(terminal):
    config = replace(EnvironmentConfig(), max_episode_steps=1)
    if terminal:
        config = replace(config, map=MapConfig(start_pool=(Point2D(.2, 1.),)))
    env = CPUEnvironment(config, 2)
    try:
        policy = CoordinatePolicy(config.observations.dimension, 5 if terminal else 1)
        ppo = PPOConfig(rollout_horizon=2, minibatch_size=4, epochs=1)
        trainer = PPOTrainer(env, ppo, model=policy)
        assert trainer.collect()
        buffer = trainer.rollout
        if terminal:
            assert buffer.terminated.all() and not buffer.truncated.any()
            torch.testing.assert_close(buffer.returns, buffer.rewards)
        else:
            assert buffer.truncated.all() and not buffer.terminated.any()
            torch.testing.assert_close(buffer.next_values, torch.full((2, 2), 1.1))
            torch.testing.assert_close(
                buffer.returns, buffer.rewards + ppo.gamma * buffer.next_values,
            )
            # Post-reset observation is x=1, and must not supply bootstrap V=1.
            torch.testing.assert_close(trainer.observations[:, 0], torch.full((2,), .1))
    finally:
        env.close()


def test_stop_discards_partial_rollout_without_optimizer_update():
    env = CPUEnvironment(task(), 4)
    try:
        model = ActorCritic(env.config.observations.dimension, hidden_size=8)
        trainer = PPOTrainer(env, settings(), model=model)
        calls = 0
        def stopped():
            nonlocal calls
            calls += 1
            return calls > 2
        assert trainer.update(stopped) is None
        assert trainer.rollout.position == 2
        assert trainer.total_steps == 8
        assert trainer.updater.optimizer_steps == 0
    finally:
        env.close()


def test_checkpoint_and_deterministic_first_episode_evaluation(tmp_path):
    env = CPUEnvironment(task(), 3)
    try:
        model = ActorCritic(env.config.observations.dimension, hidden_size=16)
        path = tmp_path / "policy.pt"
        save_model(model, path, steps=123)
        loaded = load_model(path, "cpu")
        observations = env.reset().clone()
        torch.testing.assert_close(model(observations)[0], loaded(observations)[0])
        assert not path.with_suffix(".pt.tmp").exists()
        loaded.train()
        first = evaluate(loaded, env, seed=2)
        second = evaluate(loaded, env, seed=2)
        assert first == second
        assert first["episodes"] == 3
        assert 1 <= first["average_episode_length"] <= 3
        assert 0 <= first["success_rate"] <= 1
        assert loaded.training
    finally:
        env.close()


def test_checkpoint_version_rejected(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save({"format_version": 999}, path)
    with pytest.raises(ValueError, match="format"):
        load_model(path, "cpu")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_training_pipeline_and_adam_state_placement(tmp_path):
    env = CUDAEnvironment(task(), 4)
    try:
        model = ActorCritic(env.config.observations.dimension, hidden_size=16).to(env.device)
        trainer = PPOTrainer(env, settings(), model=model)
        report = trainer.update()
        assert report["steps"] == 16
        assert trainer.observations.device == env.device
        for name in ("observations", "actions", "log_probs", "rewards", "values",
                     "next_values", "terminated", "truncated", "advantages", "returns"):
            assert getattr(trainer.rollout, name).device == env.device
        assert all(parameter.device == env.device for parameter in model.parameters())
        assert all(
            value.device == env.device
            for state in trainer.updater.optimizer.state.values()
            for value in state.values() if isinstance(value, torch.Tensor)
        )
        save_model(model, tmp_path / "cuda.pt")
        loaded = load_model(tmp_path / "cuda.pt", env.device)
        assert all(parameter.is_cuda for parameter in loaded.parameters())
        assert trainer.preview(0)["index"] == 0
    finally:
        env.close()
