"""Focused policy, rollout and hand-calculated boundary tests."""

import pytest
import torch

from gpu_robot_platform.rl.network import ActorCritic
from gpu_robot_platform.rl.rollout import RolloutBuffer, generalized_advantage_estimation


@pytest.mark.parametrize("batch", [1, 7])
def test_network_and_categorical_action_shapes(batch):
    model = ActorCritic(12, hidden_size=16)
    observations = torch.randn(batch, 12)
    logits, values = model(observations)
    assert logits.shape == (batch, 9)
    assert values.shape == (batch,)
    output = model.act(observations)
    assert output.actions.shape == output.log_probs.shape == output.values.shape == (batch,)
    assert output.actions.dtype == torch.int64
    assert ((output.actions >= 0) & (output.actions < 9)).all()
    log_probs, entropy, evaluated_values = model.evaluate_actions(observations, output.actions)
    torch.testing.assert_close(log_probs, output.log_probs)
    torch.testing.assert_close(evaluated_values, output.values)
    assert torch.isfinite(entropy).all()


def test_deterministic_policy_uses_argmax():
    model = ActorCritic(4, hidden_size=8)
    observations = torch.randn(5, 4)
    logits, _ = model(observations)
    first = model.act(observations, deterministic=True)
    second = model.act(observations, deterministic=True)
    torch.testing.assert_close(first.actions, logits.argmax(-1))
    torch.testing.assert_close(first.actions, second.actions)


def test_rollout_shapes_flattening_and_incomplete_guard():
    buffer = RolloutBuffer(3, 4, 12, "cpu")
    assert buffer.observations.shape == (3, 4, 12)
    for name in ("actions", "log_probs", "rewards", "values", "next_values",
                 "terminated", "truncated", "advantages", "returns"):
        assert getattr(buffer, name).shape == (3, 4)
    assert buffer.actions.dtype == torch.int64
    assert buffer.terminated.dtype == buffer.truncated.dtype == torch.bool
    with pytest.raises(RuntimeError, match="incomplete"):
        buffer.flattened()
    with pytest.raises(RuntimeError, match="complete"):
        buffer.finish(0.99, 0.95)
    buffer.position = 3
    assert buffer.flattened()["observations"].shape == (12, 12)
    assert buffer.flattened()["actions"].shape == (12,)


def test_gae_continuation_truncation_termination_and_rollout_cut():
    rewards = torch.tensor([[1., 1., 1.], [2., 2., 2.]])
    values = torch.tensor([[.5, .5, .5], [.7, .7, .7]])
    next_values = torch.tensor([[.7, 8., 8.], [1., 1., 1.]])
    terminated = torch.tensor([[False, False, True], [False, False, False]])
    truncated = torch.tensor([[False, True, False], [False, False, False]])
    advantages, returns = generalized_advantage_estimation(
        rewards, values, next_values, terminated, truncated, gamma=.9, gae_lambda=.8,
    )
    expected = torch.tensor([[2.714, 7.7, .5], [2.2, 2.2, 2.2]])
    torch.testing.assert_close(advantages, expected)
    torch.testing.assert_close(returns, expected + values)


def test_gae_boundary_does_not_leak_next_episode_reward():
    rewards = torch.tensor([[1.], [1000.]])
    zeros = torch.zeros_like(rewards)
    truncated = torch.tensor([[True], [False]])
    advantages, _ = generalized_advantage_estimation(
        rewards, zeros, torch.tensor([[2.], [0.]]),
        torch.zeros_like(truncated), truncated, gamma=.5, gae_lambda=1.,
    )
    assert advantages[0, 0] == 2.0


@pytest.mark.parametrize("invalid", ["shape", "mask", "gamma"])
def test_gae_rejects_incompatible_inputs(invalid):
    rewards = torch.ones(2, 3)
    values = torch.zeros_like(rewards)
    terminated = torch.zeros_like(rewards, dtype=torch.bool)
    next_values = values[:, :1] if invalid == "shape" else values
    if invalid == "mask":
        terminated = terminated.float()
    with pytest.raises(ValueError):
        generalized_advantage_estimation(
            rewards, values, next_values, terminated,
            torch.zeros_like(rewards, dtype=torch.bool),
            gamma=2 if invalid == "gamma" else .99,
        )
