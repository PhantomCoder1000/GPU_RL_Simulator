"""Presentation geometry/reward gates; no demonstrations enter PPO."""

from dataclasses import replace
from math import hypot

import numpy as np
import pytest
import torch

from gpu_robot_platform.application.presentation_config import presentation_environment
from gpu_robot_platform.benchmarking.scenarios import benchmark_environment
from gpu_robot_platform.environments.cpu_env import CPUEnvironment
from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
from gpu_robot_platform.environments.reference_env import ReferenceEnvironment


def segment_distance(center, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    square = dx * dx + dy * dy
    fraction = 0 if square == 0 else min(1, max(0, (
        (center[0] - start[0]) * dx + (center[1] - start[1]) * dy
    ) / square))
    return hypot(center[0] - start[0] - fraction * dx,
                 center[1] - start[1] - fraction * dy)


def test_all_reset_pairs_have_short_collision_free_reachable_grid_points():
    """Geometric feasibility proof only; it supplies no actions to a policy."""
    config = presentation_environment()
    stride = config.robot.speed * config.robot.timestep
    assert config.goal_radius == benchmark_environment().goal_radius == .25
    assert len(config.map.start_pool) * len(config.map.target_pool) == 16
    for start in config.map.start_pool:
        for target in config.map.target_pool:
            nx, ny = round((target.x - start.x) / stride), round((target.y - start.y) / stride)
            end = (start.x + nx * stride, start.y + ny * stride)
            corner = (end[0], start.y)
            assert hypot(end[0] - target.x, end[1] - target.y) <= config.goal_radius
            assert abs(nx) + abs(ny) <= 10 < config.max_episode_steps
            assert hypot(start.x - target.x, start.y - target.y) > config.goal_radius
            for point in ((start.x, start.y), corner, end):
                assert config.robot.radius < point[0] < config.map.width - config.robot.radius
                assert config.robot.radius < point[1] < config.map.height - config.robot.radius
            for obstacle in config.map.obstacles:
                center = obstacle.center.x, obstacle.center.y
                for a, b in (((start.x, start.y), corner), (corner, end)):
                    assert segment_distance(center, a, b) > obstacle.radius + config.robot.radius


@pytest.mark.parametrize("action,expected_delta", [(1, .25), (0, 0), (5, -.25)])
def test_dense_progress_matches_scalar_oracle_and_has_useful_signal(action, expected_delta):
    config = presentation_environment()
    oracle, env = ReferenceEnvironment(config), CPUEnvironment(config)
    try:
        oracle.set_state((3., 3.), target=(4.5, 3.))
        env.set_state(torch.tensor([[3., 3.]]), target_positions=torch.tensor([[4.5, 3.]]))
        scalar, result = oracle.step(action), env.step(torch.tensor([action]))
        expected = 8 * expected_delta / hypot(6, 6) - .01
        assert scalar.rewards == pytest.approx(expected)
        assert result.rewards[0].item() == pytest.approx(expected, abs=2e-6)
        assert not result.success[0] and not result.terminated[0]
        np.testing.assert_allclose(result.step_observations[0].numpy(),
                                   scalar.step_observations, atol=2e-6)
        if action == 1:
            assert expected > .2
        elif action == 0:
            assert expected == -.01
        else:
            assert expected < -.2
    finally:
        oracle.close()
        env.close()


@pytest.mark.parametrize("distance,success", [(.25, True), (.251, False)])
def test_goal_radius_is_not_relaxed(distance, success):
    env = CPUEnvironment(presentation_environment())
    try:
        env.set_state(
            torch.tensor([[4.5 - distance, 3.]]),
            target_positions=torch.tensor([[4.5, 3.]]),
        )
        result = env.step(torch.zeros(1, dtype=torch.int64))
        assert result.success[0].item() is success
        assert result.terminated[0].item() is success
        assert not result.truncated[0]
    finally:
        env.close()


def test_presentation_collision_still_terminates_with_real_penalty():
    config = presentation_environment()
    oracle, env = ReferenceEnvironment(config), CPUEnvironment(config)
    try:
        position, target = (1.5, 2.3), (4.5, 3.)
        oracle.set_state(position, target=target)
        env.set_state(torch.tensor([position]), target_positions=torch.tensor([target]))
        scalar, result = oracle.step(7), env.step(torch.tensor([7]))
        assert result.terminated[0] and not result.success[0] and not result.truncated[0]
        assert result.rewards[0].item() == pytest.approx(-2.01, abs=2e-6)
        assert scalar.rewards == pytest.approx(-2.01)
        np.testing.assert_allclose(result.step_observations[0].numpy(),
                                   scalar.step_observations, atol=2e-6)
        # Auto-reset occurs after the final observation, not before event recording.
        assert result.episode_lengths[0].item() == 1
    finally:
        oracle.close()
        env.close()


@pytest.mark.parametrize("reach_goal", [False, True])
def test_last_step_success_wins_over_truncation(reach_goal):
    config = presentation_environment()
    env = CPUEnvironment(config)
    try:
        position = (4.2, 3.) if reach_goal else (3., 3.)
        env.set_state(
            torch.tensor([position]), target_positions=torch.tensor([[4.5, 3.]]),
            episode_steps=torch.tensor([config.max_episode_steps - 1]),
        )
        result = env.step(torch.tensor([1 if reach_goal else 0]))
        assert result.success[0].item() is reach_goal
        assert result.terminated[0].item() is reach_goal
        assert result.truncated[0].item() is not reach_goal
        assert result.episode_lengths[0].item() == 64
    finally:
        env.close()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_presentation_reward_event_and_observation_cpu_cuda_parity():
    config = presentation_environment()
    cpu, cuda = CPUEnvironment(config, 4), CUDAEnvironment(config, 4)
    try:
        positions = torch.tensor([[3., 3.], [4.2, 3.], [1.5, 2.3], [3., 3.]])
        targets = torch.tensor([[4.5, 3.]] * 4)
        lengths = torch.tensor([0, 0, 0, 63])
        cpu.set_state(positions, target_positions=targets, episode_steps=lengths)
        cuda.set_state(positions.to(cuda.device), target_positions=targets.to(cuda.device),
                       episode_steps=lengths.to(cuda.device))
        a = cpu.step(torch.tensor([1, 1, 7, 0]))
        b = cuda.step(torch.tensor([1, 1, 7, 0], device=cuda.device))
        for name in ("step_observations", "rewards", "terminated", "truncated",
                     "success", "episode_returns", "episode_lengths"):
            assert getattr(b, name).device == cuda.device
            torch.testing.assert_close(getattr(a, name), getattr(b, name).cpu(),
                                       rtol=1e-5, atol=2e-5)
        # Random auto-reset choices need not match CPU/CUDA RNG streams.
    finally:
        cpu.close()
        cuda.close()
