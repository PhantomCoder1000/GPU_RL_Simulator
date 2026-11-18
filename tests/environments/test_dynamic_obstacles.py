"""Stage 1 motion, swept relative collisions and independent GPU lanes."""

from dataclasses import replace

import pytest
import torch

from gpu_robot_platform.config.codec import dumps_config, loads_config
from gpu_robot_platform.config.schema import ExperimentConfig
from gpu_robot_platform.environments.cpu_env import CPUEnvironment
from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
from gpu_robot_platform.environments.reference_env import ReferenceEnvironment
from gpu_robot_platform.environments.specs import (
    CircleObstacle, EnvironmentConfig, MapConfig, MovingCircleObstacle,
    ObservationConfig, Point2D, RobotConfig,
)


def task(*, velocity=1.0, speed=1.0, limit=8.0, max_steps=64):
    return EnvironmentConfig(
        map=MapConfig(obstacles=(CircleObstacle(Point2D(5, 2), .4),), dynamic_obstacles=(
            MovingCircleObstacle(Point2D(2, 5), .3, Point2D(velocity, 0),
                                 Point2D(2, 5), Point2D(limit, 5)),
        )), robot=RobotConfig(radius=.2, speed=speed, timestep=1.0),
        observations=ObservationConfig(2, include_obstacle_velocity=True),
        goal_radius=.25, max_episode_steps=max_steps,
    )


def observe_loaded(env, position, target=None):
    p = torch.tensor(position, dtype=torch.float32, device=env.device).expand(env.num_envs, -1).clone()
    t = None if target is None else torch.tensor(target, dtype=torch.float32, device=env.device).expand_as(p).clone()
    env.set_state(p, target_positions=t)
    return env.reset_mask(torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))


def test_configuration_roundtrip_and_motion_layout():
    config = ExperimentConfig(environment=task())
    assert loads_config(dumps_config(config)) == config
    assert config.environment.observations.dimension == 16
    assert config.environment.observations.layout_id == "navigation-motion-v2"
    with pytest.raises(ValueError, match="velocity"):
        replace(task(), observations=ObservationConfig(2))


@pytest.mark.parametrize("velocity,lower,upper", [
    (Point2D(0, 0), Point2D(2, 5), Point2D(8, 5)),
    (Point2D(1, 1), Point2D(2, 5), Point2D(8, 5)),
    (Point2D(1, 0), Point2D(2, 5), Point2D(2, 5)),
    (Point2D(1, 0), Point2D(2, 5), Point2D(8, 6)),
])
def test_invalid_motion_models_rejected(velocity, lower, upper):
    with pytest.raises(ValueError):
        MovingCircleObstacle(Point2D(2, 5), .3, velocity, lower, upper)


def test_reset_clearance_is_checked_for_entire_corridor():
    config = task()
    with pytest.raises(ValueError, match="corridor"):
        replace(config, map=replace(config.map, start_pool=(Point2D(5, 5.4),)))
    with pytest.raises(ValueError, match="boundaries"):
        replace(config.map, dynamic_obstacles=(replace(config.map.dynamic_obstacles[0],
                                                     upper=Point2D(10, 5)),))


def test_clamped_endpoint_reverses_next_tick_and_discards_unused_travel():
    env = CPUEnvironment(task(velocity=4, limit=3), 2)
    try:
        env.step(torch.zeros(2, dtype=torch.int64))
        torch.testing.assert_close(env.state.obstacles[:, 1, 0], torch.tensor([3., 3.]))
        assert (env.state.obstacle_velocities[:, 1, 0] == -4).all()
        env.step(torch.zeros(2, dtype=torch.int64))
        assert (env.state.obstacles[:, 1, 0] == 2).all()
        assert (env.state.obstacle_velocities[:, 1, 0] == 4).all()
    finally:
        env.close()


@pytest.mark.parametrize("position,action,velocity,speed", [
    ((3, 5), 0, 1, 1),       # Obstacle enters a stationary robot.
    ((4, 5), 0, 4, 1),       # Obstacle passes THROUGH a waiting robot, endpoints clear.
    ((6, 5), 5, 4, 4),       # Robot/obstacle exchange endpoints, both endpoints clear.
    ((3.5, 5), 0, 1, 1),     # Endpoint contact counts as collision.
])
def test_relative_sweep_detects_collisions(position, action, velocity, speed):
    config = task(velocity=velocity, speed=speed)
    env, oracle = CPUEnvironment(config, 4), ReferenceEnvironment(config)
    try:
        observe_loaded(env, position)
        oracle.set_state(tuple(float(v) for v in position))
        expected = oracle.step(action)
        result = env.step(torch.full((4,), action, dtype=torch.int64))
        assert expected.terminated and not expected.success
        assert result.terminated.all() and not result.success.any() and not result.truncated.any()
        torch.testing.assert_close(result.rewards, torch.full((4,), expected.rewards))
        assert (env.state.obstacles[:, 1, 0] == 2).all()  # Same-step reset restored phase.
        torch.testing.assert_close(result.step_observations[0], torch.from_numpy(expected.step_observations))
    finally:
        oracle.close()
        env.close()


def test_collision_wins_over_goal_and_time_limit():
    config = task(max_steps=1)
    env = CPUEnvironment(config, 1)
    try:
        # Debug state already at the target, with a moving obstacle entering it.
        # This makes collision precedence necessary even after position retention.
        observe_loaded(env, (3, 5), (3, 5))
        result = env.step(torch.tensor([0]))
        assert result.terminated[0] and not result.success[0] and not result.truncated[0]
    finally:
        env.close()


def test_goal_success_and_time_limit_keep_their_existing_semantics():
    env = CPUEnvironment(task(max_steps=1), 2)
    try:
        env.set_state(torch.tensor([[8., 9.], [1., 1.]]))
        result = env.step(torch.tensor([1, 0]))
        assert result.success.tolist() == [True, False]
        assert result.terminated.tolist() == [True, False]
        assert result.truncated.tolist() == [False, True]
        assert (env.state.obstacles[:, 1, 0] == 2).all()
    finally:
        env.close()


def test_masked_reset_keeps_other_lane_motion_and_all_false_is_inert():
    env = CPUEnvironment(task(), 3)
    try:
        for _ in range(3):
            env.step(torch.zeros(3, dtype=torch.int64))
        before = env.state.obstacles.clone()
        env.reset_mask(torch.zeros(3, dtype=torch.bool))
        torch.testing.assert_close(before, env.state.obstacles)
        env.reset_mask(torch.tensor([True, False, False]))
        torch.testing.assert_close(env.state.obstacles[:, 1, 0], torch.tensor([2., 5., 5.]))
        assert env.state.episode_steps.tolist() == [0, 3, 3]
        snapshot = env.snapshot((2,))
        assert snapshot.obstacle_geometry[0][1] == (5., 5., pytest.approx(.3))
    finally:
        env.close()


def test_observation_contains_current_motion_and_zero_padding():
    config = replace(task(), observations=ObservationConfig(3, include_obstacle_velocity=True))
    env = CPUEnvironment(config, 3)
    try:
        obs = env.reset(0)
        slots = obs[:, 4:].reshape(3, 3, 6)
        assert slots.shape == (3, 3, 6)
        assert (slots[:, 0, 4:] == 0).all()  # Static geometry.
        torch.testing.assert_close(slots[:, 1, 4], torch.ones(3))
        assert (slots[:, 2] == 0).all()
        env.step(torch.zeros(3, dtype=torch.int64))
        torch.testing.assert_close(env.state.obstacles[:, 1, 0], torch.full((3,), 3.))
        for spec in env.layout.state_fields:
            spec.validate(getattr(env.state, spec.name), device=env.device)
    finally:
        env.close()


def test_scalar_cpu_parity_through_reversals_truncations_and_resets():
    config = task(max_steps=9)
    env, oracle = CPUEnvironment(config, 1), ReferenceEnvironment(config)
    try:
        for action in [0] * 18 + [1, 3, 0, 5, 7] * 5:
            expected = oracle.step(action)
            result = env.step(torch.tensor([action]))
            for name in ("step_observations", "next_observations"):
                torch.testing.assert_close(getattr(result, name)[0], torch.from_numpy(getattr(expected, name)), atol=1e-6, rtol=1e-5)
            for name in ("terminated", "truncated", "success", "episode_lengths"):
                assert getattr(result, name)[0] == getattr(expected, name)
            assert result.rewards[0] == pytest.approx(expected.rewards, abs=1e-6)
    finally:
        oracle.close()
        env.close()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_parity_devices_independent_lanes_and_no_detected_sync():
    config = task(max_steps=9)
    cpu, gpu = CPUEnvironment(config, 16), CUDAEnvironment(config, 16)
    try:
        # Mix waiting, collision and successful lanes within a real device batch.
        positions = torch.tensor([[3., 5.], [8., 9.], [1., 1.], [9.5, 1.]] * 4)
        targets = torch.tensor([[9., 9.]] * 16)
        cpu.set_state(positions, target_positions=targets)
        gpu.set_state(positions.cuda(), target_positions=targets.cuda())
        actions = torch.tensor([0, 1, 0, 1] * 4)
        device_actions = actions.cuda()
        previous_debug = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            actual = gpu.step(device_actions)
            gpu.reset_mask(torch.zeros(16, dtype=torch.bool, device=gpu.device))
        finally:
            torch.cuda.set_sync_debug_mode(previous_debug)
        expected = cpu.step(actions)
        for spec in gpu.layout.step_fields:
            assert getattr(actual, spec.name).device == gpu.device
            torch.testing.assert_close(getattr(actual, spec.name).cpu(), getattr(expected, spec.name), atol=2e-6, rtol=1e-5)
        for _ in range(16):
            actual, expected = gpu.step(device_actions), cpu.step(actions)
            torch.testing.assert_close(actual.rewards.cpu(), expected.rewards, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(gpu.state.obstacles.cpu(), cpu.state.obstacles)
        torch.testing.assert_close(gpu.state.obstacle_velocities.cpu(), cpu.state.obstacle_velocities)
    finally:
        cpu.close()
        gpu.close()
