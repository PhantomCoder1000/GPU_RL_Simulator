"""Ordered-route correctness against an independent scalar oracle and real CUDA."""

from dataclasses import replace
from math import hypot

import pytest
import torch

from gpu_robot_platform.application.presentation_config import route_presentation_environment
from gpu_robot_platform.config.codec import dumps_config, loads_config
from gpu_robot_platform.config.schema import ExperimentConfig
from gpu_robot_platform.environments.cpu_env import CPUEnvironment
from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
from gpu_robot_platform.environments.reference_env import ReferenceEnvironment
from gpu_robot_platform.environments.specs import (
    EnvironmentConfig, MapConfig, Point2D, RobotConfig, ObservationConfig,
    RewardConfig, RouteConfig, CircleObstacle, MovingCircleObstacle,
)


def route_task(*, max_steps=20, dynamic=False):
    moving = ((MovingCircleObstacle(Point2D(2, 5), .2, Point2D(1, 0),
                                    Point2D(2, 5), Point2D(8, 5)),) if dynamic else ())
    return EnvironmentConfig(
        map=MapConfig(dynamic_obstacles=moving),
        robot=RobotConfig(radius=.2, speed=1, timestep=1),
        observations=ObservationConfig(max_obstacles=2 if dynamic else 0,
                                       include_obstacle_velocity=dynamic, max_destinations=4),
        route=RouteConfig((Point2D(2, 1), Point2D(4, 1), Point2D(6, 1))),
        rewards=RewardConfig(progress_weight=8, step_cost=.01, success_bonus=5,
                             collision_penalty=2, intermediate_bonus=.5),
        goal_radius=.2, max_episode_steps=max_steps,
    )


def test_route_json_contract_and_legacy_layouts():
    task = route_presentation_environment()
    config = ExperimentConfig(environment=task)
    assert loads_config(dumps_config(config)) == config
    assert task.observations.dimension == 114
    assert task.observations.layout_id == "navigation-route-v3-motion-m16-r4"
    assert ObservationConfig(16).layout_id == "navigation-static-v1"
    assert ObservationConfig(16, True).layout_id == "navigation-motion-v2"


def test_presentation_route_segments_clear_static_obstacles_and_fit_introductory_budget():
    config = route_presentation_environment()
    goals = config.route.destinations
    segments = list(zip(goals, goals[1:])) + [(start, goals[0]) for start in config.map.start_pool]
    for a, b in segments:
        dx, dy = b.x - a.x, b.y - a.y
        for obstacle in config.map.obstacles:
            ox, oy = obstacle.center.x - a.x, obstacle.center.y - a.y
            t = min(1., max(0., (ox * dx + oy * dy) / (dx * dx + dy * dy)))
            assert hypot(ox - t * dx, oy - t * dy) > obstacle.radius + config.robot.radius
    # Geometric lower bound only; dynamic avoidance still has to be learned.
    route_length = sum(hypot(b.x-a.x, b.y-a.y) for a, b in zip(goals, goals[1:]))
    assert route_length / (config.robot.speed * config.robot.timestep) < config.max_episode_steps


@pytest.mark.parametrize("count", [2, 3, 4])
def test_configurable_route_lengths_reach_final_only_after_all_ordered_goals(count):
    config = replace(route_task(), route=RouteConfig(tuple(Point2D(2 * i, 1) for i in range(1, count + 1))))
    env, scalar = CPUEnvironment(config, 1), ReferenceEnvironment(config)
    try:
        for tick in range(2 * count - 1):
            result = env.step(torch.tensor([1]))
            assert_scalar(scalar.step(1), result)
            assert bool(result.success[0]) == (tick == 2 * count - 2)
        assert result.episode_destinations_reached[0] == count
    finally:
        env.close()
        scalar.close()


@pytest.mark.parametrize("points", [(), (Point2D(2, 1),), [Point2D(2, 1), Point2D(4, 1)]])
def test_route_requires_ordered_tuple_of_two_or_more(points):
    with pytest.raises(ValueError):
        RouteConfig(points)


@pytest.mark.parametrize("points", [
    (Point2D(2, 1), Point2D(2, 1)),  # duplicate
    (Point2D(2, 1), Point2D(2.3, 1)),  # overlapping goal regions
    (Point2D(2, 1), Point2D(1, 1)),  # start already completes a goal
    (Point2D(.1, 1), Point2D(4, 1)),  # boundary
])
def test_invalid_destination_geometry_rejected(points):
    with pytest.raises(ValueError):
        replace(route_task(), route=RouteConfig(points))


def test_capacity_and_obstacle_clearance_validation():
    config = route_task()
    with pytest.raises(ValueError, match="count"):
        replace(config, observations=ObservationConfig(0, max_destinations=2))
    with pytest.raises(ValueError, match="require a route"):
        replace(config, route=None)
    with pytest.raises(ValueError, match="obstacle"):
        replace(config, map=replace(config.map, obstacles=(CircleObstacle(Point2D(4, 1), .3),)),
                observations=replace(config.observations, max_obstacles=1))
    moving = MovingCircleObstacle(Point2D(4, 1), .2, Point2D(0, 1), Point2D(4, 1), Point2D(4, 3))
    with pytest.raises(ValueError, match="corridor"):
        replace(config, map=replace(config.map, dynamic_obstacles=(moving,)),
                observations=replace(config.observations, max_obstacles=1, include_obstacle_velocity=True))


def assert_scalar(expected, actual, lane=0):
    for name in expected.__dataclass_fields__:
        value = getattr(expected, name)
        result = getattr(actual, name)[lane].cpu()
        if isinstance(value, (bool, int)):
            assert result == value, name
        else:
            torch.testing.assert_close(result, torch.as_tensor(value, dtype=result.dtype), atol=3e-6, rtol=1e-5)


def test_ordered_arrivals_reward_switch_final_success_and_no_repeat_bonus():
    config = route_task(dynamic=True)
    env, scalar = CPUEnvironment(config, 1), ReferenceEnvironment(config)
    try:
        # A test input sequence, never used by training or production policy.
        for tick, action in enumerate([1, 0, 1, 1, 1, 1]):
            expected = scalar.step(action)
            result = env.step(torch.tensor([action]))
            assert_scalar(expected, result)
            if tick == 0:
                assert result.destination_reached[0] and not result.terminated[0]
                assert env.state.route_indices[0] == 1 and env.state.episode_steps[0] == 1
                assert env.state.obstacles[0, 0, 0] == 3  # obstacle phase did not reset
                assert result.rewards[0] == pytest.approx(8 / hypot(10, 10) - .01 + .5)
                assert result.step_observations[0, 2] == pytest.approx(.2)  # NEW active target
            if tick == 1:
                assert not result.destination_reached[0]
                assert result.rewards[0] == pytest.approx(-.01)
            if tick == 5:
                assert result.success[0] and result.terminated[0] and not result.truncated[0]
                assert result.episode_destinations_reached[0] == 3
                assert result.episode_lengths[0] == 6
                assert result.step_observations[0, 16] == 1  # progress before autoreset
                assert env.state.route_indices[0] == 0 and env.state.episode_steps[0] == 0
                assert env.state.obstacles[0, 0, 0] == 2
                assert env.snapshot((0,)).route_progress == (0,)
    finally:
        env.close()
        scalar.close()


def test_visiting_future_destination_out_of_order_is_not_success():
    env = CPUEnvironment(route_task(), 1)
    try:
        env.set_state(torch.tensor([[6., 1.]]))
        result = env.step(torch.tensor([0]))
        assert not result.destination_reached[0] and not result.success[0]
        assert env.state.route_indices[0] == 0
    finally:
        env.close()


def test_whole_route_timeout_after_intermediate_arrival_and_final_precedence():
    config = route_task(max_steps=2)
    env, scalar = CPUEnvironment(config, 1), ReferenceEnvironment(config)
    try:
        for action in [1, 1]:
            result = env.step(torch.tensor([action]))
            assert_scalar(scalar.step(action), result)
        assert result.truncated[0] and not result.terminated[0] and not result.success[0]
        assert result.episode_destinations_reached[0] == 1
        # Reaching an intermediate target exactly at the limit is still a truncation.
        env.set_state(torch.tensor([[3., 1.]]), route_indices=torch.tensor([1]), episode_steps=torch.tensor([1]))
        result = env.step(torch.tensor([1]))
        assert result.truncated[0] and result.destination_reached[0]
        assert result.episode_destinations_reached[0] == 2
        assert result.step_observations[0, 2] == pytest.approx(.2)
        assert result.next_observations[0, 2] == pytest.approx(.1)
        env.set_state(torch.tensor([[5., 1.]]), route_indices=torch.tensor([2]), episode_steps=torch.tensor([1]))
        result = env.step(torch.tensor([1]))
        assert result.terminated[0] and result.success[0] and not result.truncated[0]
    finally:
        env.close()
        scalar.close()


def test_collision_wins_over_arrival_and_route_count_is_not_advanced():
    config = route_task(dynamic=True, max_steps=1)
    env, scalar = CPUEnvironment(config, 1), ReferenceEnvironment(config)
    try:
        # A boundary collision retains the old position, which is already at the goal.
        # This debug state makes collision precedence necessary.
        env.set_state(torch.tensor([[2., 1.]]))
        scalar.set_state((2., 1.))
        result = env.step(torch.tensor([7]))
        assert_scalar(scalar.step(7), result)
        assert result.terminated[0] and not result.truncated[0] and not result.success[0]
        assert not result.destination_reached[0] and result.episode_destinations_reached[0] == 0
        assert result.rewards[0] == pytest.approx(-2.01)
    finally:
        env.close()
        scalar.close()


def test_independent_lanes_masked_reset_observations_and_motion_padding():
    config = route_task(dynamic=True)
    env = CPUEnvironment(config, 4)
    try:
        env.set_state(torch.tensor([[1., 1.], [3., 1.], [5., 1.], [1., 1.]]),
                      route_indices=torch.tensor([0, 1, 2, 0]))
        result = env.step(torch.tensor([1, 1, 1, 0]))
        assert result.destination_reached.tolist() == [True, True, True, False]
        assert result.success.tolist() == [False, False, True, False]
        assert env.state.route_indices.tolist() == [1, 2, 0, 0]
        preserved = env.state.obstacles.clone()
        env.reset_mask(torch.tensor([True, False, False, False]))
        assert env.state.route_indices.tolist() == [0, 2, 0, 0]
        torch.testing.assert_close(env.state.obstacles[1:], preserved[1:])
        obs = env.reset_mask(torch.zeros(4, dtype=torch.bool))
        assert obs.shape == (4, 30)
        assert obs[1, 16] == pytest.approx(2/3)
        assert (obs[:, 17] == .75).all()  # 3 goals / 4 slots
        assert (obs[:, 27:] == 0).all()  # padded route slot
        assert (obs[:, 10:16] == 0).all()  # padded obstacle slot
        assert (obs[:, 8] == 1).all()  # moving obstacle vx / robot speed
        torch.testing.assert_close(obs[1, 18:21], torch.tensor([-.2, 0., 1.]))
        for spec in env.layout.state_fields:
            spec.validate(getattr(env.state, spec.name), device=env.device)
        result.validate_metadata(env.layout, device=env.device)
        assert env.snapshot((1, 0)).route_progress == (2, 0)
        with pytest.raises(ValueError, match="derived"):
            env.set_state(env.state.robot_positions, target_positions=env.state.target_positions)
    finally:
        env.close()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_real_cuda_route_parity_residency_and_no_detected_sync():
    config = route_task(dynamic=True, max_steps=7)
    cpu, cuda = CPUEnvironment(config, 4), CUDAEnvironment(config, 4)
    try:
        p = torch.tensor([[1., 1.], [3., 1.], [5., 1.], [9., 1.]])
        indices = torch.tensor([0, 1, 2, 1])
        cpu.set_state(p, route_indices=indices)
        cuda.set_state(p.to(cuda.device), route_indices=indices.to(cuda.device))
        actions = torch.tensor([1, 1, 1, 1])
        gpu_actions = actions.to(cuda.device)
        for _ in range(15):
            old = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                actual = cuda.step(gpu_actions)
            finally:
                torch.cuda.set_sync_debug_mode(old)
            expected = cpu.step(actions)
            for spec in cuda.layout.step_fields:
                value = getattr(actual, spec.name)
                assert value.device == cuda.device
                torch.testing.assert_close(value.cpu(), getattr(expected, spec.name), atol=3e-6, rtol=1e-5)
            for spec in cuda.layout.state_fields:
                spec.validate(getattr(cuda.state, spec.name), device=cuda.device)
                torch.testing.assert_close(getattr(cuda.state, spec.name).cpu(), getattr(cpu.state, spec.name))
        for name in ("route_targets", "route_indices", "padded_route_targets", "route_valid"):
            assert getattr(cuda.state, name).device == cuda.device
    finally:
        cpu.close()
        cuda.close()
