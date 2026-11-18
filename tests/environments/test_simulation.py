"""Hand-calculated oracle checks and deterministic backend parity."""

from dataclasses import replace
from math import sqrt

import numpy as np
import pytest
import torch

from gpu_robot_platform.environments.api import BatchedEnvironment
from gpu_robot_platform.environments.cpu_env import CPUEnvironment
from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
from gpu_robot_platform.environments.reference_env import ReferenceEnvironment
from gpu_robot_platform.environments.specs import (
    CircleObstacle, EnvironmentConfig, MapConfig, ObservationConfig, Point2D, RobotConfig,
)

ATOL = 2e-5


@pytest.fixture
def task():
    return EnvironmentConfig(
        map=MapConfig(obstacles=(CircleObstacle(Point2D(5.0, 5.0), 0.5),)),
        robot=RobotConfig(radius=0.25, speed=1.0, timestep=0.25),
        observations=ObservationConfig(max_obstacles=2),
        goal_radius=0.25, max_episode_steps=3,
    )


def assert_scalar_batch(scalar, batch, index=0):
    for name in ("step_observations", "next_observations"):
        np.testing.assert_allclose(
            getattr(batch, name)[index].cpu().numpy(), getattr(scalar, name),
            rtol=1e-5, atol=ATOL,
        )
    for name in ("terminated", "truncated", "success", "episode_lengths"):
        assert getattr(batch, name)[index].item() == getattr(scalar, name)
    for name in ("rewards", "episode_returns"):
        assert getattr(batch, name)[index].item() == pytest.approx(
            getattr(scalar, name), rel=1e-5, abs=ATOL
        )


def assert_batches(a, b):
    for name in a.__dataclass_fields__:
        if getattr(a, name) is None:
            assert getattr(b, name) is None
            continue
        torch.testing.assert_close(
            getattr(a, name).cpu(), getattr(b, name).cpu(), rtol=1e-5, atol=ATOL,
        )


@pytest.mark.parametrize("action,delta", [
    (0, (0, 0)), (1, (1, 0)), (2, (1/sqrt(2), 1/sqrt(2))),
    (3, (0, 1)), (4, (-1/sqrt(2), 1/sqrt(2))), (5, (-1, 0)),
    (6, (-1/sqrt(2), -1/sqrt(2))), (7, (0, -1)), (8, (1/sqrt(2), -1/sqrt(2))),
])
def test_hand_calculated_movement_and_reference_cpu(task, action, delta):
    reference, cpu = ReferenceEnvironment(task), CPUEnvironment(task)
    try:
        scalar = reference.step(action)
        batched = cpu.step(torch.tensor([action], dtype=torch.int64))
        expected = np.array((1 + 0.25*delta[0], 1 + 0.25*delta[1]))
        np.testing.assert_allclose(reference.position, expected, atol=1e-7)
        assert not scalar.terminated
        assert not scalar.truncated
        assert_scalar_batch(scalar, batched)
    finally:
        reference.close()
        cpu.close()


@pytest.mark.parametrize("position,action", [
    ((0.5, 1.0), 5), ((9.5, 1.0), 1),
    ((1.0, 0.5), 7), ((1.0, 9.5), 3),
])
def test_boundary_contact_retains_last_valid_position_and_resets(task, position, action):
    reference, cpu = ReferenceEnvironment(task), CPUEnvironment(task)
    try:
        reference.set_state(position)
        cpu.set_state(torch.tensor([position], dtype=torch.float32))
        scalar = reference.step(action)
        batch = cpu.step(torch.tensor([action]))
        assert scalar.terminated and not scalar.success and not scalar.truncated
        assert scalar.rewards == pytest.approx(-10.01)
        np.testing.assert_allclose(scalar.step_observations[:2], np.array(position)/10)
        np.testing.assert_allclose(scalar.next_observations[:2], (0.1, 0.1))
        assert scalar.episode_lengths == 1
        assert reference.episode_steps == 0
        assert_scalar_batch(scalar, batch)
    finally:
        reference.close()
        cpu.close()


@pytest.mark.parametrize("position,stride", [((4.0, 5.0), 0.25), ((3.0, 5.0), 4.0)])
def test_obstacle_contact_and_swept_tunneling(task, position, stride):
    task = replace(task, robot=replace(task.robot, timestep=stride))
    reference, cpu = ReferenceEnvironment(task), CPUEnvironment(task)
    try:
        reference.set_state(position)
        cpu.set_state(torch.tensor([position], dtype=torch.float32))
        scalar = reference.step(1)
        assert scalar.terminated and not scalar.success
        np.testing.assert_allclose(scalar.step_observations[:2], np.array(position)/10)
        assert_scalar_batch(scalar, cpu.step(torch.tensor([1])))
    finally:
        reference.close()
        cpu.close()


def test_success_and_termination_take_precedence_over_timeout(task):
    reference, cpu = ReferenceEnvironment(task), CPUEnvironment(task)
    try:
        reference.set_state((8.5, 9.0), episode_steps=2, running_return=2.0)
        cpu.set_state(
            torch.tensor([[8.5, 9.0]]), episode_steps=torch.tensor([2]),
            running_returns=torch.tensor([2.0]),
        )
        scalar = reference.step(1)
        assert scalar.success and scalar.terminated and not scalar.truncated
        assert scalar.rewards == pytest.approx(10 - 0.01 + 0.25 / sqrt(200))
        assert scalar.episode_lengths == 3
        assert scalar.episode_returns == pytest.approx(2.0 + scalar.rewards)
        assert_scalar_batch(scalar, cpu.step(torch.tensor([1])))
    finally:
        reference.close()
        cpu.close()


def test_wait_reward_and_truncation(task):
    reference, cpu = ReferenceEnvironment(task), CPUEnvironment(task)
    try:
        for index in range(3):
            scalar, batch = reference.step(0), cpu.step(torch.tensor([0]))
            assert scalar.rewards == pytest.approx(-0.01)
            assert not scalar.terminated
            assert scalar.truncated == (index == 2)
            assert_scalar_batch(scalar, batch)
        assert scalar.episode_returns == pytest.approx(-0.03)
        assert scalar.episode_lengths == 3
    finally:
        reference.close()
        cpu.close()


def mixed_states(environment):
    positions = torch.tensor(
        [[1, 1], [.5, 1], [4, 5], [8.5, 9], [1, 1], [1, 1], [1, 1], [4, 4]],
        dtype=torch.float32, device=environment.device,
    )
    targets = torch.full((8, 2), 9.0, dtype=torch.float32, device=environment.device)
    counters = torch.tensor([0, 0, 2, 2, 2, 2, 0, 0], device=environment.device)
    environment.set_state(positions, target_positions=targets, episode_steps=counters)
    return torch.tensor([1, 5, 1, 1, 0, 2, 3, 2], device=environment.device)


def test_multiple_simultaneous_environments_against_independent_oracles(task):
    cpu = CPUEnvironment(task, num_envs=8)
    refs = [ReferenceEnvironment(task) for _ in range(8)]
    try:
        actions = mixed_states(cpu)
        positions = cpu.state.robot_positions.tolist()
        counters = cpu.state.episode_steps.tolist()
        for index, reference in enumerate(refs):
            reference.set_state(tuple(positions[index]), episode_steps=counters[index])
        batch = cpu.step(actions)
        for index, reference in enumerate(refs):
            assert_scalar_batch(reference.step(int(actions[index])), batch, index)
        assert batch.terminated.tolist() == [False, True, True, True, False, False, False, False]
        assert batch.truncated.tolist() == [False, False, False, False, True, True, False, False]
        assert batch.success.tolist() == [False, False, False, True, False, False, False, False]
        batch.validate_metadata(cpu.layout, device=cpu.device)
        assert isinstance(cpu, BatchedEnvironment)
    finally:
        cpu.close()
        for reference in refs:
            reference.close()


def test_long_deterministic_reference_cpu_trajectory(task):
    reference, cpu = ReferenceEnvironment(task), CPUEnvironment(task)
    try:
        for action in [1, 3, 5, 7, 2, 6, 4, 8, 0] * 12:
            assert_scalar_batch(reference.step(action), cpu.step(torch.tensor([action])))
    finally:
        reference.close()
        cpu.close()


@pytest.mark.parametrize("max_obstacles", [0, 2])
def test_observation_padding_shapes_and_tensor_devices(task, max_obstacles):
    empty = replace(task, map=MapConfig(), observations=ObservationConfig(max_obstacles=max_obstacles))
    cpu = CPUEnvironment(empty, num_envs=4)
    try:
        observation = cpu.reset(7)
        assert observation.shape == (4, 4+4*max_obstacles)
        assert observation.dtype is torch.float32
        assert observation.device == torch.device("cpu")
        assert torch.equal(observation[:, 4:], torch.zeros_like(observation[:, 4:]))
        for spec in cpu.layout.state_fields:
            spec.validate(getattr(cpu.state, spec.name), device=cpu.device)
        result = cpu.step(torch.zeros(4, dtype=torch.int64))
        result.validate_metadata(cpu.layout, device=cpu.device)
    finally:
        cpu.close()


@pytest.mark.parametrize("mask_values", [[False]*4, [True, False, True, False], [True]*4])
def test_masked_resets_preserve_unselected_simulation_state(task, mask_values):
    cpu = CPUEnvironment(task, 4)
    try:
        cpu.set_state(torch.full((4, 2), 2.0), episode_steps=torch.full((4,), 2),
                      running_returns=torch.full((4,), 1.0))
        cpu.reset_mask(torch.tensor(mask_values))
        for index, reset in enumerate(mask_values):
            assert cpu.state.robot_positions[index].tolist() == ([1.0, 1.0] if reset else [2.0, 2.0])
            assert cpu.state.episode_steps[index].item() == (0 if reset else 2)
            assert cpu.state.running_returns[index].item() == (0.0 if reset else 1.0)
    finally:
        cpu.close()


def test_seeded_pool_resets_are_reproducible_per_backend(task):
    config = replace(task, map=MapConfig(
        start_pool=(Point2D(1, 1), Point2D(2, 2)),
        target_pool=(Point2D(8, 8), Point2D(9, 9)),
    ))
    cpu, reference = CPUEnvironment(config, 16), ReferenceEnvironment(config)
    try:
        first = cpu.reset(123).clone()
        torch.testing.assert_close(first, cpu.reset(123))
        first_scalar = reference.reset(123)
        np.testing.assert_array_equal(first_scalar, reference.reset(123))
        assert set(map(tuple, cpu.state.robot_positions.tolist())) <= {(1.0, 1.0), (2.0, 2.0)}
        assert set(map(tuple, cpu.state.target_positions.tolist())) <= {(8.0, 8.0), (9.0, 9.0)}
    finally:
        cpu.close()
        reference.close()


@pytest.mark.parametrize("actions", [
    torch.zeros(2, dtype=torch.int64), torch.zeros(1, dtype=torch.float32),
    torch.zeros(1, dtype=torch.int64, device="meta"),
])
def test_bad_action_metadata_is_rejected(task, actions):
    cpu = CPUEnvironment(task)
    try:
        with pytest.raises(ValueError):
            cpu.step(actions)
    finally:
        cpu.close()


def test_closed_environment_and_explicit_snapshot(task):
    cpu = CPUEnvironment(task, 2)
    snapshot = cpu.snapshot((1, 0))
    assert snapshot.indices == (1, 0)
    assert snapshot.robot_positions == ((1.0, 1.0), (1.0, 1.0))
    with pytest.raises(ValueError):
        cpu.snapshot((2,))
    cpu.close()
    cpu.close()
    with pytest.raises(RuntimeError, match="closed"):
        cpu.step(torch.zeros(2, dtype=torch.int64))


@pytest.fixture
def cuda_task(task):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    environment = CUDAEnvironment(task, num_envs=8)
    yield environment
    environment.close()


@pytest.mark.cuda
def test_cpu_cuda_mixed_episode_parity_and_device_residency(task, cuda_task):
    cpu = CPUEnvironment(task, 8)
    try:
        cpu_actions, cuda_actions = mixed_states(cpu), mixed_states(cuda_task)
        assert_batches(cpu.step(cpu_actions), cuda_task.step(cuda_actions))
        for spec in cuda_task.layout.state_fields:
            spec.validate(getattr(cuda_task.state, spec.name), device=cuda_task.device)
        result = cuda_task.step(torch.zeros(8, dtype=torch.int64, device=cuda_task.device))
        result.validate_metadata(cuda_task.layout, device=cuda_task.device)
        assert cuda_task.state.start_pool.is_cuda
        assert cuda_task.state.target_pool.is_cuda
        assert cuda_task.state.world_size.is_cuda
        assert cuda_actions.is_cuda
    finally:
        cpu.close()


@pytest.mark.cuda
def test_cpu_cuda_repeated_trajectory_and_autoresets(task, cuda_task):
    cpu = CPUEnvironment(task, 8)
    try:
        cpu.reset(123)
        cuda_task.reset(123)
        for tick in range(108):
            actions = (torch.arange(8, dtype=torch.int64) + tick) % 9
            assert_batches(cpu.step(actions), cuda_task.step(actions.to(cuda_task.device)))
    finally:
        cpu.close()


@pytest.mark.cuda
@pytest.mark.parametrize("values", [[False]*8, [True, False]*4, [True]*8])
def test_cuda_masked_reset_and_seed_reproducibility(task, cuda_task, values):
    positions = torch.full((8, 2), 2.0, device=cuda_task.device)
    cuda_task.set_state(positions, episode_steps=torch.full((8,), 2, device=cuda_task.device),
                        running_returns=torch.ones(8, device=cuda_task.device))
    mask = torch.tensor(values, device=cuda_task.device)
    observation = cuda_task.reset_mask(mask)
    expected = torch.where(mask[:, None], torch.ones_like(positions), positions)
    torch.testing.assert_close(cuda_task.state.robot_positions, expected)
    assert observation.is_cuda
    first = cuda_task.reset(123).clone()
    torch.testing.assert_close(first, cuda_task.reset(123))
    # CPU actions must not be silently uploaded.
    with pytest.raises(ValueError, match="device"):
        cuda_task.step(torch.zeros(8, dtype=torch.int64))


@pytest.mark.cuda
def test_cuda_hot_path_has_no_detected_host_synchronization(cuda_task):
    actions = torch.zeros(8, dtype=torch.int64, device=cuda_task.device)
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for _ in range(5):  # time loop; includes truncation/reset on tick three
            cuda_task.step(actions)
        cuda_task.reset_mask(torch.zeros(8, dtype=torch.bool, device=cuda_task.device))
    finally:
        torch.cuda.set_sync_debug_mode(previous)

def test_explicit_observation_values_and_invalid_padding(task):
    reference, cpu = ReferenceEnvironment(task), CPUEnvironment(task)
    try:
        expected = [.1, .1, .8, .8, .4, .4, .05, 1., 0., 0., 0., 0.]
        np.testing.assert_allclose(reference.observations(), expected, atol=1e-7)
        torch.testing.assert_close(cpu.reset()[0], torch.tensor(expected))
    finally:
        reference.close()
        cpu.close()


def test_collision_wins_over_target_detection(task):
    reference, cpu = ReferenceEnvironment(task), CPUEnvironment(task)
    try:
        reference.set_state((4.0, 5.0), target=(4.0, 5.0), episode_steps=2)
        cpu.set_state(torch.tensor([[4.0, 5.0]]), target_positions=torch.tensor([[4.0, 5.0]]),
                      episode_steps=torch.tensor([2]))
        scalar = reference.step(1)
        assert scalar.terminated and not scalar.success and not scalar.truncated
        assert_scalar_batch(scalar, cpu.step(torch.tensor([1])))
    finally:
        reference.close()
        cpu.close()


@pytest.mark.cuda
def test_cuda_seeded_multiple_reset_pools(task):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    config = replace(task, map=MapConfig(
        start_pool=(Point2D(1, 1), Point2D(2, 2)),
        target_pool=(Point2D(8, 8), Point2D(9, 9)),
    ))
    cuda = CUDAEnvironment(config, 64)
    try:
        first = cuda.reset(123).clone()
        torch.testing.assert_close(first, cuda.reset(123))
        positions = cuda.state.robot_positions.cpu().tolist()
        targets = cuda.state.target_positions.cpu().tolist()
        assert set(map(tuple, positions)) <= {(1.0, 1.0), (2.0, 2.0)}
        assert set(map(tuple, targets)) <= {(8.0, 8.0), (9.0, 9.0)}
    finally:
        cuda.close()

@pytest.mark.cuda
@pytest.mark.parametrize("position,action,stride,counter", [
    ((.5, 1.), 5, .25, 0),
    ((9.5, 1.), 1, .25, 0),
    ((1., .5), 7, .25, 0),
    ((1., 9.5), 3, .25, 0),
    ((4., 5.), 1, .25, 2),
    ((3., 5.), 1, 4., 0),
    ((8.5, 9.), 1, .25, 2),
    ((1., 1.), 0, .25, 2),
])
def test_cuda_edge_cases_match_cpu_and_scalar(task, position, action, stride, counter):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    config = replace(task, robot=replace(task.robot, timestep=stride))
    reference, cpu = ReferenceEnvironment(config), CPUEnvironment(config)
    cuda = CUDAEnvironment(config, 1)
    try:
        reference.set_state(position, episode_steps=counter)
        cpu.set_state(torch.tensor([position]), episode_steps=torch.tensor([counter]))
        cuda.set_state(torch.tensor([position], device=cuda.device),
                       episode_steps=torch.tensor([counter], device=cuda.device))
        scalar = reference.step(action)
        cpu_result = cpu.step(torch.tensor([action]))
        cuda_result = cuda.step(torch.tensor([action], device=cuda.device))
        assert_scalar_batch(scalar, cpu_result)
        assert_batches(cpu_result, cuda_result)
        cuda_result.validate_metadata(cuda.layout, device=cuda.device)
    finally:
        reference.close()
        cpu.close()
        cuda.close()


@pytest.mark.cuda
@pytest.mark.parametrize("max_obstacles", [0, 2])
def test_cuda_zero_obstacle_geometry_and_observations(task, max_obstacles):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    config = replace(task, map=MapConfig(),
                     observations=ObservationConfig(max_obstacles=max_obstacles))
    cpu, cuda = CPUEnvironment(config, 4), CUDAEnvironment(config, 4)
    try:
        torch.testing.assert_close(cpu.reset(), cuda.reset().cpu())
        assert_batches(cpu.step(torch.tensor([0, 1, 2, 3])),
                       cuda.step(torch.tensor([0, 1, 2, 3], device=cuda.device)))
        for spec in cuda.layout.state_fields:
            spec.validate(getattr(cuda.state, spec.name), device=cuda.device)
    finally:
        cpu.close()
        cuda.close()
