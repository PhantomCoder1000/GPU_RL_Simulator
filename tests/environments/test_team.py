"""Focused Stage 3 semantics, independent scalar agreement and CUDA residency."""
from dataclasses import replace
import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from gpu_robot_platform.application.presentation_config import team_presentation_environment, presentation_config
from gpu_robot_platform.config.codec import dumps_config, loads_config
from gpu_robot_platform.environments.cpu_env import CPUEnvironment
from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
from gpu_robot_platform.environments.reference_env import ReferenceEnvironment
from gpu_robot_platform.environments.specs import Point2D, RouteConfig
from gpu_robot_platform.environments.tensors import EnvironmentTensorLayout


def task():
    base = team_presentation_environment()
    return replace(base, map=replace(base.map, obstacles=(), dynamic_obstacles=()),
                   robot=replace(base.robot, timestep=1.), goal_radius=.1,
                   observations=replace(base.observations, max_obstacles=0))


def load(env, positions, indices=None, steps=None):
    kwargs = {}
    if indices is not None:
        kwargs['route_indices'] = torch.tensor(indices, dtype=torch.int64, device=env.device)
    if steps is not None:
        kwargs['episode_steps'] = torch.tensor(steps, dtype=torch.int64, device=env.device)
    env.set_state(torch.tensor(positions, dtype=torch.float32, device=env.device), **kwargs)


def assert_oracle(result, scalar, world=0):
    for key in result.__dataclass_fields__:
        actual = getattr(result, key)[world].detach().cpu().numpy()
        np.testing.assert_allclose(actual, getattr(scalar, key), atol=3e-5, rtol=2e-5, err_msg=key)


def test_config_layout_and_roundtrip():
    c = presentation_config(scenario='team')
    assert loads_config(dumps_config(c)) == c
    assert c.environment.observations.dimension == 44
    assert c.environment.observations.layout_id == 'navigation-team-v4-m4-r2-s6'
    layout = EnvironmentTensorLayout.from_config(c)
    assert layout.actions.shape == (256,2)
    assert layout.observations.shape == (256,2,44)


@pytest.mark.parametrize('change', ['starts','goals','capacity','boundary','obstacle','layout','route','count'])
def test_invalid_configuration(change):
    c = team_presentation_environment()
    with pytest.raises(ValueError):
        if change == 'starts':
            replace(c, team=replace(c.team, starts=(c.team.starts[0], c.team.starts[0])))
        elif change == 'goals':
            replace(c, team=replace(c.team, routes=(c.team.routes[0], c.team.routes[0])))
        elif change == 'capacity':
            replace(c, observations=replace(c.observations, max_destinations=1))
        elif change == 'boundary':
            replace(c, team=replace(c.team, starts=(Point2D(.1,2),c.team.starts[1])))
        elif change == 'obstacle':
            replace(c, team=replace(c.team, starts=(Point2D(3,3),c.team.starts[1])))
        elif change == 'layout':
            replace(c, observations=replace(c.observations, include_other_robot=False))
        elif change == 'route':
            replace(c, route=c.team.routes[0])
        else:
            replace(c.team, starts=(c.team.starts[0],))


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_shapes_devices_and_metadata(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    env = CPUEnvironment(team_presentation_environment(),3) if device == 'cpu' else CUDAEnvironment(team_presentation_environment(),3)
    result = env.step(torch.zeros(3,2,dtype=torch.int64,device=env.device))
    result.validate_metadata(env.layout,device=env.device)
    for spec in env.layout.state_fields:
        spec.validate(getattr(env.state,spec.name),device=env.device)
    assert torch.isfinite(result.step_observations).all()
    assert result.step_observations.abs().max() <= 1
    assert result.step_observations[0,0,-8:].tolist() == pytest.approx([0,0,1,4/6,2/6,0,0,0])
    with pytest.raises(ValueError):
        env.step(torch.zeros(3,dtype=torch.int64,device=env.device))
    with pytest.raises(ValueError):
        env.reset_mask(torch.zeros(3,2,dtype=torch.bool,device=env.device))
    env.close()


@pytest.mark.parametrize('actions,positions,hit', [
    ([1,5], [[2,2],[3,2]], True),  # Exchange endpoints; neither endpoint overlaps.
    ([1,1], [[2,2],[3,2]], False), # Same velocity preserves clearance.
    ([0,5], [[2,2],[3,2]], True),
    ([1,5], [[2,2],[3,3]], False),
    ([0,0], [[2,2],[2.39,2]], True), # Initially overlapping circles collide.
])
def test_swept_pair_collision(actions, positions, hit):
    c=task(); env=CPUEnvironment(c,1); scalar=ReferenceEnvironment(c)
    load(env,[positions]); scalar.set_state(positions)
    result=env.step(torch.tensor([actions])); oracle=scalar.step(actions)
    assert_oracle(result,oracle)
    assert bool(result.robot_collisions[0]) == hit
    if hit:
        assert result.terminated[0] and not result.success[0]
        assert torch.equal(env.state.robot_positions[0],env.starts)
    env.close();scalar.close()


def test_independent_progress_completed_stationary_and_team_success():
    c=task(); env=CPUEnvironment(c,1); scalar=ReferenceEnvironment(c)
    positions=[[1.5,2],[4.5,4]]
    load(env,[positions]);scalar.set_state(positions)
    result=env.step(torch.tensor([[1,0]]));assert_oracle(result,scalar.step([1,0]))
    assert env.state.route_indices.tolist() == [[1,0]]
    # Robot 1 finishes; robot 2 has not completed any goal.
    result=env.step(torch.tensor([[1,0]]));assert_oracle(result,scalar.step([1,0]))
    result=env.step(torch.tensor([[1,0]]));assert_oracle(result,scalar.step([1,0]))
    assert result.robot_completed.tolist()==[[True,False]]
    assert not result.terminated[0]
    completed_position=env.state.robot_positions[0,0].clone()
    for _ in range(2):
        result=env.step(torch.tensor([[7,0]]));assert_oracle(result,scalar.step([7,0]))
        assert result.rewards[0,0]==0 and not result.robot_completed[0,0]
        assert torch.equal(env.state.robot_positions[0,0],completed_position)
        assert not result.active[0,0]
    for _ in range(3):
        result=env.step(torch.tensor([[7,5]]));assert_oracle(result,scalar.step([7,5]))
    assert result.success[0] and result.terminated[0]
    assert result.episode_destinations_reached.tolist()==[[2,2]]
    assert result.episode_robot_completed.tolist()==[[True,True]]
    env.close();scalar.close()


def test_completed_robot_remains_obstacle_and_collision_precedes_goal():
    c=task(); env=CPUEnvironment(c,1); scalar=ReferenceEnvironment(c)
    # Active robot 2 would reach its final goal at (1.5,4), passing through robot 1.
    positions=[[2,4],[2.5,4]]
    load(env,[positions],[[2,1]]); scalar.set_state(positions,route_indices=[2,1])
    result=env.step(torch.tensor([[3,5]])); assert_oracle(result,scalar.step([3,5]))
    assert result.robot_collisions[0] and not result.success[0]
    assert not result.destination_reached.any()
    assert result.rewards[0,0] == 0
    env.close();scalar.close()


def test_shared_timeout_masked_reset_and_obstacle_phase():
    c=replace(team_presentation_environment(),max_episode_steps=3)
    env=CPUEnvironment(c,2)
    env.step(torch.tensor([[1,5],[0,0]]))
    positions=env.state.robot_positions.clone(); obstacles=env.state.obstacles.clone()
    load(env,positions.tolist(),steps=[2,0])
    result=env.step(torch.zeros(2,2,dtype=torch.int64))
    assert result.truncated.tolist()==[True,False]
    assert result.episode_lengths.tolist()==[3,0]
    assert torch.equal(env.state.robot_positions[0],env.starts)
    assert torch.equal(env.state.obstacles[0],env.initial_obstacles[0])
    assert not torch.equal(env.state.obstacles[1],obstacles[1])
    before=env.observe().clone();env.reset_mask(torch.zeros(2,dtype=torch.bool))
    assert torch.equal(env.observe(),before)
    env.reset_mask(torch.tensor([False,True]))
    assert not env.state.route_indices.any() and not env.state.episode_steps.any()
    env.close()


@pytest.mark.parametrize('seed',[0,17,42])
def test_scalar_cpu_cuda_random_tapes(seed):
    c=team_presentation_environment(); cpu=CPUEnvironment(c,3); scalar=[ReferenceEnvironment(c) for _ in range(3)]
    cuda=CUDAEnvironment(c,3) if torch.cuda.is_available() else None
    tape=torch.randint(0,9,(100,3,2),generator=torch.Generator().manual_seed(seed))
    for actions in tape:
        result=cpu.step(actions)
        for i in range(3):
            assert_oracle(result,scalar[i].step(actions[i].tolist()),i)
        if cuda:
            gpu=cuda.step(actions.to(cuda.device))
            for key in result.__dataclass_fields__:
                torch.testing.assert_close(getattr(result,key),getattr(gpu,key).cpu(),atol=3e-5,rtol=2e-5)
    cpu.close()
    if cuda: cuda.close()
    for oracle in scalar: oracle.close()


def test_hot_path_has_no_host_reads_uploads_or_python_world_loops():
    root=Path(__file__).resolve().parents[2]/'src/gpu_robot_platform/environments'
    tree=ast.parse((root/'team_env.py').read_text(encoding='utf-8-sig'))
    for node in ast.walk(tree):
        if isinstance(node,ast.FunctionDef) and node.name in ('step','observe','targets','_apply_reset','active'):
            for child in ast.walk(node):
                assert not isinstance(child,(ast.For,ast.While,ast.ListComp,ast.GeneratorExp))
                if isinstance(child,ast.Call) and isinstance(child.func,ast.Attribute):
                    assert child.func.attr not in ('cpu','numpy','item','tolist','to','nonzero','tensor','synchronize')
    tree=ast.parse((root/'team_reference.py').read_text(encoding='utf-8-sig'))
    for node in ast.walk(tree):
        if isinstance(node,ast.ImportFrom):
            assert 'tensor' not in (node.module or '') and 'torch' not in (node.module or '')



def test_success_beats_shared_time_limit_and_unequal_routes_observe_progress():
    c=replace(team_presentation_environment(),max_episode_steps=1)
    env=CPUEnvironment(c,1);scalar=ReferenceEnvironment(c)
    positions=[[4.25,2.],[1.75,4.]]
    load(env,[positions],[[1,1]]);scalar.set_state(positions,route_indices=[1,1])
    result=env.step(torch.tensor([[1,5]]));assert_oracle(result,scalar.step([1,5]))
    assert result.success[0] and result.terminated[0] and not result.truncated[0]
    env.close();scalar.close()
    c=team_presentation_environment()
    longer=RouteConfig((Point2D(3.5,4.),Point2D(2.5,4.),Point2D(1.5,4.)))
    c=replace(c,observations=replace(c.observations,max_destinations=3),
              team=replace(c.team,routes=(c.team.routes[0],longer)))
    env=CPUEnvironment(c,1);scalar=ReferenceEnvironment(c)
    load(env,[[[3.,2.],[3.,4.]]],[[1,1]]);scalar.set_state([[3.,2.],[3.,4.]],route_indices=[1,1])
    np.testing.assert_allclose(env.observe()[0].numpy(),scalar.observations(),atol=1e-6)
    offset=4+6*c.observations.max_obstacles
    assert env.observe()[0,:,offset].tolist()==pytest.approx([.5,1/3])
    assert env.observe()[0,0,offset+2+6:offset+2+9].tolist()==[0.,0.,0.]
    env.close();scalar.close()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_hot_path_has_no_detected_synchronization():
    env=CUDAEnvironment(team_presentation_environment(),4)
    actions=torch.zeros(4,2,dtype=torch.int64,device=env.device)
    previous=torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode('error')
        for _ in range(4):
            result=env.step(actions)
        env.reset_mask(result.terminated | result.truncated)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
        env.close()
