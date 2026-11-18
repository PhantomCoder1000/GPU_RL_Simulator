"""Varied layouts must affect navigation and agree across scalar/CPU/CUDA backends."""
from dataclasses import replace
from pathlib import Path
import ast

import numpy as np
import pytest
import torch

from gpu_robot_platform.application.presentation_config import presentation_config
from gpu_robot_platform.config.codec import dumps_config, loads_config
from gpu_robot_platform.environments.cpu_env import CPUEnvironment
from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
from gpu_robot_platform.environments.reference_env import ReferenceEnvironment
from gpu_robot_platform.environments.scenario_layouts import varied_environment, segment_blocked, reachable
from gpu_robot_platform.rl.evaluation import evaluate
from gpu_robot_platform.rl.network import ActorCritic
from gpu_robot_platform.rl.trainer import PPOTrainer


@pytest.mark.parametrize('scenario',['static','dynamic','route','team'])
def test_default_layouts_are_varied_valid_block_direct_paths_and_have_detours(scenario):
    config=presentation_config(16,scenario=scenario)
    bank=config.environment.episode_layouts
    assert len(bank)==64
    assert len({c.map.obstacles[0].center for c in bank})==64
    starts=[c.team.starts if c.team else c.map.start_pool for c in bank]
    goals=[tuple(r.destinations for r in c.team.routes) if c.team else c.route.destinations if c.route else c.map.target_pool for c in bank]
    assert len(set(starts))==len(set(goals))==64
    for layout in bank:
        pairs=zip(layout.team.starts,(r.destinations[0] for r in layout.team.routes)) if layout.team else [(layout.map.start_pool[0],layout.route.destinations[0] if layout.route else layout.map.target_pool[0])]
        assert all(any(segment_blocked(a,b,o,layout.robot.radius) for o in layout.map.obstacles) for a,b in pairs)
        assert reachable(layout)
    assert loads_config(dumps_config(config))==config
    if scenario!='static':
        phases={tuple((o.center,o.velocity) for o in c.map.dynamic_obstacles) for c in bank}
        assert len(phases)==64


@pytest.mark.parametrize('scenario',['static','dynamic','route','team'])
def test_resets_change_starts_goals_obstacles_and_preserve_unmasked_worlds(scenario):
    c=varied_environment(scenario);env=CPUEnvironment(c,16,seed=9)
    original=env.reset(9).clone();ids=env.bank.ids.clone()
    env.reset(9)
    torch.testing.assert_close(env.bank.ids,ids)
    torch.testing.assert_close(env.reset(9),original)
    mask=torch.arange(16)%2==0
    before=env.reset(9).clone();before_ids=env.bank.ids.clone()
    positions=env.state.robot_positions.clone();obstacles=env.state.obstacles.clone()
    after=env.reset_mask(mask)
    assert torch.equal(env.bank.ids[~mask],before_ids[~mask])
    assert (env.bank.ids[mask]!=before_ids[mask]).all()
    assert torch.equal(env.state.robot_positions[~mask],positions[~mask])
    assert torch.equal(env.state.obstacles[~mask],obstacles[~mask])
    assert not torch.equal(env.state.robot_positions[mask],positions[mask])
    assert not torch.equal(env.state.obstacles[mask],obstacles[mask])
    assert torch.equal(after[~mask],before[~mask])
    frozen=after.clone();env.reset_mask(torch.zeros(16,dtype=torch.bool))
    assert torch.equal(env.bank.ids[~mask],before_ids[~mask])
    assert torch.equal(env.observe() if c.team else env._observe(torch.empty_like(frozen)),frozen)
    assert env.bank.ids.max()<48
    env.close()


@pytest.mark.parametrize('scenario',['static','dynamic','route','team'])
def test_actual_world_observations_snapshots_and_scalar_agree(scenario):
    c=varied_environment(scenario);env=CPUEnvironment(c,1);scalar=ReferenceEnvironment(c)
    gpu=CUDAEnvironment(c,1) if torch.cuda.is_available() else None
    for index in (0,3,17,47,48,63):
        observation=env.set_layout_ids(torch.tensor([index]))
        expected=scalar.set_layout_id(index)
        np.testing.assert_allclose(observation[0].numpy(),expected,atol=2e-6)
        snapshot=env.snapshot((0,))
        assert snapshot.layout_ids==(index,)
        expected_circle=c.episode_layouts[index].map.obstacles[0]
        assert snapshot.obstacle_geometry[0][0]==pytest.approx((expected_circle.center.x,expected_circle.center.y,expected_circle.radius))
        if gpu:
            gpu_observation=gpu.set_layout_ids(torch.tensor([index],device=gpu.device))
            torch.testing.assert_close(observation,gpu_observation.cpu(),atol=2e-6,rtol=1e-6)
        for step in range(5):
            actions=torch.tensor([[1,5]]) if c.team else torch.tensor([1])
            result=env.step(actions)
            reference=scalar.step([1,5] if c.team else 1)
            for field in ('step_observations','rewards','terminated','truncated','success'):
                np.testing.assert_allclose(getattr(result,field)[0].numpy(),getattr(reference,field),atol=3e-5,rtol=2e-5)
            if gpu:
                gpu_result=gpu.step(actions.to(gpu.device))
                for field in ('step_observations','rewards','terminated','truncated','success'):
                    torch.testing.assert_close(getattr(result,field),getattr(gpu_result,field).cpu(),atol=3e-5,rtol=2e-5)
            if result.terminated[0] or result.truncated[0]:
                env.set_layout_ids(torch.tensor([index]));scalar.set_layout_id(index)
                if gpu:gpu.set_layout_ids(torch.tensor([index],device=gpu.device))
    env.close();scalar.close()
    if gpu:gpu.close()


@pytest.mark.parametrize('scenario',['static','dynamic','route','team'])
def test_straight_goal_seeking_collides_instead_of_fake_clear_lane_success(scenario):
    # An intentionally naive test-only controller demonstrates actual obstruction.
    c=varied_environment(scenario);env=CPUEnvironment(c,16)
    env.set_layout_ids(torch.arange(16))
    ended=torch.zeros(16,dtype=torch.bool);hits=torch.zeros(16,dtype=torch.bool)
    for _ in range(60):
        targets=env.targets() if c.team else env.state.target_positions
        delta=targets-env.state.robot_positions
        # Nearest compass direction to each active target, with no avoidance.
        directions=env.directions if c.team else env._directions
        scores=(delta[...,None,:]*directions).sum(-1)
        actions=scores.argmax(-1)
        result=env.step(actions)
        first=~ended & (result.terminated|result.truncated)
        hits|=first & result.terminated & ~result.success
        ended|=first
    assert hits.sum()>=12
    env.close()


@pytest.mark.parametrize('scenario',['static','dynamic','route','team'])
def test_evaluation_uses_and_reports_separate_layouts(scenario):
    c=varied_environment(scenario);env=CPUEnvironment(c,16)
    model=ActorCritic(c.observations.dimension)
    metrics=evaluate(model,env,balanced_resets=True)
    assert metrics['evaluation_unique_layouts']==metrics['evaluation_layouts_available']==16
    assert metrics['evaluation_layout_ids']==','.join(map(str,range(48,64)))
    assert not env.bank.evaluation
    training_ids=env.reset(3);assert env.bank.ids.max()<48
    env.close()


@pytest.mark.parametrize('scenario',['static','team'])
def test_varied_rollout_and_optimizer_are_finite_on_cuda(scenario):
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    c=presentation_config(16,scenario=scenario,rollout_length=8,epochs=1,minibatch_size=32,updates=1)
    env=CUDAEnvironment(c.environment,16);trainer=PPOTrainer(env,c.ppo)
    report=trainer.update()
    assert report['steps']==128 and np.isfinite(report['loss'])
    for p in trainer.model.parameters():assert torch.isfinite(p).all()
    payload=trainer.preview()
    assert payload['layout_id']<48
    assert payload['starts'] and payload['obstacles']
    assert len(payload['routes'])==(2 if scenario=='team' else 1)
    env.close()


def test_layout_hot_path_excludes_host_reads_world_loops_and_geometry_uploads():
    source=Path(__file__).resolve().parents[2]/'src/gpu_robot_platform/environments/layout_bank.py'
    tree=ast.parse(source.read_text(encoding='utf-8-sig'))
    for node in ast.walk(tree):
        if isinstance(node,ast.FunctionDef) and node.name in ('select','masked'):
            for child in ast.walk(node):
                assert not isinstance(child,(ast.For,ast.While,ast.ListComp,ast.GeneratorExp))
                if isinstance(child,ast.Call) and isinstance(child.func,ast.Attribute):
                    assert child.func.attr not in ('cpu','item','tolist','numpy','nonzero','tensor','synchronize')


def test_completed_robot_parking_keeps_each_varied_route_feasible():
    from gpu_robot_platform.environments.specs import CircleObstacle
    config=varied_environment('team')
    for layout in config.episode_layouts:
        for robot in range(2):
            parked=layout.team.routes[1-robot].destinations[-1]
            # Conservative parking region includes uncertainty within goal radius.
            obstacle=CircleObstacle(parked,layout.robot.radius+layout.goal_radius)
            start=layout.team.starts[robot];route=layout.team.routes[robot]
            single=replace(layout,team=None,route=route,
                observations=replace(layout.observations,include_other_robot=False),
                map=replace(layout.map,obstacles=layout.map.obstacles+(obstacle,),start_pool=(start,)))
            assert reachable(single)


def test_preview_omits_padded_waypoint_slots_in_varied_team_layouts():
    c=varied_environment('team',count=8)
    observations=replace(c.observations,max_destinations=3)
    layouts=tuple(replace(layout,observations=observations) for layout in c.episode_layouts)
    c=replace(c,observations=observations,episode_layouts=layouts)
    env=CPUEnvironment(c,1)
    trainer=PPOTrainer(env,presentation_config(1,randomized=False,rollout_length=2,minibatch_size=2).ppo)
    assert len(trainer.preview()['routes'][0])==len(trainer.preview()['routes'][1])==2
    assert trainer.preview()['robot_completed']==[False,False]
    env.close()
