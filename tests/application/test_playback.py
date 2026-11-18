"""Inference playback preserves weights, counters and true terminal outcomes."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gpu_robot_platform.application.playback import PolicyPlayback
from gpu_robot_platform.application.presentation_config import presentation_config
from gpu_robot_platform.environments.cpu_env import CPUEnvironment
from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
from gpu_robot_platform.rl.network import ActorCritic


@pytest.mark.parametrize('scenario',['static','dynamic','route','team'])
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_playback_moves_without_optimizer_or_weight_updates(scenario,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    config=presentation_config(4,scenario=scenario,updates=1,rollout_length=2,minibatch_size=2)
    env=CPUEnvironment(config.environment,4) if device=='cpu' else CUDAEnvironment(config.environment,4)
    model=ActorCritic(config.environment.observations.dimension).to(env.device)
    weights=[p.detach().clone() for p in model.parameters()]
    replay=PolicyPlayback(env,model,12345)
    for _ in range(12):
        payload=replay.advance(0)
        assert payload['steps']==12345 and payload['mode']=='playback'
        assert payload['layout_id']>=48
        assert len(payload['robots'])==2 if scenario=='team' else 'robots' not in payload
    assert replay.ticks>1
    assert not hasattr(replay,'optimizer') and not hasattr(replay,'rollout')
    assert all(torch.equal(a,b) for a,b in zip(weights,model.parameters()))
    assert all(p.grad is None for p in model.parameters())
    replay.close()


def test_completed_episode_is_displayed_before_reset_and_never_faked():
    c=presentation_config(1,scenario='team',randomized=False,updates=1,rollout_length=2,minibatch_size=2)
    env=CPUEnvironment(c.environment,1);model=ActorCritic(44)
    # A controlled action fixture tests final-frame decoding only.
    model.act=lambda obs,deterministic=True:SimpleNamespace(actions=torch.tensor([[1,5]]))
    replay=PolicyPlayback(env,model,600)
    env.set_state(torch.tensor([[[4.25,2.],[1.75,4.]]]),route_indices=torch.tensor([[1,1]]))
    replay.observations.copy_(env.observe())
    terminal=replay.advance()
    assert terminal['episode_outcome']=='success'
    assert terminal['robot_completed']==[True,True]
    assert terminal['robot_progress']==[2,2]
    assert terminal['robots'][0]==pytest.approx([4.5,2.])
    assert terminal['robots'][1]==pytest.approx([1.5,4.])
    assert env.state.robot_positions[0,0].tolist()==[1.,2.]
    for _ in range(8):
        assert replay.advance()==terminal
        assert replay.ticks==1
    new=replay.advance()
    assert new['episode_id']==1 and 'episode_outcome' not in new
    assert new['steps']==600 and replay.ticks==2
    replay.close()


@pytest.mark.parametrize('collision',[False,True])
def test_failed_episodes_are_labeled_and_terminal_obstacles_use_final_phase(collision):
    c=presentation_config(1,scenario='team',randomized=False,updates=1,rollout_length=2,minibatch_size=2)
    env=CPUEnvironment(replace(c.environment,max_episode_steps=1),1)
    model=ActorCritic(44)
    model.act=lambda obs,deterministic=True:SimpleNamespace(actions=torch.tensor([[5,0] if collision else [0,0]]))
    replay=PolicyPlayback(env,model,99)
    if collision:
        env.set_state(torch.tensor([[[.21,2.],[5.,4.]]]))
        replay.observations.copy_(env.observe())
    payload=replay.advance()
    assert payload['episode_outcome']==('collision' if collision else 'timeout')
    assert payload['robot_completed']==[False,False]
    assert payload['obstacles'][1][0]==pytest.approx(2.125,abs=1e-5)
    assert env.state.obstacles[0,1,0]==2.
    replay.close()


def test_terminal_layout_stays_with_its_real_routes_and_origin_markers():
    c=presentation_config(1,scenario='team',updates=1,rollout_length=2,minibatch_size=2)
    layouts=tuple(replace(l,max_episode_steps=1) for l in c.environment.episode_layouts)
    config=replace(c.environment,max_episode_steps=1,episode_layouts=layouts)
    env=CPUEnvironment(config,1);model=ActorCritic(44)
    model.act=lambda obs,deterministic=True:SimpleNamespace(actions=torch.zeros(1,2,dtype=torch.int64))
    replay=PolicyPlayback(env,model,100)
    env.set_layout_ids(torch.tensor([51]));replay.observations.copy_(env.observe())
    before=replay.preview(0);terminal=replay.advance()
    assert terminal['layout_id']==before['layout_id']==51
    assert terminal['starts']==before['starts'] and terminal['routes']==before['routes']
    assert env.bank.ids[0]!=51
    replay.close()
