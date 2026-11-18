"""Shared-policy masks, GAE, finite CUDA updates, checkpoint and result contracts."""
from dataclasses import replace
from types import SimpleNamespace
import csv
import json

import pytest
import torch

from gpu_robot_platform.application.presentation_config import presentation_config
from gpu_robot_platform.environments.cpu_env import CPUEnvironment
from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
from gpu_robot_platform.rl.trainer import PPOTrainer
from gpu_robot_platform.rl.network import ActorCritic
from gpu_robot_platform.rl.ppo import ppo_loss
from gpu_robot_platform.rl.evaluation import evaluate
from gpu_robot_platform.rl.checkpoint import save_model, load_model, check_model_compatibility
from gpu_robot_platform.rl.cli import build_parser, build_training_config
from gpu_robot_platform.storage.run_results import RunResults
from gpu_robot_platform.visualization.learning_curves import build_learning_figure, _read_rows


def config():
    return presentation_config(4,scenario='team',randomized=False,rollout_length=4,epochs=1,minibatch_size=8,updates=1)


def test_inactive_loss_gradients_are_zero():
    log=torch.tensor([.1,100.],requires_grad=True)
    value=torch.tensor([.2,1000.],requires_grad=True)
    entropy=torch.tensor([.3,1000.],requires_grad=True)
    loss=ppo_loss(log,torch.zeros(2),torch.tensor([1.,1e20]),value,torch.zeros(2),entropy,
                  weights=torch.tensor([1.,0.]))
    loss.total.backward()
    assert log.grad[1] == value.grad[1] == entropy.grad[1] == 0
    assert torch.isfinite(loss.total)


@pytest.mark.parametrize('limit',[2,80])
def test_completion_and_shared_timeout_gae_masks(limit):
    c=config(); env=CPUEnvironment(replace(c.environment,max_episode_steps=limit),1)
    trainer=PPOTrainer(env,replace(c.ppo,rollout_horizon=2,minibatch_size=2))
    env.set_state(torch.tensor([[[4.25,2.],[5.,4.]]]),route_indices=torch.tensor([[1,0]]))
    trainer.observations.copy_(env.observe())
    # Analytically checkable test fixture, never used in production or validation.
    trainer.model.value=lambda obs: obs[...,2]
    trainer.model.act=lambda obs: SimpleNamespace(actions=torch.tensor([[1,0]]),
        log_probs=torch.zeros(1,2),values=obs[...,2])
    assert trainer.collect()
    b=trainer.rollout
    assert b.valid.tolist()==[[True,True],[False,True]]
    assert b.terminated[:,0].all()
    assert b.rewards[1,0]==0
    assert b.advantages[0,0] == pytest.approx(float(b.rewards[0,0]-b.values[0,0]))
    assert not b.truncated[0].any()
    assert bool(b.truncated[1,1]) == (limit==2)
    assert not b.truncated[1,0]
    if limit==2:
        expected=b.rewards[1,1]+c.ppo.gamma*b.next_values[1,1]-b.values[1,1]
        assert b.advantages[1,1]==pytest.approx(float(expected))
    env.close()


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_finite_optimizer_and_active_sample_counts(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    c=config(); env=CPUEnvironment(c.environment,4) if device=='cpu' else CUDAEnvironment(c.environment,4)
    trainer=PPOTrainer(env,c.ppo)
    before=[p.detach().clone() for p in trainer.model.parameters()]
    metrics=trainer.update()
    assert metrics['steps']==metrics['world_transitions']==16
    assert metrics['robot_transitions']==32
    assert trainer.rollout.valid.shape==(4,8)
    assert trainer.rollout.observations.device==env.device
    assert any(not torch.equal(a,b) for a,b in zip(before,trainer.model.parameters()))
    assert all(torch.isfinite(p).all() for p in trainer.model.parameters())
    assert metrics['team_success_rate'] is None
    env.close()


def test_evaluation_counts_only_first_shared_episodes():
    c=config();env=CPUEnvironment(c.environment,4);model=ActorCritic(44)
    model.act=lambda obs,deterministic=True: SimpleNamespace(actions=torch.tensor([[1,5]]*4))
    metrics=evaluate(model,env,balanced_resets=True)
    assert metrics['episodes']==metrics['successful_episodes']==4
    assert metrics['success_rate']==metrics['team_success_rate']==1
    assert metrics['robot_1_completion_rate']==metrics['robot_2_completion_rate']==1
    assert metrics['average_destinations_reached']==4
    assert metrics['robot_1_average_destinations_reached']==2
    assert metrics['average_episode_length']==13
    assert metrics['world_transitions']==52 and metrics['robot_transitions']==104
    assert metrics['robot_robot_collisions']==metrics['obstacle_boundary_collisions']==metrics['timeouts']==0
    env.close()


def test_cli_checkpoint_and_preview_contracts(tmp_path):
    args=build_parser().parse_args(['--config','config/two_robots.json','--scenario','team','--balanced-evaluation'])
    c,_,validation=build_training_config(args)
    assert c.environment.team and validation
    env=CPUEnvironment(config().environment,1);trainer=PPOTrainer(env,replace(c.ppo,minibatch_size=2))
    preview=trainer.preview()
    assert preview['robots']==[[1.,2.],[5.,4.]]
    assert preview['robot_progress']==[0,0] and preview['robot_completed']==[False,False]
    save_model(trainer.model,tmp_path/'team.pt')
    restored=load_model(tmp_path/'team.pt','cpu')
    check_model_compatibility(restored,44,c.environment.observations.layout_id)
    for dimension,layout in [(68,'navigation-static-v1'),(100,'navigation-motion-v2'),(114,'navigation-route-v3-motion-m16-r4'),(44,'navigation-route-v3-static-m8-r2'),(44,None)]:
        old=ActorCritic(dimension);old.observation_layout=layout
        with pytest.raises(ValueError):check_model_compatibility(old,44,c.environment.observations.layout_id)
    env.close()


def test_saved_metrics_and_graphs_match_first_episode_measurements(tmp_path):
    c=config();c=replace(c,environment=replace(c.environment,max_episode_steps=2))
    env=CPUEnvironment(c.environment,4);trainer=PPOTrainer(env,c.ppo)
    train=trainer.update(); measured=evaluate(trainer.model,env)
    run=RunResults(tmp_path,c,'cpu',origin='correctness-test',fresh_policy=True,output=tmp_path/'run')
    run.record({'event':'training',**train})
    run.record({'event':'evaluation','steps':trainer.total_steps,'update':1,**measured})
    summary=run.finish('finished',trainer.model)
    assert 'plot_error' not in summary
    assert summary['last_evaluation']['team_success_rate']==measured['team_success_rate']
    metadata=json.loads((run.directory/'metadata.json').read_text())
    assert metadata['robots_per_world']==2 and metadata['parallel_world_count']==4
    assert metadata['observation_shape']==[4,2,44]
    assert metadata['configuration']['environment']['team']['starts'][1]=={'x':5.,'y':4.}
    assert metadata['policy_architecture']['observation_dim']==44
    rows=_read_rows(run.directory/'evaluation.csv')
    assert rows[0]['robot_1_completion_rate']==measured['robot_1_completion_rate']
    assert rows[0]['robot_robot_collision_rate']==measured['robot_robot_collision_rate']
    figure=build_learning_figure(metadata,_read_rows(run.directory/'training.csv'),rows)
    assert len(figure.axes)==18
    for axis in figure.axes:
        for line in axis.lines:
            assert len(line.get_xdata())==1
    assert figure.axes[2].get_ylabel()=='Team success (%)'
    assert (run.directory/'learning_curves.png').stat().st_size>1000
    assert (run.directory/'learning_curves.svg').stat().st_size>1000
    with pytest.raises(FileExistsError):
        RunResults(tmp_path,c,'cpu',origin='correctness-test',fresh_policy=True,output=run.directory)
    figure.clear();env.close()
