"""Exact D4 symmetry tests for learned-policy coordinate frames and checkpoints."""
from math import sqrt
import numpy as np
import pytest
import torch

from gpu_robot_platform.rl.coordinates import GoalCoordinateFrame
from gpu_robot_platform.rl.network import ActorCritic
from gpu_robot_platform.rl.checkpoint import save_model,load_model

SPEC=dict(type='goal-octant-d4-v1',max_obstacles=2,slot_size=6,max_destinations=2,team=True)
# Positions/velocities are vector pairs; every other slot is scalar.
PAIRS=[(0,1),(2,3),(4,5),(8,9),(10,11),(14,15),(18,19),(21,22),(24,25),(27,28),(29,30)]


def observation():
    obs=np.zeros(32,dtype=np.float32)
    obs[:4]=[.2,.3,.6,.2]
    obs[4:16]=[-.1,.25,.05,1,.2,-.3,.1,-.4,.08,1,-.6,.2]
    obs[16:24]=[.5,1,.6,.2,1,.7,-.1,1]
    obs[24:]=[.3,-.4,1,.2,-.6,-.5,.4,0]
    return obs


def transformed(obs,turns,mirror):
    result=obs.copy()
    for i,j in PAIRS:
        x,y=obs[i],obs[j]
        if i==0:x-=.5;y-=.5
        if mirror:y=-y
        for _ in range(turns):x,y=-y,x
        if i==0:x+=.5;y+=.5
        result[i],result[j]=x,y
    return result


def world_action(action,turns,mirror):
    if action==0:return 0
    heading=action-1
    if mirror:heading=-heading
    return 1+(heading+2*turns)%8


@pytest.mark.parametrize('turns',range(4))
@pytest.mark.parametrize('mirror',[False,True])
def test_all_vector_fields_and_action_directions_preserve_exact_square_symmetries(turns,mirror):
    frame=GoalCoordinateFrame(SPEC,32)
    base=torch.tensor(observation())
    changed=torch.tensor(transformed(observation(),turns,mirror))
    canonical,permutation=frame(changed[None])
    torch.testing.assert_close(canonical[0],base,atol=2e-7,rtol=1e-6)
    for action in range(9):
        assert permutation[0,world_action(action,turns,mirror)]==action
    assert torch.equal(canonical[0,[6,7,12,13,16,17,20,23,26,31]],base[[6,7,12,13,16,17,20,23,26,31]])


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_policy_logits_values_gradients_and_checkpoint_match_under_symmetry(device,tmp_path):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    model=ActorCritic(32,coordinate_spec=SPEC).to(device)
    batch=torch.tensor(np.stack([transformed(observation(),r,m) for m in (False,True) for r in range(4)]),device=device)
    logits,values=model(batch)
    original,_=model(torch.tensor(observation()[None],device=device))
    for i,(mirror,turns) in enumerate((m,r) for m in (False,True) for r in range(4)):
        for action in range(9):
            torch.testing.assert_close(logits[i,world_action(action,turns,mirror)],original[0,action])
    torch.testing.assert_close(values,values[0].expand_as(values),atol=1e-6,rtol=1e-5)
    logits.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.observation_layout='symmetry-test'
    save_model(model,tmp_path/'canonical.pt')
    restored=load_model(tmp_path/'canonical.pt',device)
    assert restored.coordinate_spec==SPEC
    torch.testing.assert_close(restored(batch)[0],logits)
    raw=ActorCritic(32);save_model(raw,tmp_path/'raw.pt')
    assert load_model(tmp_path/'raw.pt','cpu').coordinate_frame is None


def test_unknown_or_wrong_coordinate_specification_is_rejected():
    with pytest.raises(ValueError):GoalCoordinateFrame({**SPEC,'type':'unknown'},32)
    with pytest.raises(ValueError):GoalCoordinateFrame(SPEC,33)


def test_team_frame_retains_handedness_while_preserving_all_quarter_rotations():
    spec={**SPEC,'type':'goal-quadrant-c4-v1'}
    frame=GoalCoordinateFrame(spec,32)
    base=torch.tensor(observation())
    for turns in range(4):
        actual,permutation=frame(torch.tensor(transformed(observation(),turns,False))[None])
        torch.testing.assert_close(actual[0],base,atol=2e-7,rtol=1e-6)
        for action in range(9):assert permutation[0,world_action(action,turns,False)]==action
    # Reflecting robot roles must not force identical observations/actions.
    # Team passing decisions need the sign of the lateral geometry.
    mirrored,_=frame(torch.tensor(transformed(observation(),2,True))[None])
    assert not torch.allclose(mirrored[0],base)
    assert mirrored[0,3]<0 and base[3]>0


def test_coordinate_checkpoint_version_prevents_older_raw_readers_from_accepting_it(tmp_path):
    model=ActorCritic(32,coordinate_spec=SPEC)
    save_model(model,tmp_path/'model.pt')
    payload=torch.load(tmp_path/'model.pt',weights_only=True)
    assert payload['format_version']==2 and payload['coordinate_spec']==SPEC
    payload['coordinate_spec']=None
    torch.save(payload,tmp_path/'missing.pt')
    with pytest.raises(ValueError,match='coordinate specification'):load_model(tmp_path/'missing.pt','cpu')
    with pytest.raises(ValueError,match='nine actions'):ActorCritic(32,action_count=3,coordinate_spec=SPEC)
