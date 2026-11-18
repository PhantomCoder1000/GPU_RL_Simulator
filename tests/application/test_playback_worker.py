"""Real spawned CUDA lifecycle: train -> replay -> stop -> load -> reset."""
import hashlib
import multiprocessing as mp
from pathlib import Path
import queue
import time
from dataclasses import replace

import pytest
import torch

from gpu_robot_platform.application.presentation_config import presentation_config
from gpu_robot_platform.application.worker import compute_worker


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_worker_replays_best_policy_without_changing_saved_training_and_handles_commands(tmp_path):
    context=mp.get_context('spawn')
    commands,events,metrics,previews=context.Queue(16),context.Queue(32),context.Queue(2),context.Queue(1)
    selected=context.Value('i',0);stop,shutdown=context.Event(),context.Event()
    process=context.Process(target=compute_worker,args=(commands,events,metrics,previews,selected,stop,shutdown))
    config=presentation_config(16,scenario='team',updates=1,rollout_length=2,epochs=1,minibatch_size=32)
    config=replace(config,name='worker-integration-test',evaluation=replace(config.evaluation,episodes=16))
    output=tmp_path/'playback-run'
    def event(kind,timeout=30):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            try:item=events.get(timeout=.2)
            except queue.Empty:continue
            assert item['kind']!='error',item
            if item['kind']==kind:return item
        raise AssertionError(f'No {kind} event')
    def frame(run_id,min_ticks=1,timeout=10):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            try:item=previews.get(timeout=.2)
            except queue.Empty:continue
            if item.get('mode')=='playback' and item['run_id']==run_id and item['playback_ticks']>=min_ticks:return item
        raise AssertionError('Playback did not advance')
    process.start()
    try:
        event('ready')
        commands.put({'kind':'start','config':config,'run_id':1,'output_directory':str(output)})
        finished=event('finished')
        assert finished['steps']==32
        assert event('playback_started')['policy_source']=='best saved policy'
        first=frame(1)
        names=['training.csv','evaluation.csv','summary.json','policy_best.pt','policy_final.pt']
        hashes={name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in names}
        selected.value=7
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            later=frame(1,min_ticks=first['playback_ticks']+2)
            if later['index']==7:break
        assert later['index']==7 and later['steps']==32
        assert hashes=={name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in names}
        stop.set();event('playback_stopped')
        stop.clear()
        commands.put({'kind':'load','path':str(output/'policy_best.pt'),'config':config,'run_id':2,
                      'observation_dim':44,'observation_layout':config.environment.observations.layout_id})
        event('loaded');event('playback_started')
        assert frame(2)['policy_source']=='loaded policy'
        stop.set();commands.put({'kind':'reset'});event('reset')
        commands.put({'kind':'save','path':str(tmp_path/'should-not-exist.pt')})
        error=events.get(timeout=5)
        assert error['kind']=='error' and 'train or load' in error['message']
        assert not (tmp_path/'should-not-exist.pt').exists()
    finally:
        stop.set();shutdown.set();process.join(timeout=10)
        if process.is_alive():process.terminate();process.join(timeout=5)
        for channel in (commands,events,metrics,previews):channel.cancel_join_thread();channel.close()
