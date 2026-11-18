"""Inference-only display session. No optimizer, rollout, or training counters."""
import torch

from gpu_robot_platform.application.snapshots import selected_snapshot


class PolicyPlayback:
    """Eight simulation ticks/s, with terminal outcomes held for eight frames.

    The worker schedules ticks and owns this separate environment. All selected
    tensor reads here are deliberate display transfers, outside the training path.
    """
    interval_seconds = .125

    def __init__(self, environment, model, training_steps, *, seed=991, source='best saved policy'):
        self.environment, self.model = environment, model
        self.training_steps, self.source = training_steps, source
        self.episode_ids = torch.zeros(environment.num_envs, dtype=torch.int64, device=environment.device)
        if getattr(environment, 'bank', None) is not None:
            environment.bank.evaluation = True
        self.observations = environment.reset(seed).clone()
        self.ticks = 0
        self._held = None
        self._held_index = -1
        self._hold_frames = 0
        self.model.eval()

    def preview(self, index):
        payload = selected_snapshot(self.environment, self.episode_ids, self.training_steps, index)
        payload.update(mode='playback', policy_source=self.source, playback_ticks=self.ticks)
        return payload

    @torch.no_grad()
    def advance(self, index=0):
        if self._hold_frames and index == self._held_index:
            self._hold_frames -= 1
            return dict(self._held)
        self._hold_frames = 0
        before = self.preview(index)
        result = self.environment.step(self.model.act(self.observations, deterministic=True).actions)
        self.observations.copy_(result.next_observations)
        ended = result.terminated | result.truncated
        self.episode_ids.add_(ended.to(torch.int64))
        self.ticks += 1
        if not bool(ended[index].detach().cpu()):
            return self.preview(index)
        # The environment has already reset. Decode the selected terminal
        # observation so the real outcome remains visible before the next episode.
        obs = result.step_observations[index].detach().cpu().tolist()
        team = self.environment.config.team is not None
        rows = obs if team else [obs]
        world = self.environment.config.map
        positions = [[row[0]*world.width, row[1]*world.height] for row in rows]
        targets = [[(row[0]+row[2])*world.width, (row[1]+row[3])*world.height] for row in rows]
        payload = dict(before)
        payload.update(robot=positions[0], target=targets[0],
                       episode_step=int(result.episode_lengths[index].cpu()), playback_ticks=self.ticks)
        count = len(world.obstacles)+len(world.dynamic_obstacles)
        slot = self.environment.config.observations.slot_size
        payload['obstacles'] = [
            [rows[0][4+j*slot]*world.width+positions[0][0],
             rows[0][5+j*slot]*world.height+positions[0][1],
             rows[0][6+j*slot]*min(world.width,world.height)] for j in range(count)]
        if team:
            payload.update(robots=positions, targets=targets,
                robot_progress=result.episode_destinations_reached[index].cpu().tolist(),
                robot_completed=result.episode_robot_completed[index].cpu().tolist())
        elif self.environment.config.route:
            payload['route_progress'] = int(result.episode_destinations_reached[index].cpu())
        outcome = 'success' if bool(result.success[index].cpu()) else 'timeout' if bool(result.truncated[index].cpu()) else 'collision'
        payload['episode_outcome'] = outcome
        self._held, self._held_index, self._hold_frames = payload, index, 8
        return dict(payload)

    def close(self):
        self.environment.close()
