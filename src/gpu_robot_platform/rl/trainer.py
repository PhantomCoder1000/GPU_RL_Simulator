"""Training coordinator. GUI preview/metric transfers are explicit boundaries."""

import math
import time

import torch

from gpu_robot_platform.config.schema import PPOConfig
from gpu_robot_platform.rl.network import ActorCritic
from gpu_robot_platform.rl.ppo import PPOOptimizer
from gpu_robot_platform.rl.rollout import RolloutBuffer
from gpu_robot_platform.rl.checkpoint import check_model_compatibility


class PPOTrainer:
    def __init__(self, environment, config: PPOConfig, *, seed=0, model=None):
        self.environment, self.config = environment, config
        self.device = environment.device
        self._team = environment.config.team is not None
        self._policy_lanes = environment.num_envs * (2 if self._team else 1)
        torch.manual_seed(seed)
        observations = environment.reset(seed)
        self.observations = observations.clone()  # Own data; environment results borrow buffers.
        dimension = observations.shape[-1]
        specification = None
        if (environment.config.episode_layouts
                and environment.config.map.width == environment.config.map.height):
            obs = environment.config.observations
            specification = dict(type="goal-quadrant-c4-v1" if self._team else "goal-octant-d4-v1", max_obstacles=obs.max_obstacles,
                slot_size=obs.slot_size, max_destinations=obs.max_destinations, team=self._team)
        self.model = model if model is not None else ActorCritic(dimension, coordinate_spec=specification).to(self.device)
        if model is None:
            self.model.observation_layout = environment.config.observations.layout_id
        check_model_compatibility(self.model, dimension, environment.config.observations.layout_id)
        if next(self.model.parameters()).device != self.device:
            raise ValueError("model and environment devices must match")
        if self.model.observation_dim != dimension or self.model.action_count != 9:
            raise ValueError("model dimensions do not match the navigation environment")
        if config.minibatch_size > config.rollout_horizon * self._policy_lanes:
            raise ValueError("minibatch exceeds rollout batch")
        self.rollout = RolloutBuffer(
            config.rollout_horizon, self._policy_lanes, dimension, self.device,
        )
        self.updater = PPOOptimizer(self.model, config)
        self.total_steps = 0
        self.updates = 0
        # Counts/sums of completed episodes only; cumulative per run.
        self.episode_totals = torch.zeros(7, device=self.device)
        self._previous_totals = [0.0] * 7
        self.episode_ids = torch.zeros(
            environment.num_envs, dtype=torch.int64, device=self.device,
        )
        self._last_preview = 0.0
        self.team_totals = torch.zeros(7, device=self.device)
        self._previous_team_totals = [0.] * 7

    @torch.no_grad()
    def collect(self, should_stop=lambda: False, preview=None) -> bool:
        self.rollout.position = 0
        self.model.eval()
        for t in range(self.config.rollout_horizon):
            if should_stop():
                return False
            self.rollout.observations[t].copy_(self.observations.reshape(self._policy_lanes, -1))
            policy = self.model.act(self.observations)
            result = self.environment.step(policy.actions)
            # Evaluate BEFORE automatic reset; bootstrap is later masked for termination.
            next_values = self.model.value(result.step_observations)
            if self._team:
                self.rollout.valid[t].copy_(result.active.flatten())
                robot_terminated = (result.terminated[:, None] | result.robot_completed | ~result.active).expand(-1, 2)
                robot_truncated = result.truncated[:, None].expand(-1, 2) & result.active & ~robot_terminated
                self.team_totals.add_(torch.cat((result.episode_robot_completed.sum(0),
                    result.episode_destinations_reached.sum(0), result.robot_collisions.sum().view(1),
                    result.obstacle_collisions.sum().view(1), result.active.sum().view(1))).float())
            for name, tensor in (
                ("actions", policy.actions), ("log_probs", policy.log_probs),
                ("values", policy.values), ("next_values", next_values),
                ("rewards", result.rewards), ("terminated", robot_terminated if self._team else result.terminated),
                ("truncated", robot_truncated if self._team else result.truncated),
            ):
                getattr(self.rollout, name)[t].copy_(tensor.flatten())
            ended = result.terminated | result.truncated
            self.episode_totals.add_(torch.stack((
                ended.sum(), result.episode_returns.sum(), result.success.sum(),
                result.episode_lengths.sum(), (result.terminated & ~result.success).sum(),
                result.truncated.sum(),
                (result.episode_destinations_reached.sum() if self.environment.config.route or self._team
                 else torch.zeros((), device=self.device)),
            )).to(torch.float32))
            self.episode_ids.add_(ended.to(torch.int64))
            self.observations.copy_(result.next_observations)
            self.rollout.position = t + 1
            self.total_steps += self.environment.num_envs
            now = time.perf_counter()
            if preview is not None and now - self._last_preview >= 0.125:
                preview(self)  # Explicit, throttled selected-environment display transfer.
                self._last_preview = now
        self.rollout.finish(self.config.gamma, self.config.gae_lambda)
        return True

    def update(self, should_stop=lambda: False, preview=None):
        if not self.collect(should_stop, preview):
            return None
        losses = self.updater.update(self.rollout, should_stop)
        if losses is None:
            return None
        self.updates += 1
        # One metric read per completed PPO update, outside simulation operations.
        values = torch.cat((self.episode_totals, losses)).detach().cpu().tolist()
        if not all(math.isfinite(value) for value in values):
            raise FloatingPointError("non-finite PPO metrics; training stopped")
        episodes, return_sum, successes, lengths, collisions, truncations, destinations = values[:7]
        total, policy, value, entropy = values[7:]
        interval = [current - previous for current, previous in zip(values[:7], self._previous_totals)]
        self._previous_totals = values[:7]
        completed = interval[0]
        metrics = {
            "steps": self.total_steps, "updates": self.updates,
            "optimizer_steps": self.updater.optimizer_steps,
            "episodes": int(episodes), "successful_episodes": int(successes),
            "average_reward": return_sum / episodes if episodes else None,
            "success_rate": successes / episodes if episodes else None,
            "average_episode_length": lengths / episodes if episodes else None,
            "collision_rate": collisions / episodes if episodes else None,
            "truncation_rate": truncations / episodes if episodes else None,
            "interval_episodes": int(completed),
            "interval_average_reward": interval[1] / completed if completed else None,
            "interval_success_rate": interval[2] / completed if completed else None,
            "interval_average_episode_length": interval[3] / completed if completed else None,
            "interval_collision_rate": interval[4] / completed if completed else None,
            "interval_truncation_rate": interval[5] / completed if completed else None,
            "loss": total, "policy_loss": policy, "value_loss": value,
            "entropy": entropy,
        }
        if self.environment.config.route:
            count = len(self.environment.config.route.destinations)
            metrics.update(
                route_success_rate=metrics["success_rate"],
                average_destinations_reached=destinations / episodes if episodes else None,
                destination_completion_rate=destinations / (episodes * count) if episodes else None,
                interval_route_success_rate=metrics["interval_success_rate"],
                interval_average_destinations_reached=interval[6] / completed if completed else None,
                interval_destination_completion_rate=interval[6] / (completed * count) if completed else None,
            )
        if self._team:
            from gpu_robot_platform.rl.team_metrics import team_metrics
            current = self.team_totals.detach().cpu().tolist()
            difference = [a - b for a, b in zip(current, self._previous_team_totals)]
            self._previous_team_totals = current
            metrics.update(team_metrics(current, episodes, metrics["success_rate"], self.environment.config))
            metrics.update({"interval_" + k: v for k, v in
                            team_metrics(difference, completed, metrics["interval_success_rate"], self.environment.config).items()
                            if k not in ("robot_transitions", "robots_per_world")})
            metrics["world_transitions"] = self.total_steps
            metrics["timeouts"] = int(truncations)
            metrics["interval_timeouts"] = int(interval[5])
        return metrics

    def preview(self, index=0):
        """Only selected display state crosses to CPU, never the rollout."""
        from gpu_robot_platform.application.snapshots import selected_snapshot
        return selected_snapshot(self.environment, self.episode_ids, self.total_steps, index)
