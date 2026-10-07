"""Training coordinator. GUI preview/metric transfers are explicit boundaries."""

import math
import time

import torch

from gpu_robot_platform.config.schema import PPOConfig
from gpu_robot_platform.rl.network import ActorCritic
from gpu_robot_platform.rl.ppo import PPOOptimizer
from gpu_robot_platform.rl.rollout import RolloutBuffer


class PPOTrainer:
    def __init__(self, environment, config: PPOConfig, *, seed=0, model=None):
        self.environment, self.config = environment, config
        self.device = environment.device
        torch.manual_seed(seed)
        observations = environment.reset(seed)
        self.observations = observations.clone()  # Own data; environment results borrow buffers.
        dimension = observations.shape[-1]
        self.model = model if model is not None else ActorCritic(dimension).to(self.device)
        if next(self.model.parameters()).device != self.device:
            raise ValueError("model and environment devices must match")
        if self.model.observation_dim != dimension or self.model.action_count != 9:
            raise ValueError("model dimensions do not match the navigation environment")
        if config.minibatch_size > config.rollout_horizon * environment.num_envs:
            raise ValueError("minibatch exceeds rollout batch")
        self.rollout = RolloutBuffer(
            config.rollout_horizon, environment.num_envs, dimension, self.device,
        )
        self.updater = PPOOptimizer(self.model, config)
        self.total_steps = 0
        self.updates = 0
        # [completed episodes, return sum, successful episodes]; cumulative per run.
        self.episode_totals = torch.zeros(3, device=self.device)
        self.episode_ids = torch.zeros(
            environment.num_envs, dtype=torch.int64, device=self.device,
        )
        self._last_preview = 0.0

    @torch.no_grad()
    def collect(self, should_stop=lambda: False, preview=None) -> bool:
        self.rollout.position = 0
        self.model.eval()
        for t in range(self.config.rollout_horizon):
            if should_stop():
                return False
            self.rollout.observations[t].copy_(self.observations)
            policy = self.model.act(self.observations)
            result = self.environment.step(policy.actions)
            # Evaluate BEFORE automatic reset; bootstrap is later masked for termination.
            next_values = self.model.value(result.step_observations)
            for name, tensor in (
                ("actions", policy.actions), ("log_probs", policy.log_probs),
                ("values", policy.values), ("next_values", next_values),
                ("rewards", result.rewards), ("terminated", result.terminated),
                ("truncated", result.truncated),
            ):
                getattr(self.rollout, name)[t].copy_(tensor)
            ended = result.terminated | result.truncated
            self.episode_totals.add_(torch.stack((
                ended.sum(), result.episode_returns.sum(), result.success.sum(),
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
        episodes, return_sum, successes, total, policy, value, entropy = values
        return {
            "steps": self.total_steps, "updates": self.updates,
            "optimizer_steps": self.updater.optimizer_steps,
            "episodes": int(episodes), "successful_episodes": int(successes),
            "average_reward": return_sum / episodes if episodes else None,
            "success_rate": successes / episodes if episodes else None,
            "loss": total, "policy_loss": policy, "value_loss": value,
            "entropy": entropy,
        }

    def preview(self, index=0):
        """Only selected display state crosses to CPU, never the rollout."""
        if not 0 <= index < self.environment.num_envs:
            raise ValueError("selected environment is out of range")
        snapshot = self.environment.snapshot((index,))
        return {
            "index": index, "robot": snapshot.robot_positions[0],
            "target": snapshot.target_positions[0],
            "episode_step": snapshot.episode_steps[0],
            "episode_id": int(self.episode_ids[index].detach().cpu()),
            "steps": self.total_steps,
        }
