"""Clipped PPO update; optimizer and minibatches stay on the policy device."""

from dataclasses import dataclass

import torch

from gpu_robot_platform.config.schema import PPOConfig
from gpu_robot_platform.rl.network import ActorCritic
from gpu_robot_platform.rl.rollout import RolloutBuffer


@dataclass(frozen=True)
class Losses:
    total: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    entropy: torch.Tensor


def ppo_loss(
    log_probs, old_log_probs, advantages, values, returns, entropy,
    *, clip_epsilon=0.2, value_coefficient=0.5, entropy_coefficient=0.01,
) -> Losses:
    ratio = (log_probs - old_log_probs).exp()
    policy = -torch.minimum(
        ratio * advantages,
        ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantages,
    ).mean()
    value = 0.5 * (values - returns).square().mean()
    entropy_mean = entropy.mean()
    total = policy + value_coefficient * value - entropy_coefficient * entropy_mean
    return Losses(total, policy, value, entropy_mean)


class PPOOptimizer:
    def __init__(self, model: ActorCritic, config: PPOConfig):
        self.model, self.config = model, config
        self.device = next(model.parameters()).device
        # Capturable keeps Adam's step counters on CUDA too.
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=config.learning_rate, foreach=True,
            capturable=self.device.type == "cuda",
        )
        self.optimizer_steps = 0

    def update(self, rollout: RolloutBuffer, should_stop=lambda: False):
        batch = rollout.flattened()
        advantages = batch["advantages"]
        advantages = (advantages - advantages.mean()) / advantages.std(
            unbiased=False
        ).clamp_min(1e-8)
        size = advantages.numel()
        totals = torch.zeros(4, device=self.device)
        batches = 0
        self.model.train()
        for _ in range(self.config.epochs):
            permutation = torch.randperm(size, device=self.device)
            for start in range(0, size, self.config.minibatch_size):
                if should_stop():
                    return None
                indices = permutation[start:start + self.config.minibatch_size]
                log_probs, entropy, values = self.model.evaluate_actions(
                    batch["observations"][indices], batch["actions"][indices],
                )
                losses = ppo_loss(
                    log_probs, batch["log_probs"][indices], advantages[indices],
                    values, batch["returns"][indices], entropy,
                    clip_epsilon=self.config.clip_epsilon,
                    value_coefficient=self.config.value_coefficient,
                    entropy_coefficient=self.config.entropy_coefficient,
                )
                self.optimizer.zero_grad(set_to_none=True)
                losses.total.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm, foreach=True,
                )
                self.optimizer.step()
                totals.add_(torch.stack((
                    losses.total.detach(), losses.policy.detach(),
                    losses.value.detach(), losses.entropy.detach(),
                )))
                batches += 1
                self.optimizer_steps += 1
        return totals / batches
