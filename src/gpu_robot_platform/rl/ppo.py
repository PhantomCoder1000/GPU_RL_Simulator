"""Clipped PPO update; optimizer and minibatches stay on the policy device.

Algorithm: Schulman et al., Proximal Policy Optimization Algorithms (2017),
https://arxiv.org/abs/1707.06347. PPO is an established method, not a new
algorithm contributed by this project. See docs/references.md for attribution.
"""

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
    *, weights=None, clip_epsilon=0.2, value_coefficient=0.5, entropy_coefficient=0.01,
) -> Losses:
    if weights is not None:
        enabled = weights > 0
        # Mask BEFORE exponentiation/squaring: zero * inf would still be NaN.
        log_probs = torch.where(enabled, log_probs, 0.)
        old_log_probs = torch.where(enabled, old_log_probs, 0.)
        advantages = torch.where(enabled, advantages, 0.)
        values = torch.where(enabled, values, 0.)
        returns = torch.where(enabled, returns, 0.)
        entropy = torch.where(enabled, entropy, 0.)
    def mean(tensor):
        if weights is None:
            return tensor.mean()
        return (tensor * weights).sum() / weights.sum().clamp_min(1)
    ratio = (log_probs - old_log_probs).exp()
    policy = -mean(torch.minimum(
        ratio * advantages,
        ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantages,
    ))
    value = 0.5 * mean((values - returns).square())
    entropy_mean = mean(entropy)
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
        advantages = torch.where(batch["valid"], batch["advantages"], 0.)
        weights = batch["valid"].to(advantages.dtype)
        count = weights.sum().clamp_min(1)
        average = (advantages * weights).sum() / count
        variance = ((advantages - average).square() * weights).sum() / count
        advantages = (advantages - average) / variance.sqrt().clamp_min(1e-8)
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
                    values, batch["returns"][indices], entropy, weights=weights[indices],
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
