"""Owned, device-resident rollout storage and boundary-aware GAE.

GAE: Schulman et al., High-Dimensional Continuous Control Using Generalized
Advantage Estimation (2015), https://arxiv.org/abs/1506.02438.
Time-limit bootstrapping follows the distinction explained at
https://gymnasium.farama.org/v0.26.3/tutorials/handling_time_limits/.
These are established methods. See docs/references.md for attribution.
"""

import torch


def generalized_advantage_estimation(
    rewards: torch.Tensor, values: torch.Tensor, next_values: torch.Tensor,
    terminated: torch.Tensor, truncated: torch.Tensor,
    gamma: float = 0.99, gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inputs [T,N]; next_values evaluate the pre-reset step observations.

    Termination blocks bootstrap. Truncation permits bootstrap but blocks
    recurrence into the reset episode. The finite rollout cut also bootstraps.
    """
    if rewards.ndim != 2 or min(rewards.shape) < 1:
        raise ValueError("GAE requires [time, environment] tensors")
    for tensor in (values, next_values, terminated, truncated):
        if tensor.shape != rewards.shape or tensor.device != rewards.device:
            raise ValueError("GAE shapes and devices must match")
    if terminated.dtype != torch.bool or truncated.dtype != torch.bool:
        raise ValueError("GAE boundary masks must be bool")
    if not (0 <= gamma <= 1 and 0 <= gae_lambda <= 1):
        raise ValueError("GAE discounts must be in [0,1]")
    advantages = torch.empty_like(rewards)
    carry = torch.zeros_like(rewards[0])
    # Sequential time recurrence; every operation handles all N environments.
    for t in reversed(range(rewards.shape[0])):
        bootstrap = (~terminated[t]).to(rewards.dtype)
        continuation = (~(terminated[t] | truncated[t])).to(rewards.dtype)
        delta = rewards[t] + gamma * bootstrap * next_values[t] - values[t]
        carry = delta + gamma * gae_lambda * continuation * carry
        advantages[t].copy_(carry)
    return advantages, advantages + values


class RolloutBuffer:
    def __init__(self, horizon: int, num_envs: int, observation_dim: int, device):
        if min(horizon, num_envs, observation_dim) < 1:
            raise ValueError("rollout dimensions must be positive")
        self.horizon, self.num_envs = horizon, num_envs
        self.device = torch.device(device)
        shape = (horizon, num_envs)
        self.observations = torch.empty((*shape, observation_dim), device=device)
        self.actions = torch.empty(shape, dtype=torch.int64, device=device)
        self.log_probs = torch.empty(shape, device=device)
        self.rewards = torch.empty(shape, device=device)
        self.values = torch.empty(shape, device=device)
        self.next_values = torch.empty(shape, device=device)
        self.terminated = torch.empty(shape, dtype=torch.bool, device=device)
        self.truncated = torch.empty(shape, dtype=torch.bool, device=device)
        self.advantages = torch.empty(shape, device=device)
        self.returns = torch.empty(shape, device=device)
        self.valid = torch.ones(shape, dtype=torch.bool, device=device)
        self.position = 0

    def finish(self, gamma: float, gae_lambda: float) -> None:
        if self.position != self.horizon:
            raise RuntimeError("only complete rollouts may be optimized")
        advantages, returns = generalized_advantage_estimation(
            self.rewards, self.values, self.next_values,
            self.terminated, self.truncated, gamma, gae_lambda,
        )
        self.advantages.copy_(advantages)
        self.returns.copy_(returns)

    def flattened(self) -> dict[str, torch.Tensor]:
        if self.position != self.horizon:
            raise RuntimeError("rollout is incomplete")
        return {
            "observations": self.observations.flatten(0, 1),
            **{name: getattr(self, name).flatten() for name in (
                "actions", "log_probs", "values", "advantages", "returns", "valid",
            )},
        }
