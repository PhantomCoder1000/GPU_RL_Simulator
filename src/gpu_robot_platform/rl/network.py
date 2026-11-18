"""Shared actor/critic MLP and categorical policy (batch operations only)."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical


@dataclass(frozen=True)
class PolicyOutput:
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor


class ActorCritic(nn.Module):
    def __init__(self, observation_dim: int, action_count: int = 9, hidden_size: int = 128, coordinate_spec=None):
        super().__init__()
        if min(observation_dim, action_count, hidden_size) < 1:
            raise ValueError("network dimensions must be positive")
        self.observation_dim = observation_dim
        self.action_count = action_count
        self.hidden_size = hidden_size
        self.coordinate_spec = coordinate_spec
        self.coordinate_frame = None
        if coordinate_spec is not None:
            if action_count != 9:
                raise ValueError("coordinate-aware navigation requires nine actions")
            from gpu_robot_platform.rl.coordinates import GoalCoordinateFrame
            self.coordinate_frame = GoalCoordinateFrame(coordinate_spec, observation_dim)
        self.features = nn.Sequential(
            nn.Linear(observation_dim, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, action_count)
        self.critic = nn.Linear(hidden_size, 1)
        for layer in self.features:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=2**0.5)
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.actor.bias)
        nn.init.zeros_(self.critic.bias)

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        permutation = None
        if self.coordinate_frame is not None:
            observations, permutation = self.coordinate_frame(observations)
        features = self.features(observations)
        logits = self.actor(features)
        if permutation is not None:
            logits = logits.gather(-1, permutation)
        return logits, self.critic(features).squeeze(-1)

    def value(self, observations: torch.Tensor) -> torch.Tensor:
        if self.coordinate_frame is not None:
            observations, _ = self.coordinate_frame(observations)
        return self.critic(self.features(observations)).squeeze(-1)

    def act(self, observations: torch.Tensor, *, deterministic: bool = False) -> PolicyOutput:
        logits, values = self(observations)
        # Distribution argument validation otherwise introduces device scalar reads.
        distribution = Categorical(logits=logits, validate_args=False)
        actions = logits.argmax(dim=-1) if deterministic else distribution.sample()
        return PolicyOutput(actions, distribution.log_prob(actions), values)

    def evaluate_actions(self, observations: torch.Tensor, actions: torch.Tensor):
        logits, values = self(observations)
        distribution = Categorical(logits=logits, validate_args=False)
        return distribution.log_prob(actions), distribution.entropy(), values
