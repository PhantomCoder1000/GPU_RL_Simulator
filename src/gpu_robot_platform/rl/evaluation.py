"""Deterministic argmax evaluation, one first episode per parallel lane."""

import torch


@torch.no_grad()
def evaluate(model, environment, *, seed=123):
    if next(model.parameters()).device != environment.device:
        raise ValueError("evaluation model and environment must share a device")
    was_training = model.training
    model.eval()
    try:
        observations = environment.reset(seed).clone()
        completed = torch.zeros(
            environment.num_envs, dtype=torch.bool, device=environment.device,
        )
        returns = torch.zeros(environment.num_envs, device=environment.device)
        successes = torch.zeros_like(returns)
        lengths = torch.zeros_like(returns)
        # Fixed bound avoids extracting a CUDA done scalar every step.
        for _ in range(environment.config.max_episode_steps):
            result = environment.step(model.act(observations, deterministic=True).actions)
            first_end = (~completed) & (result.terminated | result.truncated)
            returns.copy_(torch.where(first_end, result.episode_returns, returns))
            successes.copy_(torch.where(first_end, result.success.float(), successes))
            lengths.copy_(torch.where(first_end, result.episode_lengths.float(), lengths))
            completed.logical_or_(first_end)
            observations.copy_(result.next_observations)
        reward, success, length = torch.stack((
            returns.mean(), successes.mean(), lengths.mean(),
        )).cpu().tolist()
        return {
            "episodes": environment.num_envs, "average_reward": reward,
            "success_rate": success, "average_episode_length": length,
        }
    finally:
        model.train(was_training)
