"""Deterministic argmax evaluation, one first episode per parallel lane."""

import torch


def _initial_observations(environment, seed, balanced_resets):
    observations = environment.reset(seed)
    if balanced_resets:
        world = environment.config.map
        pairs = len(world.start_pool) * len(world.target_pool)
        if environment.num_envs % pairs:
            raise ValueError("balanced evaluation count must be a multiple of reset-pair count")
        # Setup only. Each configured pair is represented equally; all indexing
        # and state assignment are batched on the environment device.
        starts = environment.state.start_pool
        targets = environment.state.target_pool
        indices = torch.arange(environment.num_envs, device=environment.device)
        environment.set_state(
            starts[(indices // len(world.target_pool)) % len(world.start_pool)],
            target_positions=targets[indices % len(world.target_pool)],
        )
        # Public API observes the loaded state while preserving every row.
        observations = environment.reset_mask(torch.zeros(
            environment.num_envs, dtype=torch.bool, device=environment.device,
        ))
    return observations.clone()


@torch.no_grad()
def evaluate(model, environment, *, seed=123, balanced_resets=False):
    if next(model.parameters()).device != environment.device:
        raise ValueError("evaluation model and environment must share a device")
    was_training = model.training
    model.eval()
    try:
        observations = _initial_observations(environment, seed, balanced_resets)
        completed = torch.zeros(
            environment.num_envs, dtype=torch.bool, device=environment.device,
        )
        returns = torch.zeros(environment.num_envs, device=environment.device)
        successes = torch.zeros_like(returns)
        lengths = torch.zeros_like(returns)
        collisions = torch.zeros_like(returns)
        truncations = torch.zeros_like(returns)
        # Fixed bound avoids extracting a CUDA done scalar every step.
        for _ in range(environment.config.max_episode_steps):
            result = environment.step(model.act(observations, deterministic=True).actions)
            first_end = (~completed) & (result.terminated | result.truncated)
            returns.copy_(torch.where(first_end, result.episode_returns, returns))
            successes.copy_(torch.where(first_end, result.success.float(), successes))
            lengths.copy_(torch.where(first_end, result.episode_lengths.float(), lengths))
            collisions.copy_(torch.where(
                first_end, (result.terminated & ~result.success).float(), collisions,
            ))
            truncations.copy_(torch.where(first_end, result.truncated.float(), truncations))
            completed.logical_or_(first_end)
            observations.copy_(result.next_observations)
        reward, success, length, collision, truncation, success_count, complete_count = (
            torch.stack((
                returns.mean(), successes.mean(), lengths.mean(),
                collisions.mean(), truncations.mean(), successes.sum(), completed.sum(),
            )).cpu().tolist()
        )
        if int(complete_count) != environment.num_envs:
            raise RuntimeError("evaluation did not complete every first episode")
        return {
            "episodes": environment.num_envs, "successful_episodes": int(success_count),
            "average_reward": reward, "success_rate": success,
            "average_episode_length": length, "collision_rate": collision,
            "truncation_rate": truncation,
        }
    finally:
        model.train(was_training)
