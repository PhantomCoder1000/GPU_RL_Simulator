"""Deterministic argmax evaluation, one first episode per parallel lane."""

import torch


def _initial_observations(environment, seed, balanced_resets):
    bank = getattr(environment, "bank", None)
    if bank is not None:
        bank.evaluation = True
        observations = environment.reset(seed)
        if balanced_resets:
            if environment.num_envs % (bank.count-bank.training_count):
                raise ValueError("balanced evaluation count must be a multiple of held-out layout count")
            ids = torch.arange(environment.num_envs, device=environment.device) % (bank.count-bank.training_count) + bank.training_count
            observations = environment.set_layout_ids(ids)
        return observations.clone()
    observations = environment.reset(seed)
    if balanced_resets and not environment.config.team:
        world = environment.config.map
        target_count = 1 if environment.config.route else len(world.target_pool)
        pairs = len(world.start_pool) * target_count
        if environment.num_envs % pairs:
            raise ValueError("balanced evaluation count must be a multiple of reset-pair count")
        # Setup only. Each configured pair is represented equally; all indexing
        # and state assignment are batched on the environment device.
        starts = environment.state.start_pool
        targets = environment.state.target_pool
        indices = torch.arange(environment.num_envs, device=environment.device)
        selected_starts = starts[(indices // target_count) % len(world.start_pool)]
        if environment.config.route:
            environment.set_state(selected_starts)
        else:
            environment.set_state(selected_starts, target_positions=targets[indices % target_count])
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
    bank = getattr(environment, "bank", None)
    was_evaluation = bank.evaluation if bank is not None else False
    model.eval()
    try:
        if environment.config.team:
            return _evaluate_team(model, environment, seed, balanced_resets)
        observations = _initial_observations(environment, seed, balanced_resets)
        initial_layout_ids = environment.bank.ids.clone() if getattr(environment, "bank", None) is not None else None
        completed = torch.zeros(
            environment.num_envs, dtype=torch.bool, device=environment.device,
        )
        returns = torch.zeros(environment.num_envs, device=environment.device)
        successes = torch.zeros_like(returns)
        lengths = torch.zeros_like(returns)
        collisions = torch.zeros_like(returns)
        truncations = torch.zeros_like(returns)
        destinations = torch.zeros_like(returns)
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
            if environment.config.route:
                destinations.copy_(torch.where(first_end, result.episode_destinations_reached.float(), destinations))
            completed.logical_or_(first_end)
            observations.copy_(result.next_observations)
        reward, success, length, collision, truncation, success_count, complete_count, destination_count = (
            torch.stack((
                returns.mean(), successes.mean(), lengths.mean(),
                collisions.mean(), truncations.mean(), successes.sum(), completed.sum(),
                destinations.mean(),
            )).cpu().tolist()
        )
        if int(complete_count) != environment.num_envs:
            raise RuntimeError("evaluation did not complete every first episode")
        metrics = {
            "episodes": environment.num_envs, "successful_episodes": int(success_count),
            "average_reward": reward, "success_rate": success,
            "average_episode_length": length, "collision_rate": collision,
            "truncation_rate": truncation,
        }
        if environment.config.route:
            metrics.update(route_success_rate=success, average_destinations_reached=destination_count,
                           destination_completion_rate=destination_count / len(environment.config.route.destinations))
        metrics.update(_layout_coverage(environment, initial_layout_ids))
        return metrics
    finally:
        model.train(was_training)
        if bank is not None:
            bank.evaluation = was_evaluation


@torch.no_grad()
def _evaluate_team(model, environment, seed, balanced_resets=False):
    from gpu_robot_platform.rl.team_metrics import team_metrics
    n, device = environment.num_envs, environment.device
    observations = _initial_observations(environment, seed, balanced_resets)
    initial_layout_ids = environment.bank.ids.clone() if getattr(environment, "bank", None) is not None else None
    completed = torch.zeros(n, dtype=torch.bool, device=device)
    # First episode per world only; later autoreset episodes never enter metrics.
    records = torch.zeros(n, 12, device=device)
    for _ in range(environment.config.max_episode_steps):
        result = environment.step(model.act(observations, deterministic=True).actions)
        first_end = ~completed & (result.terminated | result.truncated)
        records[:, 11].add_(result.active.sum(-1) * ~completed)
        row = torch.cat((result.episode_returns[:, None], result.success[:, None],
                         result.episode_lengths[:, None], (result.terminated & ~result.success)[:, None],
                         result.truncated[:, None], result.episode_robot_completed,
                         result.episode_destinations_reached, result.robot_collisions[:, None],
                         result.obstacle_collisions[:, None]), -1)
        records[:, :11].copy_(torch.where(first_end[:, None], row, records[:, :11]))
        completed.logical_or_(first_end)
        observations.copy_(result.next_observations)
    totals = records.sum(0).cpu().tolist()
    if int(completed.sum().cpu()) != n:
        raise RuntimeError("team evaluation did not finish every first world episode")
    metrics = {"episodes": n, "successful_episodes": int(totals[1]),
               "average_reward": totals[0]/n, "success_rate": totals[1]/n,
               "average_episode_length": totals[2]/n, "collision_rate": totals[3]/n,
               "truncation_rate": totals[4]/n, "world_transitions": int(totals[2]), "timeouts": int(totals[4])}
    metrics.update(team_metrics(totals[5:], n, totals[1]/n, environment.config))
    metrics.update(_layout_coverage(environment, initial_layout_ids))
    return metrics


def _layout_coverage(environment, initial_ids):
    bank = getattr(environment, "bank", None)
    if bank is None:
        return {}
    return {"evaluation_layouts_available": bank.count-bank.training_count,
            "evaluation_unique_layouts": int(initial_ids.unique().numel()),
            "evaluation_layout_ids": ",".join(map(str, sorted(set(initial_ids.cpu().tolist())))),
            "evaluation_distribution": "held-out layouts; deterministic policy; repeated worlds per layout"}
