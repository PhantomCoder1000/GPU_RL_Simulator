"""Selected CPU display payloads shared by training and inference playback."""


def selected_snapshot(environment, episode_ids, steps, index=0):
    team = environment.config.team is not None
    if not 0 <= index < environment.num_envs:
        raise ValueError("selected environment is out of range")
    snapshot = environment.snapshot((index,))
    payload = {
        "index": index, "robot": snapshot.robot_positions[0],
        "target": snapshot.target_positions[0],
        "episode_step": snapshot.episode_steps[0],
        "episode_id": int(episode_ids[index].detach().cpu()),
        "steps": steps,
    }
    if snapshot.obstacle_geometry:
        payload["obstacles"] = snapshot.obstacle_geometry[0]
    if snapshot.route_progress:
        payload["route_progress"] = snapshot.route_progress[0]
    if team:
        payload.update(robots=snapshot.team_positions[0], targets=snapshot.team_targets[0],
                       robot_progress=snapshot.team_progress[0],
                       robot_completed=[p == len(r.destinations) for p, r in
                                        zip(snapshot.team_progress[0], environment.config.team.routes)])
    if snapshot.layout_ids:
        payload["layout_id"] = snapshot.layout_ids[0]
        payload["starts"] = snapshot.starts[0] if team else [snapshot.starts[0]]
        payload["routes"] = ([points[:len(route.destinations)] for points,route in
                              zip(snapshot.routes[0], environment.config.team.routes)]
                             if team else [snapshot.routes[0]])
    return payload
