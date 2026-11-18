"""World episode metrics; active robot samples counted separately from worlds."""


def team_metrics(totals, episodes, success, config):
    """Totals: robot completions x2, destinations x2, pair, obstacle, active samples."""
    result = {"team_success_rate": success, "robots_per_world": 2,
              "robot_transitions": int(totals[6]),
              "robot_robot_collisions": int(totals[4]),
              "obstacle_boundary_collisions": int(totals[5]),
              "robot_robot_collision_rate": totals[4] / episodes if episodes else None,
              "obstacle_boundary_collision_rate": totals[5] / episodes if episodes else None,
              "average_destinations_reached": sum(totals[2:4]) / episodes if episodes else None,
              "destination_completion_rate": sum(totals[2:4]) / (episodes * sum(len(r.destinations) for r in config.team.routes)) if episodes else None}
    for i in range(2):
        result[f"robot_{i + 1}_completion_rate"] = totals[i] / episodes if episodes else None
        result[f"robot_{i + 1}_average_destinations_reached"] = totals[2+i] / episodes if episodes else None
    return result
