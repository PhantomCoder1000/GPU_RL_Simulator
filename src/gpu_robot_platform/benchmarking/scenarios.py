"""Reproducible demonstration workload, with actual geometry and resets."""

from gpu_robot_platform.environments.specs import (
    CircleObstacle, EnvironmentConfig, MapConfig, ObservationConfig, Point2D, RobotConfig,
)


def benchmark_environment() -> EnvironmentConfig:
    return EnvironmentConfig(
        map=MapConfig(
            name="benchmark-circles",
            obstacles=tuple(CircleObstacle(Point2D(x, y), 0.5)
                            for x, y in ((3.0, 3.0), (5.0, 5.0), (7.0, 3.0), (3.0, 7.0))),
        ),
        robot=RobotConfig(radius=0.25, speed=1.0, timestep=0.25),
        observations=ObservationConfig(max_obstacles=16),
        goal_radius=0.25,
        max_episode_steps=64,
    )
