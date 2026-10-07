"""Learnable presentation task; benchmark geometry/rewards remain independent."""

from gpu_robot_platform.config.schema import (
    DeviceConfig, EvaluationConfig, ExperimentConfig, PPOConfig,
)
from gpu_robot_platform.environments.specs import (
    CircleObstacle, EnvironmentConfig, MapConfig, ObservationConfig, Point2D,
    RewardConfig, RobotConfig,
)


def presentation_environment() -> EnvironmentConfig:
    """Four target directions and varied starts; no policy actions are supplied.

    Obstacles remain collidable but do not block the short initial routes.
    Goal radius and collision/termination semantics are unchanged.
    """
    return EnvironmentConfig(
        map=MapConfig(
            name="presentation-short-navigation", width=6.0, height=6.0,
            obstacles=(
                CircleObstacle(Point2D(1.5, 1.5), 0.45),
                CircleObstacle(Point2D(4.5, 4.5), 0.45),
            ),
            start_pool=(
                Point2D(2.6, 2.6), Point2D(3.4, 2.6),
                Point2D(2.6, 3.4), Point2D(3.4, 3.4),
            ),
            target_pool=(
                Point2D(4.5, 3.0), Point2D(1.5, 3.0),
                Point2D(3.0, 4.5), Point2D(3.0, 1.5),
            ),
        ),
        robot=RobotConfig(radius=0.25, speed=1.0, timestep=0.25),
        rewards=RewardConfig(
            progress_weight=8.0, step_cost=0.01,
            success_bonus=5.0, collision_penalty=2.0,
        ),
        # Preserve the existing observation contract and 68-dimensional policy API.
        observations=ObservationConfig(max_obstacles=16),
        goal_radius=0.25, max_episode_steps=64,
    )


def presentation_config(
    num_envs=256, *, rollout_length=64, epochs=4, minibatch_size=1024,
    learning_rate=0.0003, updates=64, seed=0, device_index=0,
    entropy_coefficient=0.002,
):
    batch = num_envs * rollout_length
    return ExperimentConfig(
        name="presentation-navigation", num_envs=num_envs, seed=seed,
        device=DeviceConfig(index=device_index),
        environment=presentation_environment(),
        ppo=PPOConfig(
            rollout_horizon=rollout_length, epochs=epochs,
            minibatch_size=min(minibatch_size, batch), learning_rate=learning_rate,
            entropy_coefficient=entropy_coefficient, total_transitions=batch * updates,
        ),
        evaluation=EvaluationConfig(
            episodes=128, interval_updates=4,
            success_threshold=0.8, sustained_evaluations=3,
        ),
    )
