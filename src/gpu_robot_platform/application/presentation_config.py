"""Varied GUI/CLI defaults; fixed historical fixtures remain for regression tests."""

from dataclasses import replace

from gpu_robot_platform.config.schema import (
    DeviceConfig, EvaluationConfig, ExperimentConfig, PPOConfig,
)
from gpu_robot_platform.environments.scenario_layouts import varied_environment
from gpu_robot_platform.environments.specs import (
    CircleObstacle, EnvironmentConfig, MapConfig, ObservationConfig, Point2D,
    RewardConfig, RobotConfig, MovingCircleObstacle, RouteConfig, TeamConfig,
)


def presentation_environment() -> EnvironmentConfig:
    """Historical fixed-map fixture. New runs use varied_environment().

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


def dynamic_presentation_environment() -> EnvironmentConfig:
    base = presentation_environment()
    return replace(
        base,
        map=replace(base.map, name="stage1-moving-obstacles", dynamic_obstacles=(
            MovingCircleObstacle(Point2D(3.9, 2.0), .18, Point2D(0, .6),
                                 Point2D(3.9, 2.0), Point2D(3.9, 4.0)),
            MovingCircleObstacle(Point2D(2.1, 4.0), .18, Point2D(0, -.45),
                                 Point2D(2.1, 2.0), Point2D(2.1, 4.0)),
        )),
        observations=ObservationConfig(max_obstacles=16, include_obstacle_velocity=True),
    )


def route_presentation_environment() -> EnvironmentConfig:
    """Three ordered goals; moving obstacles remain active across target switches."""
    base = dynamic_presentation_environment()
    return replace(
        base, map=replace(base.map, name="stage2-ordered-destinations"),
        route=RouteConfig((Point2D(3.0, 4.5), Point2D(4.8, 3.0), Point2D(3.0, 1.5))),
        observations=replace(base.observations, max_destinations=4),
        rewards=replace(base.rewards, intermediate_bonus=0.5), max_episode_steps=96,
    )


def team_presentation_environment() -> EnvironmentConfig:
    """Two robots in one collidable world; no navigation actions supplied."""
    return EnvironmentConfig(
        map=MapConfig(name="stage3-two-robots", width=6., height=6.,
            obstacles=(CircleObstacle(Point2D(3., 3.), .3),),
            dynamic_obstacles=(MovingCircleObstacle(Point2D(2., .8), .15,
                Point2D(.5, 0.), Point2D(2., .8), Point2D(4., .8)),),
            start_pool=(Point2D(1., 2.),), target_pool=(Point2D(4.5, 2.),)),
        robot=RobotConfig(radius=.2, speed=1., timestep=.25),
        rewards=RewardConfig(progress_weight=8., step_cost=.01, success_bonus=5.,
                             collision_penalty=2., intermediate_bonus=.5),
        observations=ObservationConfig(max_obstacles=4, include_obstacle_velocity=True,
                                       max_destinations=2, include_other_robot=True),
        goal_radius=.25, max_episode_steps=80,
        team=TeamConfig(starts=(Point2D(1., 2.), Point2D(5., 4.)), routes=(
            RouteConfig((Point2D(2.5, 2.), Point2D(4.5, 2.))),
            RouteConfig((Point2D(3.5, 4.), Point2D(1.5, 4.))),
        )),
    )


def presentation_config(
    num_envs=256, *, rollout_length=64, epochs=4, minibatch_size=1024,
    learning_rate=0.0003, updates=None, seed=0, device_index=0,
    entropy_coefficient=None, scenario="static", randomized=True,
):
    factories = {"static": presentation_environment, "dynamic": dynamic_presentation_environment,
                 "route": route_presentation_environment, "team": team_presentation_environment}
    if scenario not in factories:
        raise ValueError("scenario must be static, dynamic, route or team")
    if updates is None:
        updates = 512 if randomized else 64
    if entropy_coefficient is None:
        entropy_coefficient = .01 if randomized else .002
    batch = num_envs * rollout_length
    return ExperimentConfig(
        name="presentation-navigation", num_envs=num_envs, seed=seed,
        device=DeviceConfig(index=device_index),
        environment=(varied_environment(scenario)
                     if randomized else factories[scenario]()),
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
