from dataclasses import replace

import pytest

from gpu_robot_platform.environments.specs import (
    CircleObstacle, EnvironmentConfig, MapConfig, ObservationConfig, Point2D,
    RobotConfig,
)


def test_default_geometry_and_observation_dimensions():
    assert EnvironmentConfig().observations.dimension == 68
    assert ObservationConfig(max_obstacles=0).dimension == 4


@pytest.mark.parametrize("point", [
    Point2D(0.15, 1.0), Point2D(-1.0, 1.0), Point2D(10.0, 1.0),
])
def test_reset_point_requires_robot_clearance(point):
    with pytest.raises(ValueError, match="clearance"):
        EnvironmentConfig(map=MapConfig(start_pool=(point,)))


def test_reset_point_touching_obstacle_is_rejected():
    obstacle = CircleObstacle(Point2D(1.0, 1.0), 0.5)
    with pytest.raises(ValueError, match="obstacle"):
        EnvironmentConfig(map=MapConfig(obstacles=(obstacle,)))


def test_start_cannot_already_be_successful():
    with pytest.raises(ValueError, match="goal radius"):
        EnvironmentConfig(map=MapConfig(target_pool=(Point2D(1.1, 1.0),)))


def test_padding_capacity_is_enforced():
    obstacle = CircleObstacle(Point2D(5.0, 5.0), 0.5)
    with pytest.raises(ValueError, match="max_obstacles"):
        EnvironmentConfig(
            map=MapConfig(obstacles=(obstacle,)),
            observations=ObservationConfig(max_obstacles=0),
        )


def test_obstacle_must_fit_in_map():
    with pytest.raises(ValueError, match="fit inside"):
        MapConfig(obstacles=(CircleObstacle(Point2D(0.1, 5.0), 0.5),))


@pytest.mark.parametrize("kwargs", [
    {"start_pool": ()}, {"target_pool": ()}, {"obstacles": []},
    {"width": 0}, {"height": float("inf")},
])
def test_invalid_maps(kwargs):
    with pytest.raises(ValueError):
        MapConfig(**kwargs)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "1"])
def test_coordinates_must_be_finite_numbers(value):
    with pytest.raises(ValueError):
        Point2D(value, 1.0)


def test_nested_mutable_objects_are_not_accepted():
    with pytest.raises(ValueError):
        replace(EnvironmentConfig(), robot={"radius": 0.1})


def test_nonpositive_robot_parameters_are_rejected():
    with pytest.raises(ValueError):
        RobotConfig(timestep=0)
