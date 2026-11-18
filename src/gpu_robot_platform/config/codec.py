"""Strict JSON configuration loading without additional dependencies."""

from dataclasses import fields, is_dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any

from gpu_robot_platform.config.schema import (
    Backend, BenchmarkConfig, DeviceConfig, EvaluationConfig, ExperimentConfig,
    PPOConfig, RunPurpose,
)
from gpu_robot_platform.environments.specs import (
    CircleObstacle, EnvironmentConfig, MapConfig, ObservationConfig, Point2D,
    RewardConfig, RobotConfig, MovingCircleObstacle, RouteConfig, TeamConfig,
)


def _object(value: Any, cls: type) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{cls.__name__} must be a JSON object")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"{cls.__name__} field names must be strings")
    unknown = set(value) - {field.name for field in fields(cls)}
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
    return dict(value)


def _construct(cls: type, values: dict[str, Any]) -> Any:
    try:
        return cls(**values)
    except TypeError as error:
        raise ValueError(f"invalid {cls.__name__}: {error}") from error


def _sequence(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON array")
    return value


def config_from_dict(value: dict[str, Any]) -> ExperimentConfig:
    values = _object(value, ExperimentConfig)
    if "schema_version" not in values:
        raise ValueError("schema_version is required")
    if "purpose" in values:
        values["purpose"] = RunPurpose(values["purpose"])
    if "device" in values:
        device = _object(values["device"], DeviceConfig)
        if "backend" in device:
            device["backend"] = Backend(device["backend"])
        # CPU has no index; an explicitly supplied index is still validated.
        if device.get("backend") is Backend.CPU and "index" not in device:
            device["index"] = None
        values["device"] = _construct(DeviceConfig, device)
    if "environment" in values:
        env = _object(values["environment"], EnvironmentConfig)
        if "map" in env:
            map_values = _object(env["map"], MapConfig)
            for key in ("start_pool", "target_pool"):
                if key in map_values:
                    map_values[key] = tuple(
                        _construct(Point2D, _object(point, Point2D))
                        for point in _sequence(map_values[key], key)
                    )
            if "obstacles" in map_values:
                obstacles = []
                for obstacle in _sequence(map_values["obstacles"], "obstacles"):
                    circle = _object(obstacle, CircleObstacle)
                    if "center" in circle:
                        circle["center"] = _construct(
                            Point2D, _object(circle["center"], Point2D)
                        )
                    obstacles.append(_construct(CircleObstacle, circle))
                map_values["obstacles"] = tuple(obstacles)
            if "dynamic_obstacles" in map_values:
                moving = []
                for obstacle in _sequence(map_values["dynamic_obstacles"], "dynamic_obstacles"):
                    circle = _object(obstacle, MovingCircleObstacle)
                    for key in ("center", "velocity", "lower", "upper"):
                        if key in circle:
                            circle[key] = _construct(Point2D, _object(circle[key], Point2D))
                    moving.append(_construct(MovingCircleObstacle, circle))
                map_values["dynamic_obstacles"] = tuple(moving)
            env["map"] = _construct(MapConfig, map_values)
        for key, cls in (
            ("robot", RobotConfig), ("rewards", RewardConfig),
            ("observations", ObservationConfig),
        ):
            if key in env:
                env[key] = _construct(cls, _object(env[key], cls))
        if env.get("route") is not None:
            route = _object(env["route"], RouteConfig)
            if "destinations" in route:
                route["destinations"] = tuple(_construct(Point2D, _object(point, Point2D))
                                              for point in _sequence(route["destinations"], "destinations"))
            env["route"] = _construct(RouteConfig, route)
        if env.get("team") is not None:
            team = _object(env["team"], TeamConfig)
            team["starts"] = tuple(_construct(Point2D, _object(p, Point2D))
                                   for p in _sequence(team["starts"], "starts"))
            routes = []
            for value in _sequence(team["routes"], "routes"):
                route = _object(value, RouteConfig)
                route["destinations"] = tuple(_construct(Point2D, _object(p, Point2D))
                                               for p in _sequence(route["destinations"], "destinations"))
                routes.append(_construct(RouteConfig, route))
            team["routes"] = tuple(routes)
            env["team"] = _construct(TeamConfig, team)
        if "episode_layouts" in env:
            env["episode_layouts"] = tuple(config_from_dict({"schema_version": 1, "environment": layout}).environment
                                           for layout in _sequence(env["episode_layouts"], "episode_layouts"))
        values["environment"] = _construct(EnvironmentConfig, env)
    for key, cls in (
        ("ppo", PPOConfig), ("evaluation", EvaluationConfig),
        ("benchmark", BenchmarkConfig),
    ):
        if key in values:
            nested = _object(values[key], cls)
            if key == "benchmark" and "environment_counts" in nested:
                nested["environment_counts"] = tuple(
                    _sequence(nested["environment_counts"], "environment_counts")
                )
            values[key] = _construct(cls, nested)
    return _construct(ExperimentConfig, values)


def config_to_dict(config: ExperimentConfig) -> dict[str, Any]:
    if not isinstance(config, ExperimentConfig):
        raise ValueError("config must be ExperimentConfig")

    def encode(value: Any) -> Any:
        if isinstance(value, Enum):
            return value.value
        if is_dataclass(value):
            return {field.name: encode(getattr(value, field.name)) for field in fields(value)}
        if isinstance(value, tuple):
            return [encode(item) for item in value]
        return value

    return encode(config)


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def loads_config(text: str) -> ExperimentConfig:
    return config_from_dict(json.loads(
        text, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant,
    ))


def dumps_config(config: ExperimentConfig) -> str:
    return json.dumps(config_to_dict(config), indent=2, allow_nan=False) + "\n"


def load_config(path: str | Path) -> ExperimentConfig:
    return loads_config(Path(path).read_text(encoding="utf-8"))
