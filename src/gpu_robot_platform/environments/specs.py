"""Geometry and task specifications; validation performs no simulation."""

from dataclasses import dataclass, field
from math import hypot

from gpu_robot_platform.utils.validation import instance, integer, number, text


@dataclass(frozen=True)
class Point2D:
    x: float
    y: float

    def __post_init__(self) -> None:
        number("x", self.x)
        number("y", self.y)


@dataclass(frozen=True)
class CircleObstacle:
    center: Point2D
    radius: float

    def __post_init__(self) -> None:
        instance("center", self.center, Point2D)
        number("obstacle radius", self.radius, positive=True)


@dataclass(frozen=True)
class MapConfig:
    name: str = "default"
    width: float = 10.0
    height: float = 10.0
    obstacles: tuple[CircleObstacle, ...] = ()
    start_pool: tuple[Point2D, ...] = field(
        default_factory=lambda: (Point2D(1.0, 1.0),)
    )
    target_pool: tuple[Point2D, ...] = field(
        default_factory=lambda: (Point2D(9.0, 9.0),)
    )

    def __post_init__(self) -> None:
        text("map name", self.name)
        number("map width", self.width, positive=True)
        number("map height", self.height, positive=True)
        for name, values, expected in (
            ("obstacles", self.obstacles, CircleObstacle),
            ("start_pool", self.start_pool, Point2D),
            ("target_pool", self.target_pool, Point2D),
        ):
            if not isinstance(values, tuple):
                raise ValueError(f"{name} must be a tuple")
            for value in values:
                instance(name, value, expected)
        if not self.start_pool or not self.target_pool:
            raise ValueError("start_pool and target_pool must not be empty")
        for obstacle in self.obstacles:
            x, y, radius = obstacle.center.x, obstacle.center.y, obstacle.radius
            if not (radius <= x <= self.width - radius
                    and radius <= y <= self.height - radius):
                raise ValueError("obstacle must fit inside map boundaries")


@dataclass(frozen=True)
class RobotConfig:
    radius: float = 0.15
    speed: float = 1.0
    timestep: float = 0.1

    def __post_init__(self) -> None:
        number("robot radius", self.radius, positive=True)
        number("robot speed", self.speed, positive=True)
        number("timestep", self.timestep, positive=True)


@dataclass(frozen=True)
class RewardConfig:
    progress_weight: float = 1.0
    step_cost: float = 0.01
    success_bonus: float = 10.0
    collision_penalty: float = 10.0

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            number(name, getattr(self, name), minimum=0.0)


@dataclass(frozen=True)
class ObservationConfig:
    max_obstacles: int = 16

    def __post_init__(self) -> None:
        integer("max_obstacles", self.max_obstacles)

    @property
    def dimension(self) -> int:
        # Robot position (2), target displacement (2), then relative obstacle
        # center (2), radius (1), and valid-slot indicator (1) per padded slot.
        return 4 + 4 * self.max_obstacles


@dataclass(frozen=True)
class EnvironmentConfig:
    map: MapConfig = field(default_factory=MapConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    observations: ObservationConfig = field(default_factory=ObservationConfig)
    goal_radius: float = 0.35
    max_episode_steps: int = 500

    def __post_init__(self) -> None:
        for name, expected in (
            ("map", MapConfig), ("robot", RobotConfig),
            ("rewards", RewardConfig), ("observations", ObservationConfig),
        ):
            instance(name, getattr(self, name), expected)
        number("goal_radius", self.goal_radius, positive=True)
        integer("max_episode_steps", self.max_episode_steps, minimum=1)
        if len(self.map.obstacles) > self.observations.max_obstacles:
            raise ValueError("obstacle count exceeds max_obstacles")
        radius = self.robot.radius
        for point in self.map.start_pool + self.map.target_pool:
            # Boundary contact is a collision: reset centers must be strictly
            # inside the robot-radius inset of the map.
            if not (radius < point.x < self.map.width - radius
                    and radius < point.y < self.map.height - radius):
                raise ValueError("reset point must have clearance from boundaries")
            for obstacle in self.map.obstacles:
                distance = hypot(
                    point.x - obstacle.center.x, point.y - obstacle.center.y
                )
                if distance <= radius + obstacle.radius:
                    raise ValueError("reset point overlaps or touches an obstacle")
        for start in self.map.start_pool:
            for target in self.map.target_pool:
                distance = hypot(start.x - target.x, start.y - target.y)
                if distance <= self.goal_radius:
                    raise ValueError("start/target pair is already within goal radius")
