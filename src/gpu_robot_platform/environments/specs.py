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
class MovingCircleObstacle:
    """Axis-aligned shuttle. Limits describe the circle center's corridor."""

    center: Point2D
    radius: float
    velocity: Point2D
    lower: Point2D
    upper: Point2D

    def __post_init__(self) -> None:
        for name in ("center", "velocity", "lower", "upper"):
            instance(name, getattr(self, name), Point2D)
        number("moving obstacle radius", self.radius, positive=True)
        horizontal = self.velocity.x != 0 and self.velocity.y == 0
        vertical = self.velocity.y != 0 and self.velocity.x == 0
        if not (horizontal or vertical):
            raise ValueError("moving obstacle requires one nonzero velocity axis")
        if not (self.lower.x <= self.center.x <= self.upper.x
                and self.lower.y <= self.center.y <= self.upper.y):
            raise ValueError("moving obstacle center must lie within its limits")
        if horizontal:
            valid = self.lower.x < self.upper.x and self.lower.y == self.upper.y
        else:
            valid = self.lower.y < self.upper.y and self.lower.x == self.upper.x
        if not valid:
            raise ValueError("motion limits must define an axis-aligned corridor")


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
    dynamic_obstacles: tuple[MovingCircleObstacle, ...] = ()

    def __post_init__(self) -> None:
        text("map name", self.name)
        number("map width", self.width, positive=True)
        number("map height", self.height, positive=True)
        for name, values, expected in (
            ("obstacles", self.obstacles, CircleObstacle),
            ("start_pool", self.start_pool, Point2D),
            ("target_pool", self.target_pool, Point2D),
            ("dynamic_obstacles", self.dynamic_obstacles, MovingCircleObstacle),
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
        for obstacle in self.dynamic_obstacles:
            r = obstacle.radius
            if not (r <= obstacle.lower.x <= obstacle.upper.x <= self.width - r
                    and r <= obstacle.lower.y <= obstacle.upper.y <= self.height - r):
                raise ValueError("moving obstacle corridor must fit inside map boundaries")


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
    intermediate_bonus: float = 0.0

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            number(name, getattr(self, name), minimum=0.0)


@dataclass(frozen=True)
class ObservationConfig:
    max_obstacles: int = 16
    include_obstacle_velocity: bool = False
    max_destinations: int = 0
    include_other_robot: bool = False

    def __post_init__(self) -> None:
        integer("max_obstacles", self.max_obstacles)
        integer("max_destinations", self.max_destinations)
        if type(self.include_obstacle_velocity) is not bool:
            raise ValueError("include_obstacle_velocity must be bool")
        if type(self.include_other_robot) is not bool:
            raise ValueError("include_other_robot must be bool")

    @property
    def slot_size(self) -> int:
        return 6 if self.include_obstacle_velocity else 4

    @property
    def layout_id(self) -> str:
        if self.include_other_robot:
            return f"navigation-team-v4-m{self.max_obstacles}-r{self.max_destinations}-s{self.slot_size}"
        if self.max_destinations:
            motion = "motion" if self.include_obstacle_velocity else "static"
            return f"navigation-route-v3-{motion}-m{self.max_obstacles}-r{self.max_destinations}"
        return "navigation-motion-v2" if self.include_obstacle_velocity else "navigation-static-v1"

    @property
    def dimension(self) -> int:
        # Robot position (2), target displacement (2), then relative obstacle
        # center (2), radius (1), and valid-slot indicator (1) per padded slot.
        route_size = 2 + 3 * self.max_destinations if self.max_destinations else 0
        return 4 + self.slot_size * self.max_obstacles + route_size + (8 if self.include_other_robot else 0)


@dataclass(frozen=True)
class RouteConfig:
    """One shared ordered list; each environment maintains its own progress."""

    destinations: tuple[Point2D, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.destinations, tuple) or len(self.destinations) < 2:
            raise ValueError("route requires a tuple of at least two destinations")
        for point in self.destinations:
            instance("route destination", point, Point2D)


@dataclass(frozen=True)
class TeamConfig:
    """Exactly two fixed starts and two independent ordered routes per world."""

    starts: tuple[Point2D, Point2D]
    routes: tuple[RouteConfig, RouteConfig]

    def __post_init__(self):
        if not isinstance(self.starts, tuple) or len(self.starts) != 2:
            raise ValueError("team requires exactly two starts")
        if not isinstance(self.routes, tuple) or len(self.routes) != 2:
            raise ValueError("team requires exactly two routes")
        for point in self.starts:
            instance("team start", point, Point2D)
        for route in self.routes:
            instance("team route", route, RouteConfig)


@dataclass(frozen=True)
class EnvironmentConfig:
    map: MapConfig = field(default_factory=MapConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    observations: ObservationConfig = field(default_factory=ObservationConfig)
    goal_radius: float = 0.35
    max_episode_steps: int = 500
    route: RouteConfig | None = None
    team: TeamConfig | None = None
    episode_layouts: tuple["EnvironmentConfig", ...] = ()

    def __post_init__(self) -> None:
        for name, expected in (
            ("map", MapConfig), ("robot", RobotConfig),
            ("rewards", RewardConfig), ("observations", ObservationConfig),
        ):
            instance(name, getattr(self, name), expected)
        number("goal_radius", self.goal_radius, positive=True)
        integer("max_episode_steps", self.max_episode_steps, minimum=1)
        if not isinstance(self.episode_layouts, tuple):
            raise ValueError("episode_layouts must be a tuple")
        if self.episode_layouts:
            if len(self.episode_layouts) < 8:
                raise ValueError("at least eight episode layouts are required")
            for layout in self.episode_layouts:
                instance("episode layout", layout, EnvironmentConfig)
                if layout.episode_layouts:
                    raise ValueError("nested layout banks are not supported")
                if (layout.robot != self.robot or layout.rewards != self.rewards
                    or layout.observations != self.observations or layout.goal_radius != self.goal_radius
                    or layout.max_episode_steps != self.max_episode_steps
                    or layout.map.width != self.map.width or layout.map.height != self.map.height
                    or len(layout.map.obstacles) != len(self.map.obstacles)
                    or len(layout.map.dynamic_obstacles) != len(self.map.dynamic_obstacles)
                    or bool(layout.team) != bool(self.team) or bool(layout.route) != bool(self.route)):
                    raise ValueError("episode layouts must share tensor/task contracts")
                if self.team:
                    if tuple(len(r.destinations) for r in layout.team.routes) != tuple(len(r.destinations) for r in self.team.routes):
                        raise ValueError("episode layouts must share route lengths")
                elif self.route and len(layout.route.destinations) != len(self.route.destinations):
                    raise ValueError("episode layouts must share route lengths")
                if len(layout.map.start_pool) != 1 or len(layout.map.target_pool) != 1:
                    raise ValueError("each layout requires one explicit reset state")
        if self.team is not None:
            instance("team", self.team, TeamConfig)
            if self.route is not None or not self.observations.include_other_robot:
                raise ValueError("team requires other-robot observations and no single route")
            a, b = self.team.starts
            if hypot(a.x - b.x, a.y - b.y) <= 2 * self.robot.radius:
                raise ValueError("team starts overlap")
            # Reuse clearance validation, without sharing the simulation implementation.
            from dataclasses import replace
            single_obs = replace(self.observations, include_other_robot=False)
            for start, route in zip(self.team.starts, self.team.routes):
                EnvironmentConfig(map=replace(self.map, start_pool=(start,)),
                                  robot=self.robot, rewards=self.rewards,
                                  observations=single_obs, goal_radius=self.goal_radius,
                                  max_episode_steps=self.max_episode_steps, route=route)
            goals = tuple(p for r in self.team.routes for p in r.destinations)
            for i, point in enumerate(goals):
                for other in goals[i + 1:]:
                    if hypot(point.x - other.x, point.y - other.y) <= 2 * (self.robot.radius + self.goal_radius):
                        raise ValueError("team goals need distinct non-overlapping robot clearance regions")
                for start in self.team.starts:
                    if hypot(point.x - start.x, point.y - start.y) <= self.goal_radius:
                        raise ValueError("team start already within a goal")
            return
        if self.observations.include_other_robot:
            raise ValueError("other-robot observations require a team")
        if self.route is not None:
            instance("route", self.route, RouteConfig)
            if len(self.route.destinations) > self.observations.max_destinations:
                raise ValueError("route count exceeds max_destinations")
            destinations = self.route.destinations
            for index, point in enumerate(destinations):
                for other in destinations[index + 1:]:
                    if hypot(point.x - other.x, point.y - other.y) <= 2 * self.goal_radius:
                        raise ValueError("route destination goal regions overlap or repeat")
        else:
            if self.observations.max_destinations:
                raise ValueError("route observation slots require a route")
            destinations = self.map.target_pool
        if len(self.map.obstacles) + len(self.map.dynamic_obstacles) > self.observations.max_obstacles:
            raise ValueError("obstacle count exceeds max_obstacles")
        if self.map.dynamic_obstacles and not self.observations.include_obstacle_velocity:
            raise ValueError("dynamic obstacles require velocity-aware observations")
        radius = self.robot.radius
        for point in self.map.start_pool + destinations:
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
            for obstacle in self.map.dynamic_obstacles:
                # Reset pools stay clear of the entire motion corridor, at any phase.
                closest_x = min(obstacle.upper.x, max(obstacle.lower.x, point.x))
                closest_y = min(obstacle.upper.y, max(obstacle.lower.y, point.y))
                if hypot(point.x - closest_x, point.y - closest_y) <= radius + obstacle.radius:
                    raise ValueError("reset point lacks clearance from moving obstacle corridor")
        for start in self.map.start_pool:
            for target in destinations:
                distance = hypot(start.x - target.x, start.y - target.y)
                if distance <= self.goal_radius:
                    raise ValueError("start/target pair is already within goal radius")
