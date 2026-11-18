"""Validated varied episode layouts. Generation is setup-only, never navigation."""
from collections import deque
from dataclasses import replace
from math import hypot
from random import Random
from functools import lru_cache

from gpu_robot_platform.environments.specs import (
    EnvironmentConfig, MapConfig, Point2D, CircleObstacle, MovingCircleObstacle,
    RobotConfig, RewardConfig, ObservationConfig, RouteConfig, TeamConfig,
)


def segment_blocked(a, b, circle, robot_radius):
    dx, dy = b.x-a.x, b.y-a.y
    norm = dx*dx+dy*dy
    t = max(0., min(1., ((circle.center.x-a.x)*dx+(circle.center.y-a.y)*dy)/norm)) if norm else 0.
    return hypot(circle.center.x-a.x-t*dx, circle.center.y-a.y-t*dy) <= circle.radius+robot_radius


def reachable(config):
    """Conservative grid connectivity certificate, including entire moving corridors.

    No generated path or action is exposed to the policy. Eight-connected cells
    use diagonal corner checks, with a safety margin over robot collision radii.
    """
    world, radius = config.map, config.robot.radius + .04
    step = .15
    nx, ny = round(world.width/step), round(world.height/step)
    def free(x,y):
        if not (radius < x < world.width-radius and radius < y < world.height-radius):return False
        if any(hypot(x-o.center.x,y-o.center.y) <= radius+o.radius for o in world.obstacles):return False
        for o in world.dynamic_obstacles:
            cx=min(o.upper.x,max(o.lower.x,x));cy=min(o.upper.y,max(o.lower.y,y))
            if hypot(x-cx,y-cy) <= radius+o.radius:return False
        return True
    cells={(x,y) for x in range(nx+1) for y in range(ny+1) if free(x*step,y*step)}
    starts = config.team.starts if config.team else world.start_pool
    goals = tuple(p for r in config.team.routes for p in r.destinations) if config.team else config.route.destinations if config.route else world.target_pool
    points=starts+goals
    nearest=[min(cells,key=lambda cell:(cell[0]*step-p.x)**2+(cell[1]*step-p.y)**2) for p in points]
    visited={nearest[0]};queue=deque(visited)
    while queue:
        x,y=queue.popleft()
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            nxt=(x+dx,y+dy)
            if nxt in cells and nxt not in visited:
                if dx and dy and ((x+dx,y) not in cells or (x,y+dy) not in cells):continue
                visited.add(nxt);queue.append(nxt)
    return all(cell in visited for cell in nearest)


@lru_cache(maxsize=16)
def varied_environment(scenario, count=64, seed=731):
    """Independent point jitter, obstacle sizes/offsets/phases, rotations/reflections.

    Every layout blocks the direct first-goal segment for each robot, while
    retaining a conservatively certified detour around the static/moving geometry.
    """
    rng=Random(seed); layouts=[]
    for attempt in range(count*100):
        turns=rng.randrange(4);reflect=rng.choice((-1,1));dx=rng.uniform(-.08,.08);dy=rng.uniform(-.08,.08)
        def transform(p, jitter=0.):
            x=(p.x-3+rng.uniform(-jitter,jitter))*reflect
            y=p.y-3+rng.uniform(-jitter,jitter)
            for _ in range(turns):x,y=-y,x
            return Point2D(x+3+dx,y+3+dy)
        def vector(p):
            x,y=p.x*reflect,p.y
            for _ in range(turns):x,y=-y,x
            return Point2D(x,y)
        start=transform(Point2D(1,2.4 if scenario!='static' else 3),.2)
        first=transform(Point2D(5,3.6 if scenario!='static' else 3),.2)
        obstacle=CircleObstacle(transform(Point2D(3,3),.15),rng.uniform(.55,.7))
        moving=[]
        if scenario!='static':
            for x,sign in ((2.,1),(4.,-1)):
                lower=transform(Point2D(x,1.4));upper=transform(Point2D(x,4.2))
                # The same rigid transform keeps corridors axis aligned.
                lo=Point2D(min(lower.x,upper.x),min(lower.y,upper.y))
                hi=Point2D(max(lower.x,upper.x),max(lower.y,upper.y))
                t=rng.random();center=Point2D(lo.x+t*(hi.x-lo.x),lo.y+t*(hi.y-lo.y))
                # Convert the original axis velocity; phase and sign both vary.
                velocity=vector(Point2D(0,sign*rng.uniform(.35,.65)))
                moving.append(MovingCircleObstacle(center,.18,velocity,lo,hi))
        route=None;team=None
        if scenario=='route':
            route=RouteConfig((first,transform(Point2D(4.8,5),.15),transform(Point2D(1.2,4.8),.15)))
        if scenario=='team':
            other=transform(Point2D(5,2.4),.2)
            other_goal=transform(Point2D(1,3.6),.2)
            team=TeamConfig((start,other),(
                RouteConfig((first,transform(Point2D(4.8,5),.15))),
                RouteConfig((other_goal,transform(Point2D(1.2,5),.15)))))
        try:
            config=EnvironmentConfig(
                map=MapConfig(name=f'{scenario}-varied-{len(layouts):03}',width=6,height=6,
                    obstacles=(obstacle,),dynamic_obstacles=tuple(moving),start_pool=(start,),target_pool=(first,)),
                robot=RobotConfig(radius=.2 if team else .25,speed=1,timestep=.25),
                rewards=RewardConfig(progress_weight=8,step_cost=.01,success_bonus=5,collision_penalty=2,intermediate_bonus=.5 if route or team else 0),
                observations=ObservationConfig(max_obstacles=4 if team else 16,
                    include_obstacle_velocity=scenario!='static',max_destinations=2 if team else 4 if route else 0,
                    include_other_robot=bool(team)),goal_radius=.25,max_episode_steps=160 if route or team else 128,
                route=route,team=team)
        except ValueError:
            continue
        pairs=tuple(zip(team.starts,(r.destinations[0] for r in team.routes))) if team else ((start,first),)
        if not all(segment_blocked(a,b,obstacle,config.robot.radius) for a,b in pairs):continue
        if not reachable(config):continue
        layouts.append(config)
        if len(layouts)==count:
            return replace(layouts[0],map=replace(layouts[0].map,name=f'{scenario}-varied-layouts-v1'),episode_layouts=tuple(layouts))
    raise ValueError(f'Could not generate {count} valid varied {scenario} layouts')
