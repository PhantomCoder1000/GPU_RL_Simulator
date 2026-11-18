"""Independent Python/NumPy two-robot correctness oracle, one shared world."""
from dataclasses import replace
from math import hypot, sqrt
from types import SimpleNamespace

import numpy as np
from gpu_robot_platform.environments.reference_env import ReferenceEnvironment
from gpu_robot_platform.utils.validation import integer


class TeamReferenceEnvironment:
    """Uses scalar geometry only; never calls tensor simulation or pair kernels."""
    def __init__(self, config, *, seed=0):
        self.config = config
        self._layout_source = config
        self.layout_id = -1
        self._rng = np.random.default_rng(seed)
        self.robots = []
        for start, route in zip(config.team.starts, config.team.routes):
            single = replace(config, team=None, route=route, episode_layouts=(),
                observations=replace(config.observations, include_other_robot=False),
                map=replace(config.map, start_pool=(start,)))
            self.robots.append(ReferenceEnvironment(single, seed=seed))
        self.reset(seed)

    def reset(self, seed=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.layout_id = -1
        if self._layout_source.episode_layouts:
            count=len(self._layout_source.episode_layouts)
            high=count-count//4
            candidate=int(self._rng.integers(high-1))
            index=candidate+int(candidate>=self.layout_id) if self.layout_id>=0 else int(self._rng.integers(high))
            return self.set_layout_id(index)
        for robot in self.robots:
            robot.reset(seed)
        self.velocities = [(0., 0.), (0., 0.)]
        self.episode_steps, self.running_return = 0, 0.
        return self.observations()

    def set_layout_id(self, index):
        self.layout_id = index
        self.config = self._layout_source.episode_layouts[index]
        for robot, start, route in zip(self.robots, self.config.team.starts, self.config.team.routes):
            robot.config = replace(self.config, team=None, route=route,
                observations=replace(self.config.observations, include_other_robot=False),
                map=replace(self.config.map, start_pool=(start,)))
            robot._layout_source = robot.config
            robot.reset()
        self.velocities = [(0.,0.),(0.,0.)]
        self.episode_steps, self.running_return = 0, 0.
        return self.observations()

    def observations(self):
        rows = []
        c = self.config
        for i, robot in enumerate(self.robots):
            other = self.robots[1-i]
            active = robot.route_index < len(robot.config.route.destinations)
            done = other.route_index == len(other.config.route.destinations)
            rows.append(np.concatenate((robot.observations(), np.array((
                self.velocities[i][0] / c.robot.speed, self.velocities[i][1] / c.robot.speed, float(active),
                (other.position[0] - robot.position[0]) / c.map.width,
                (other.position[1] - robot.position[1]) / c.map.height,
                self.velocities[1-i][0] / c.robot.speed, self.velocities[1-i][1] / c.robot.speed, float(done)
            ), dtype=np.float32))))
        return np.stack(rows)

    def set_state(self, positions, *, route_indices=None, episode_steps=0, running_return=0.):
        for i, robot in enumerate(self.robots):
            robot.set_state(tuple(positions[i]), route_index=None if route_indices is None else route_indices[i])
        self.episode_steps, self.running_return = episode_steps, running_return
        self.velocities = [(0., 0.), (0., 0.)]

    @staticmethod
    def _swept(a, b, da, db, radius):
        rx, ry = b[0] - a[0], b[1] - a[1]
        dx, dy = da[0] - db[0], da[1] - db[1]
        norm = dx*dx + dy*dy
        t = min(1., max(0., (rx*dx + ry*dy) / norm)) if norm else 0.
        return hypot(rx-t*dx, ry-t*dy) <= radius

    def step(self, actions):
        if len(actions) != 2:
            raise ValueError("two actions required")
        c = self.config
        q = 1 / sqrt(2)
        directions = ((0,0),(1,0),(q,q),(0,1),(-q,q),(-1,0),(-q,-q),(0,-1),(q,-q))
        active, motions, proposed, old_distances = [], [], [], []
        obstacle = False
        for i, (robot, action) in enumerate(zip(self.robots, actions)):
            integer("action", action)
            if action > 8:
                raise ValueError("action outside [0,8]")
            enabled = robot.route_index < len(robot.config.route.destinations)
            active.append(enabled)
            motion = tuple(x * c.robot.speed * c.robot.timestep if enabled else 0. for x in directions[action])
            motions.append(motion)
            endpoint = tuple(x+d for x,d in zip(robot.position, motion))
            proposed.append(endpoint)
            old_distances.append(hypot(robot.target[0]-robot.position[0], robot.target[1]-robot.position[1]))
            previous = robot._advance_dynamic()
            obstacle |= robot._collides(endpoint) or robot._dynamic_collision(endpoint, previous)
        pair = self._swept(self.robots[0].position, self.robots[1].position, motions[0], motions[1], 2*c.robot.radius)
        collision = obstacle or pair
        arrivals, newly, rewards = [], [], []
        for i, robot in enumerate(self.robots):
            if not collision:
                robot.position = proposed[i]
            self.velocities[i] = (0.,0.) if collision else tuple(x / c.robot.timestep for x in motions[i])
            distance = hypot(robot.target[0]-robot.position[0], robot.target[1]-robot.position[1])
            arrival = active[i] and not collision and distance <= c.goal_radius
            arrivals.append(arrival)
            robot.route_index += int(arrival)
            completed = active[i] and robot.route_index == len(robot.config.route.destinations)
            newly.append(completed)
            r = c.rewards
            reward = (r.progress_weight*(old_distances[i]-distance)/hypot(c.map.width,c.map.height)
                      -r.step_cost-r.collision_penalty*collision) if active[i] else 0.
            reward += r.success_bonus*completed + r.intermediate_bonus*(arrival and not completed)
            rewards.append(reward)
            target = robot.config.route.destinations[min(robot.route_index, len(robot.config.route.destinations)-1)]
            robot.target = (target.x,target.y)
        completed = [r.route_index == len(r.config.route.destinations) for r in self.robots]
        success = all(completed) and not collision
        terminated = success or collision
        self.episode_steps += 1
        truncated = not terminated and self.episode_steps >= c.max_episode_steps
        ended = terminated or truncated
        self.running_return += sum(rewards)
        step_obs = self.observations()
        result = SimpleNamespace(step_observations=step_obs, rewards=np.array(rewards, dtype=np.float32),
            terminated=terminated, truncated=truncated, success=success,
            episode_returns=self.running_return if ended else 0., episode_lengths=self.episode_steps if ended else 0,
            destination_reached=np.array(arrivals), episode_destinations_reached=np.array([r.route_index if ended else 0 for r in self.robots]),
            active=np.array(active), robot_completed=np.array(newly), episode_robot_completed=np.array(completed) & ended,
            robot_collisions=pair, obstacle_collisions=obstacle)
        result.next_observations = self.reset() if ended else step_obs.copy()
        return result

    def close(self):
        for robot in self.robots:
            robot.close()
