"""Render one CPU display snapshot using QPainter; never inspect CUDA tensors."""

from collections import deque

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget


class MapCanvas(QWidget):
    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self.setMinimumSize(420, 390)
        self.trajectory = deque(maxlen=400)
        self._episode_key = None
        self.reset_view()

    def reset_view(self):
        start, target = self.config.map.start_pool[0], self.config.map.target_pool[0]
        self.route_progress = 0
        if self.config.route:
            target = self.config.route.destinations[0]
        self.robots, self.robot_progress = [], [0, 0]
        if self.config.team:
            start, target = self.config.team.starts[0], self.config.team.routes[0].destinations[0]
            self.robots = [(p.x, p.y) for p in self.config.team.starts]
        self.robot, self.target = (start.x, start.y), (target.x, target.y)
        self.routes = [[(p.x,p.y) for p in r.destinations] for r in self.config.team.routes] if self.config.team else [[(p.x,p.y) for p in self.config.route.destinations]] if self.config.route else [[]]
        self.starts = [(p.x,p.y) for p in self.config.team.starts] if self.config.team else [(start.x,start.y)]
        self.static_circles = [(o.center.x,o.center.y,o.radius) for o in self.config.map.obstacles]
        self.robot_trajectories = [deque(maxlen=400),deque(maxlen=400)]
        self.trajectory.clear()
        self._episode_key = None
        self.dynamic_circles = [(o.center.x, o.center.y, o.radius)
                                for o in self.config.map.dynamic_obstacles]
        self.update()

    def set_snapshot(self, snapshot):
        key = (snapshot["index"], snapshot["episode_id"])
        if key != self._episode_key:
            self.trajectory.clear()
            for path in self.robot_trajectories:path.clear()
            self._episode_key = key
        self.robot, self.target = snapshot["robot"], snapshot["target"]
        self.route_progress = snapshot.get("route_progress", 0)
        self.robots = snapshot.get("robots", self.robots)
        self.robot_progress = snapshot.get("robot_progress", [0, 0])
        self.routes = snapshot.get("routes", self.routes)
        self.starts = snapshot.get("starts", self.starts)
        for path, position in zip(self.robot_trajectories,self.robots):path.append(position)
        if "obstacles" in snapshot:
            self.static_circles = list(snapshot["obstacles"][:len(self.config.map.obstacles)])
            self.dynamic_circles = list(snapshot["obstacles"][len(self.config.map.obstacles):])
        self.trajectory.append(self.robot)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#101e31"))
        world = self.config.map
        scale = min((self.width() - 64) / world.width, (self.height() - 64) / world.height)
        left = (self.width() - world.width * scale) / 2
        top = (self.height() - world.height * scale) / 2

        def point(position):
            x, y = position
            return QPointF(left + x * scale, top + (world.height - y) * scale)

        rect = QRectF(left, top, world.width * scale, world.height * scale)
        painter.setPen(QPen(QColor("#243850"), 1))
        for i in range(11):
            x = left + rect.width() * i / 10
            y = top + rect.height() * i / 10
            painter.drawLine(QPointF(x, top), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(left, y), QPointF(rect.right(), y))
        painter.setPen(QPen(QColor("#526985"), 2))
        painter.drawRect(rect)
        for x, y, obstacle_radius in self.static_circles:
            painter.setBrush(QColor("#66768b"))
            painter.setPen(QPen(QColor("#99a9bc"), 1))
            radius = obstacle_radius * scale
            painter.drawEllipse(point((x,y)), radius, radius)
        for x, y, radius in self.dynamic_circles:
            painter.setBrush(QColor("#efac52"))
            painter.setPen(QPen(QColor("#ffe0a0"), 2))
            painter.drawEllipse(point((x, y)), radius * scale, radius * scale)
        for i, origin in enumerate(self.starts):
            center = point(origin)
            painter.setPen(QPen(QColor("#9caec4"), 1))
            painter.drawLine(center+QPointF(-5,-5),center+QPointF(5,5))
            painter.drawLine(center+QPointF(-5,5),center+QPointF(5,-5))
            painter.drawText(center+QPointF(-20,-12),f"S{i+1}")
        if self.config.team:
            for i, (position, route, color) in enumerate(zip(self.robots, self.routes, ("#65d4ff", "#ff79bf"))):
                painter.setPen(QPen(QColor(color), 2))
                painter.setBrush(QColor(color))
                radius = self.config.robot.radius * scale
                previous = point(position)
                for j, goal in enumerate(route):
                    center = point(goal)
                    painter.setBrush(QColor("#26383e"))
                    painter.drawEllipse(center, self.config.goal_radius * scale, self.config.goal_radius * scale)
                    painter.drawText(center + QPointF(10, 15), f"R{i+1}.{j+1}" + (" done" if j < self.robot_progress[i] else ""))
                    if j >= self.robot_progress[i]:
                        painter.setPen(QPen(QColor(color), 1, Qt.PenStyle.DashLine))
                        painter.drawLine(previous, center)
                        painter.setPen(QPen(QColor(color), 2))
                        previous = center
                for a,b in zip(self.robot_trajectories[i], list(self.robot_trajectories[i])[1:]):
                    painter.drawLine(point(a),point(b))
            # Robots stay above every goal region, including at final completion.
            for i,(position,route,color) in enumerate(zip(self.robots,self.routes,("#65d4ff", "#ff79bf"))):
                painter.setBrush(QColor(color))
                painter.setPen(QPen(QColor(color),2))
                radius = self.config.robot.radius * scale
                painter.drawEllipse(point(position),radius,radius)
                complete = self.robot_progress[i] == len(route)
                painter.drawText(point(position)+QPointF(10,-10),f"R{i+1}"+(" complete" if complete else ""))
            painter.setPen(QColor("#a7b8cc"))
            painter.drawText(12,self.height()-12,"Dashed: destination order | Solid: sampled movement | S: episode start")
            painter.end()
            return
        if self.config.route:
            # Display loop over a few configured waypoints, never simulation environments.
            for index, waypoint in enumerate(self.routes[0]):
                completed = index < self.route_progress
                active = index == self.route_progress
                color = "#71948a" if completed else ("#37d6c5" if active else "#b399ff")
                painter.setPen(QPen(QColor(color), 2))
                painter.setBrush(QColor("#26383e" if completed else "#25283e"))
                center = point(waypoint)
                painter.drawEllipse(center, self.config.goal_radius * scale, self.config.goal_radius * scale)
                painter.drawText(center + QPointF(10, -10), f"{index + 1}" + (" done" if completed else (" active" if active else " next")))
        painter.setPen(QPen(QColor("#37d6c5"), 2))
        painter.setBrush(QColor("#153e44"))
        painter.drawEllipse(point(self.target), self.config.goal_radius * scale,
                            self.config.goal_radius * scale)
        painter.setPen(QPen(QColor("#61e6d6"), 2))
        center = point(self.target)
        painter.drawLine(center + QPointF(-6, 0), center + QPointF(6, 0))
        painter.drawLine(center + QPointF(0, -6), center + QPointF(0, 6))
        painter.setPen(QPen(QColor("#3691bd"), 2))
        for a, b in zip(self.trajectory, list(self.trajectory)[1:]):
            painter.drawLine(point(a), point(b))
        painter.setBrush(QColor("#65d4ff"))
        painter.setPen(QPen(QColor("#c3f0ff"), 2))
        radius = self.config.robot.radius * scale
        painter.drawEllipse(point(self.robot), radius, radius)
        painter.setPen(QColor("#a7b8cc"))
        painter.drawText(QRectF(12, self.height() - 26, self.width() - 24, 20),
                         Qt.AlignmentFlag.AlignCenter,
                         "One selected environment • trajectory sampled at up to 8 Hz")
