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
        self.robot, self.target = (start.x, start.y), (target.x, target.y)
        self.trajectory.clear()
        self._episode_key = None
        self.update()

    def set_snapshot(self, snapshot):
        key = (snapshot["index"], snapshot["episode_id"])
        if key != self._episode_key:
            self.trajectory.clear()
            self._episode_key = key
        self.robot, self.target = snapshot["robot"], snapshot["target"]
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
        for obstacle in world.obstacles:
            painter.setBrush(QColor("#66768b"))
            painter.setPen(QPen(QColor("#99a9bc"), 1))
            radius = obstacle.radius * scale
            painter.drawEllipse(point((obstacle.center.x, obstacle.center.y)), radius, radius)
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
