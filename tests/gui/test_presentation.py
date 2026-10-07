"""Native widgets, lifecycle and responsiveness without a CUDA worker."""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QObject, QThread, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from gpu_robot_platform.gui.main_window import MainWindow
from gpu_robot_platform.storage.benchmark_results import PILOT_LABEL

ROOT = Path(__file__).resolve().parents[2]


class FakeController(QObject):
    event = Signal(dict)
    metrics = Signal(dict)
    preview = Signal(dict)
    closed = Signal()

    def __init__(self):
        super().__init__()
        self.started = None
        self.stopped = False
        self.selected = None
        self.commands = []

    def start_training(self, config, run_id=0):
        self.started = config
        QTimer.singleShot(0, lambda: self.event.emit({"kind": "started", "run_id": run_id}))

    def stop_training(self):
        self.stopped = True

    def reset(self):
        QTimer.singleShot(0, lambda: self.event.emit({"kind": "reset"}))

    def select(self, index):
        self.selected = index

    def command(self, kind, **fields):
        self.commands.append((kind, fields))

    def request_close(self):
        QTimer.singleShot(0, self.closed.emit)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    controller = FakeController()
    window = MainWindow(ROOT, controller=controller)
    controller.event.emit({"kind": "ready", "gpu": "Test GPU", "cuda": "test"})
    yield window, controller
    window.close()
    app.processEvents()


def test_benchmark_qualification_and_all_measured_rows(window):
    view, _ = window
    assert view.pilot_label.text() == PILOT_LABEL
    assert [view.pilot_table.item(row, 3).text() for row in range(5)] == [
        "0.270x", "0.446x", "0.783x", "2.771x", "6.569x",
    ]
    assert "335,488" in view.pilot_table.item(4, 1).text()
    assert "2,203,673" in view.pilot_table.item(4, 2).text()


def test_start_stop_reset_and_no_blocking_gui_call(app, window):
    view, controller = window
    heartbeat = []
    QTimer.singleShot(0, lambda: heartbeat.append(True))
    view.start_training()
    app.processEvents()
    assert heartbeat
    assert controller.started.num_envs == 256
    assert not view.start_button.isEnabled() and view.stop_button.isEnabled()
    view.stop_training()
    assert controller.stopped
    view.reset_training()
    app.processEvents()
    assert view.start_button.isEnabled()
    assert view.step_label.text() == "0"
    assert not view.canvas.trajectory


def test_metrics_snapshots_and_main_thread_rendering(app, window):
    view, controller = window
    assert QThread.currentThread() == app.thread()
    controller.metrics.emit({
        "steps": 2048, "updates": 2, "episodes": 100,
        "average_reward": -.25, "success_rate": .12,
    })
    assert view.step_label.text() == "2,048"
    assert view.reward_label.text() == "-0.250"
    assert view.success_label.text() == "12.0%"
    controller.preview.emit({
        "index": 0, "episode_id": 1, "episode_step": 3,
        "robot": (2., 3.), "target": (4.5, 3.), "steps": 2000,
    })
    assert view.canvas.robot == (2., 3.)
    assert view.step_label.text() == "2,048"  # Old sampled frames cannot regress counters.
    pixmap = QPixmap(view.canvas.size())
    view.canvas.render(pixmap)
    assert not pixmap.isNull()


def test_old_run_frames_ignored_after_reset(app, window):
    view, controller = window
    view.start_training()
    app.processEvents()
    old_run = view._run_id
    view.reset_training()
    app.processEvents()
    controller.preview.emit({
        "run_id": old_run, "index": 0, "episode_id": 9, "episode_step": 4,
        "robot": (5., 5.), "target": (4.5, 3.), "steps": 1000,
    })
    controller.metrics.emit({
        "run_id": old_run, "steps": 1000, "updates": 4, "episodes": 3,
        "average_reward": 10., "success_rate": 1.,
    })
    assert view.step_label.text() == "0"
    start = view.config.environment.map.start_pool[0]
    assert view.canvas.robot == (start.x, start.y)
    assert view.reward_label.text() == "—"


def test_policy_load_blocks_start_until_weights_are_ready(window, monkeypatch, tmp_path):
    view, controller = window
    filename = str(tmp_path / "policy.pt")
    monkeypatch.setattr(
        "gpu_robot_platform.gui.main_window.QFileDialog.getOpenFileName",
        lambda *args, **kwargs: (filename, "PyTorch policy (*.pt)"),
    )
    view.load_policy()
    assert not view.start_button.isEnabled()
    assert controller.commands[-1][0] == "load"
    assert controller.commands[-1][1]["path"] == filename
    controller.event.emit({"kind": "loaded", "path": filename})
    assert view.start_button.isEnabled()
    assert view.step_label.text() == "0"


def test_cuda_unavailable_disables_training_without_cpu_fallback(window):
    view, controller = window
    controller.event.emit({"kind": "unavailable", "message": "CUDA unavailable"})
    assert not view.start_button.isEnabled()
    assert "unavailable" in view.cuda_label.text()
    assert "CUDA unavailable" == view.message.text()
