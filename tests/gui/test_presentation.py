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


def test_dynamic_selection_resets_policy_and_sends_motion_configuration(app, window):
    view, controller = window
    view.scenario.setCurrentIndex(view.scenario.findData("dynamic"))
    app.processEvents()
    assert view.config.environment.map.dynamic_obstacles
    assert view.config.environment.observations.dimension == 100
    view.start_training()
    app.processEvents()
    assert controller.started.environment == view.config.environment
    assert not view.scenario.isEnabled()
    controller.preview.emit({
        "index": 0, "episode_id": 0, "episode_step": 2, "robot": (3., 3.),
        "target": (4.5, 3.), "steps": 512,
        "obstacles": ((1.5, 1.5, .45), (4.5, 4.5, .45), (3.9, 2.3, .18), (2.1, 3.8, .18)),
    })
    assert view.canvas.dynamic_circles == list(((1.5, 1.5, .45), (4.5, 4.5, .45), (3.9, 2.3, .18), (2.1, 3.8, .18))[len(view.config.environment.map.obstacles):])
    pixmap = QPixmap(view.canvas.size())
    view.canvas.render(pixmap)
    assert not pixmap.isNull()
    controller.event.emit({"kind": "finished", "steps": 512, "results_directory": "test-results"})
    assert "test-results" in view.results_label.text()


def test_route_selection_progress_and_main_thread_rendering(app, window):
    view, controller = window
    view.scenario.setCurrentIndex(view.scenario.findData("route"))
    app.processEvents()
    assert view.config.environment.route and view.config.environment.map.dynamic_obstacles
    goal = view.config.environment.route.destinations[0]
    assert view.canvas.target == (goal.x, goal.y)
    assert view.canvas.route_progress == 0
    assert view.success_caption.text() == "Route training success (cumulative)"
    view.start_training()
    app.processEvents()
    assert controller.started.environment.observations.dimension == 114
    controller.preview.emit({"index": 0, "episode_id": 0, "episode_step": 9,
                             "robot": (3., 4.4), "target": (4.8, 3.), "steps": 2560,
                             "route_progress": 1})
    assert "Destination 2 of 3" in view.episode_label.text()
    assert view.canvas.route_progress == 1
    pixmap = QPixmap(view.canvas.size())
    view.canvas.render(pixmap)
    assert not pixmap.isNull()
    controller.preview.emit({"index": 0, "episode_id": 1, "episode_step": 0,
                             "robot": (2.6, 2.6), "target": (3., 4.5), "steps": 2816,
                             "route_progress": 0})
    assert view.canvas.route_progress == 0 and len(view.canvas.trajectory) == 1


def test_stage3_selected_world_draws_both_robots_and_progress(window, app, tmp_path):
    view, controller = window
    view.scenario.setCurrentIndex(view.scenario.findData('team'))
    app.processEvents()
    assert view.config.environment.team is not None
    assert view.success_caption.text() == 'Team training success (cumulative)'
    view.show()
    snapshot = {'index': 0, 'episode_id': 0, 'episode_step': 13, 'steps': 13,
                'robot': [4.25, 2.], 'target': [4.5, 2.],
                'robots': [[4.25,2.],[3.5,4.]], 'targets': [[4.5,2.],[1.5,4.]],
                'robot_progress': [2,1], 'robot_completed': [True,False],
                'run_id': view._run_id}
    view.canvas.set_snapshot(snapshot)
    app.processEvents()
    assert view.canvas.robots == snapshot['robots']
    assert view.canvas.robot_progress == [2,1]
    image = view.canvas.grab().toImage()
    assert not image.isNull()
    # Both robot colors must occur in the rendered selected world.
    colors = {image.pixelColor(x,y).name() for y in range(image.height()) for x in range(image.width())}
    assert '#65d4ff' in colors and '#ff79bf' in colors
    assert image.save(str(tmp_path / 'stage3_selected_world.png'))


@pytest.mark.parametrize('scenario',['static','dynamic','route','team'])
def test_varied_canvas_uses_selected_world_geometry_routes_and_origins(window, app, tmp_path, scenario):
    from gpu_robot_platform.environments.cpu_env import CPUEnvironment
    from gpu_robot_platform.rl.trainer import PPOTrainer
    from dataclasses import replace
    import torch
    view, controller=window
    view.scenario.setCurrentIndex(view.scenario.findData(scenario))
    app.processEvents()
    env=CPUEnvironment(view.config.environment,1)
    trainer=PPOTrainer(env,replace(view.config.ppo,minibatch_size=2))
    old=None
    for episode,layout_id in enumerate((3,27)):
        env.set_layout_ids(torch.tensor([layout_id]))
        trainer.episode_ids.fill_(episode)
        payload=trainer.preview()
        view.canvas.set_snapshot(payload)
        expected=view.config.environment.episode_layouts[layout_id]
        circle=expected.map.obstacles[0]
        assert view.canvas.static_circles[0]==pytest.approx((circle.center.x,circle.center.y,circle.radius))
        actual_starts=expected.team.starts if expected.team else expected.map.start_pool
        for actual, expected_start in zip(view.canvas.starts,actual_starts):
            assert actual == pytest.approx((expected_start.x,expected_start.y))
        if expected.team or expected.route:
            routes=expected.team.routes if expected.team else (expected.route,)
            for actual,route in zip(view.canvas.routes,routes):
                for actual_goal,expected_goal in zip(actual,route.destinations):
                    assert actual_goal == pytest.approx((expected_goal.x,expected_goal.y))
        if old is not None:assert view.canvas.static_circles!=old
        old=list(view.canvas.static_circles)
        view.canvas.resize(780,700)
        assert view.canvas.grab().save(str(tmp_path/f'{scenario}_layout_{layout_id}.png'))
    env.close()


def test_playback_and_validation_have_separate_controls_and_counters(window,app):
    view,controller=window
    view.start_training();app.processEvents()
    controller.event.emit({'kind':'evaluation','metrics':{'success_rate':.5,'evaluation_unique_layouts':16},
                           'best_metrics':{'success_rate':.75}})
    assert '50.0%' in view.evaluation_label.text() and '75.0%' in view.evaluation_label.text()
    assert '16 held-out layouts' in view.evaluation_label.text()
    controller.event.emit({'kind':'finished','steps':1024})
    controller.event.emit({'kind':'playback_started','policy_source':'best saved policy'})
    assert not view._busy and view._replaying
    assert view.start_button.isEnabled() and view.stop_button.isEnabled()
    assert view.stop_button.text()=='Stop Playback'
    controller.preview.emit({'index':0,'episode_id':1,'episode_step':1,'robot':[1.,1.],
        'target':[5.,5.],'steps':1024,'mode':'playback','episode_outcome':'collision'})
    assert 'Playback' in view.episode_label.text() and 'collision' in view.episode_label.text()
    assert view.step_label.text()=='1,024'
    view.stop_training();assert controller.stopped
    controller.event.emit({'kind':'playback_stopped'})
    assert not view._replaying and not view.stop_button.isEnabled()
    assert view.start_button.isEnabled()
    view.reset_training();app.processEvents()
    assert view.evaluation_label.text()=='Validation: no measurement yet'


def test_loaded_policy_playback_does_not_claim_training_budget_completed(window):
    view,controller=window
    controller.event.emit({'kind':'playback_started','policy_source':'loaded policy'})
    assert 'idle' in view.status_label.text()
    assert 'budget complete' not in view.status_label.text()


def test_completed_robots_remain_visible_above_their_goal_regions(window,app):
    view,controller=window
    view.scenario.setCurrentIndex(view.scenario.findData('team'));app.processEvents()
    routes=[[(p.x,p.y) for p in r.destinations] for r in view.config.environment.team.routes]
    positions=[route[-1] for route in routes]
    view.canvas.set_snapshot({'index':0,'episode_id':1,'robot':positions[0],'target':positions[0],
        'robots':positions,'routes':routes,'robot_progress':[2,2],'robot_completed':[True,True]})
    view.show();app.processEvents()
    canvas=view.canvas;image=canvas.grab().toImage();world=canvas.config.map
    scale=min((canvas.width()-64)/world.width,(canvas.height()-64)/world.height)
    left=(canvas.width()-world.width*scale)/2;top=(canvas.height()-world.height*scale)/2
    for position,color in zip(positions,('#65d4ff','#ff79bf')):
        x=round((left+position[0]*scale)*image.devicePixelRatio())
        y=round((top+(world.height-position[1])*scale)*image.devicePixelRatio())
        assert image.pixelColor(x,y).name()==color
