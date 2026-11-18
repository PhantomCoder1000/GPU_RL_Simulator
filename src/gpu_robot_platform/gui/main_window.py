"""One presentation window; every widget update happens on the GUI thread."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QMainWindow, QPushButton, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView, QScrollArea,
)

from gpu_robot_platform.application.presentation_config import presentation_config
from gpu_robot_platform.config.schema import TARGET_ENV_COUNTS
from gpu_robot_platform.gui.controller import TrainingController
from gpu_robot_platform.gui.map_canvas import MapCanvas
from gpu_robot_platform.storage.benchmark_results import load_pilot

STYLE = """
QMainWindow, QWidget { background: #0b1423; color: #dce7f3; font-family: 'Segoe UI'; font-size: 13px; }
QGroupBox { background: #101e31; border: 1px solid #263b54; border-radius: 9px;
            margin-top: 16px; padding: 14px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 5px; color: #8bb5d7; }
QLabel { background: transparent; }
QLabel#Title { font-size: 23px; font-weight: 700; }
QLabel#Metric { font-size: 21px; font-weight: 600; color: #65d4ff; }
QPushButton { background: #1b354e; border: 1px solid #325475; border-radius: 6px;
              padding: 9px 12px; font-weight: 600; }
QPushButton:hover { background: #264962; }
QPushButton:disabled { color: #64748b; background: #152335; border-color: #203147; }
QPushButton#Start { background: #117b70; border-color: #25b3a0; }
QPushButton#Start:hover { background: #15998a; }
QComboBox, QSpinBox, QDoubleSpinBox { background: #14273b; border: 1px solid #375069;
                                  border-radius: 4px; padding: 5px; }
QTableWidget { background: #101e31; alternate-background-color: #15273b;
               border: none; gridline-color: #25394e; }
QHeaderView::section { background: #1a3047; padding: 6px; border: none; color: #a9c4dc; }
"""


def metric_label(text="—"):
    label = QLabel(text)
    label.setObjectName("Metric")
    return label


class MainWindow(QMainWindow):
    def __init__(self, root: Path, *, controller=None):
        super().__init__()
        self.root = Path(root)
        self.config = presentation_config()
        self._ready = False
        self._busy = False
        self._replaying = False
        self._closing = False
        self._can_close = False
        self._reset_pending = False
        self._run_id = 0
        self._io_pending = False
        self._display_steps = 0
        self.setWindowTitle("GPU Robot Training • Parallel Reinforcement Learning")
        self.resize(1280, 880)
        self.setMinimumSize(1000, 700)
        self.setStyleSheet(STYLE)
        central = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(central)
        self.setCentralWidget(scroll)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(14)
        title = QLabel("GPU-Accelerated Autonomous Robot Training")
        title.setObjectName("Title")
        layout.addWidget(title)
        subtitle = QLabel("Simulation platform using parallel reinforcement learning  •  Presentation prototype")
        subtitle.setStyleSheet("color: #8ca6bf;")
        layout.addWidget(subtitle)
        status_row = QHBoxLayout()
        self.gpu_label = QLabel("GPU: detecting in compute process…")
        self.cuda_label = QLabel("CUDA: checking")
        self.status_label = QLabel("Training: idle")
        self.parallel_label = QLabel("Parallel environments: 256")
        for label in (self.gpu_label, self.cuda_label, self.status_label, self.parallel_label):
            status_row.addWidget(label)
        status_row.addStretch()
        layout.addLayout(status_row)
        body = QHBoxLayout()
        body.setSpacing(18)
        layout.addLayout(body, stretch=1)
        map_group = QGroupBox("LIVE SIMULATION")
        map_layout = QVBoxLayout(map_group)
        selection = QHBoxLayout()
        selection.addWidget(QLabel("Selected world"))
        self.selected = QSpinBox()
        self.selected.setRange(0, 255)
        selection.addWidget(self.selected)
        self.episode_label = QLabel("Ready at starting position")
        selection.addWidget(self.episode_label)
        selection.addStretch()
        map_layout.addLayout(selection)
        self.canvas = MapCanvas(self.config.environment)
        map_layout.addWidget(self.canvas, stretch=1)
        legend = QLabel("● Robot     ● Static obstacle (grey)     ● Moving obstacle (orange)     ⊕ Target")
        legend.setStyleSheet("color: #94b0c8;")
        map_layout.addWidget(legend)
        body.addWidget(map_group, stretch=3)
        training = QGroupBox("TRAINING CONTROL")
        training.setMaximumWidth(365)
        form_column = QVBoxLayout(training)
        form = QFormLayout()
        self.scenario = QComboBox()
        self.scenario.addItem("Static navigation", "static")
        self.scenario.addItem("Stage 1: dynamic obstacles", "dynamic")
        self.scenario.addItem("Stage 2: ordered destinations", "route")
        self.scenario.addItem("Stage 3: two interacting robots", "team")
        form.addRow("Scenario", self.scenario)
        self.env_count = QComboBox()
        for count in TARGET_ENV_COUNTS:
            self.env_count.addItem(str(count), count)
        self.env_count.setCurrentText("256")
        self.horizon = QSpinBox()
        self.horizon.setRange(8, 512)
        self.horizon.setValue(64)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 16)
        self.epochs.setValue(4)
        self.minibatch = QSpinBox()
        self.minibatch.setRange(1, 65536)
        self.minibatch.setValue(1024)
        self.learning_rate = QDoubleSpinBox()
        self.learning_rate.setDecimals(6)
        self.learning_rate.setRange(0.000001, 0.1)
        self.learning_rate.setSingleStep(0.0001)
        self.learning_rate.setValue(0.0003)
        self.update_limit = QSpinBox()
        self.update_limit.setRange(1, 10000)
        self.update_limit.setValue(512)
        form.addRow("Parallel worlds (N)", self.env_count)
        form_column.addLayout(form)
        self.settings_toggle = QPushButton("PPO settings")
        self.settings_toggle.setCheckable(True)
        form_column.addWidget(self.settings_toggle)
        self.settings_panel = QWidget()
        settings_form = QFormLayout(self.settings_panel)
        for label, widget in (
            ("Rollout length", self.horizon), ("PPO epochs", self.epochs),
            ("Minibatch size", self.minibatch), ("Learning rate", self.learning_rate),
            ("Update limit", self.update_limit),
        ):
            settings_form.addRow(label, widget)
        self.settings_panel.setVisible(False)
        self.settings_toggle.toggled.connect(self.settings_panel.setVisible)
        form_column.addWidget(self.settings_panel)
        self.start_button = QPushButton("Start Training")
        self.start_button.setObjectName("Start")
        self.stop_button = QPushButton("Stop Training")
        self.reset_button = QPushButton("Reset")
        form_column.addWidget(self.start_button)
        buttons = QHBoxLayout()
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.reset_button)
        form_column.addLayout(buttons)
        self.step_label = metric_label("0")
        self.reward_label = metric_label()
        self.success_label = metric_label()
        form_column.addWidget(QLabel("World transitions"))
        form_column.addWidget(self.step_label)
        episode_metrics = QGridLayout()
        episode_metrics.addWidget(QLabel("Average reward"), 0, 0)
        self.success_caption = QLabel("Training success (cumulative)")
        episode_metrics.addWidget(self.success_caption, 0, 1)
        episode_metrics.addWidget(self.reward_label, 1, 0)
        episode_metrics.addWidget(self.success_label, 1, 1)
        form_column.addLayout(episode_metrics)
        self.evaluation_label = QLabel("Validation: no measurement yet")
        self.evaluation_label.setWordWrap(True)
        form_column.addWidget(self.evaluation_label)
        self.update_label = QLabel("0 PPO updates • 0 completed episodes")
        form_column.addWidget(self.update_label)
        self.results_label = QLabel("Run data and graphs save automatically to experiments/.")
        self.results_label.setWordWrap(True)
        self.results_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form_column.addWidget(self.results_label)
        self.save_button = QPushButton("Save Policy")
        self.load_button = QPushButton("Load Policy")
        files = QHBoxLayout()
        files.addWidget(self.save_button)
        files.addWidget(self.load_button)
        form_column.addLayout(files)
        note = QLabel("CUDA training only. Large batches are capacity targets.\n"
                      "Metrics summarize completed episodes at PPO updates.\n"
                      "Minibatch size is capped to the rollout batch.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #8ca6bf; font-size: 11px;")
        form_column.addWidget(note)
        form_column.addStretch()
        body.addWidget(training, stretch=1)
        performance = QGroupBox("ENVIRONMENT PERFORMANCE • VERIFIED PILOT")
        perf_layout = QHBoxLayout(performance)
        pilot = load_pilot(self.root)
        table_column = QVBoxLayout()
        self.pilot_label = QLabel(pilot.label)
        self.pilot_label.setStyleSheet("font-weight: 600; color: #61e6d6;")
        table_column.addWidget(self.pilot_label)
        table = QTableWidget(len(pilot.rows), 4)
        self.pilot_table = table
        table.setHorizontalHeaderLabels(["Environments", "CPU env steps/s", "GPU env steps/s", "Speedup"])
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.setAlternatingRowColors(True)
        for row_number, row in enumerate(pilot.rows):
            values = (
                f"{row.environment_count:,}", f"{row.cpu_steps_per_second:,.0f}",
                f"{row.gpu_steps_per_second:,.0f}", f"{row.speedup:.3f}x",
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                table.setItem(row_number, column, item)
        table.verticalHeader().setDefaultSectionSize(26)
        table.setFixedHeight(162)
        table_column.addWidget(table)
        perf_layout.addLayout(table_column, stretch=3)
        hero = QVBoxLayout()
        row = next(row for row in pilot.rows if row.environment_count == 4096)
        hero.addWidget(QLabel("4,096 parallel environments"))
        hero.addWidget(metric_label(f"~{row.speedup:.2f}x speedup"))
        hero.addWidget(QLabel(
            f"CPU ~{row.cpu_steps_per_second:,.0f} env steps/s\n"
            f"GPU ~{row.gpu_steps_per_second:,.0f} env steps/s"
        ))
        qualifier = QLabel("Historical environment-only measurements.\n"
                           "Includes resets; excludes PPO and rendering.\n"
                           "Small batches were slower on this GPU.")
        qualifier.setWordWrap(True)
        qualifier.setStyleSheet("color: #8ca6bf;")
        hero.addWidget(qualifier)
        source = QLabel(f"Source: {pilot.source}")
        source.setWordWrap(True)
        source.setStyleSheet("color: #6f8ba5; font-size: 10px;")
        hero.addWidget(source)
        hero.addStretch()
        perf_layout.addLayout(hero, stretch=2)
        layout.addWidget(performance)
        self.message = QLabel("Starts, goals and obstacles vary each episode. Select a world to inspect its layout. Saved easy-layout policies need retraining.")
        self.message.setWordWrap(True)
        self.message.setStyleSheet("color: #91adc4;")
        layout.addWidget(self.message)
        self.controller = controller if controller is not None else TrainingController(self)
        self.controller.event.connect(self.on_event)
        self.controller.metrics.connect(self.on_metrics)
        self.controller.preview.connect(self.on_preview)
        self.controller.closed.connect(self._worker_closed)
        self.start_button.clicked.connect(self.start_training)
        self.stop_button.clicked.connect(self.stop_training)
        self.reset_button.clicked.connect(self.reset_training)
        self.save_button.clicked.connect(self.save_policy)
        self.load_button.clicked.connect(self.load_policy)
        self.selected.valueChanged.connect(self.controller.select)
        self.env_count.currentIndexChanged.connect(self._count_changed)
        self.scenario.currentIndexChanged.connect(self._scenario_changed)
        self._controls()

    def _count_changed(self):
        count = self.env_count.currentData()
        self.selected.setMaximum(count - 1)
        self.parallel_label.setText(f"Parallel worlds: {count:,}" + (" | 2 robots/world" if self.config.environment.team else " | 1 robot/world"))

    def _scenario_changed(self):
        self.config = presentation_config(self.env_count.currentData(), scenario=self.scenario.currentData())
        self.canvas.config = self.config.environment
        self.canvas.reset_view()
        self._count_changed()
        self.success_caption.setText("Team training success (cumulative)" if self.config.environment.team else
                                     "Route training success (cumulative)" if self.config.environment.route else "Training success (cumulative)")
        # Scenario changes deliberately discard incompatible retained weights.
        self.reset_training()

    def _controls(self):
        idle = (self._ready and not self._busy and not self._closing
                and not self._reset_pending and not self._io_pending)
        self.start_button.setEnabled(idle)
        self.stop_button.setEnabled((self._busy or self._replaying) and not self._closing)
        self.stop_button.setText("Stop Playback" if self._replaying and not self._busy else "Stop Training")
        self.reset_button.setEnabled(self._ready and not self._closing and not self._reset_pending)
        for widget in (self.scenario, self.env_count, self.horizon, self.epochs, self.minibatch,
                       self.learning_rate, self.update_limit, self.save_button, self.load_button,
                       self.settings_toggle):
            widget.setEnabled(idle)

    def start_training(self):
        try:
            config = presentation_config(
                self.env_count.currentData(), rollout_length=self.horizon.value(),
                epochs=self.epochs.value(), minibatch_size=self.minibatch.value(),
                learning_rate=self.learning_rate.value(), updates=self.update_limit.value(),
                scenario=self.scenario.currentData(),
            )
        except ValueError as error:
            self.message.setText(str(error))
            return
        self._busy = True
        self._replaying = False
        self.config = config
        self.canvas.config = config.environment
        self._run_id += 1
        self._clear_metrics()
        self.canvas.reset_view()
        self.status_label.setText("Training: starting")
        self.message.setText("Allocating CUDA rollout and policy in the compute process…")
        self._controls()
        self.controller.start_training(config, self._run_id)

    def stop_training(self):
        self.controller.stop_training()
        self.status_label.setText("Playback: stopping" if self._replaying and not self._busy else "Training: stopping")
        self.message.setText("Stopping at the next rollout/minibatch boundary; learned weights are retained.")

    def reset_training(self):
        self._reset_pending = True
        self._run_id += 1
        self.status_label.setText("Training: resetting")
        self.controller.reset()
        self._controls()

    def save_policy(self):
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save policy", str(self.root / "models/presentation_policy.pt"),
            "PyTorch policy (*.pt)",
        )
        if filename:
            if not Path(filename).suffix:
                filename = str(Path(filename).with_suffix(".pt"))
            self._io_pending = True
            self.message.setText("Saving policy in the compute process…")
            self._controls()
            self.controller.command("save", path=filename)

    def load_policy(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Load policy", str(self.root / "models"), "PyTorch policy (*.pt)",
        )
        if filename:
            self._io_pending = True
            self.message.setText("Loading policy in the compute process…")
            self._controls()
            self.controller.command(
                "load", path=filename,
                observation_dim=self.config.environment.observations.dimension,
                observation_layout=self.config.environment.observations.layout_id,
                config=self.config, run_id=self._run_id + 1,
            )

    def _clear_metrics(self):
        self._display_steps = 0
        self.step_label.setText("0")
        self.reward_label.setText("—")
        self.evaluation_label.setText("Validation: no measurement yet")
        self.success_label.setText("—")
        self.update_label.setText("0 PPO updates • 0 completed episodes")
        self.episode_label.setText("Selected environment • episode step 0" +
                                   (f" • Destination 1 of {len(self.config.environment.route.destinations)} (0 reached)"
                                    if self.config.environment.route else ""))

    def on_event(self, event):
        kind = event["kind"]
        if event.get("run_id", self._run_id) != self._run_id:
            return
        if kind == "ready":
            self._ready = True
            self.gpu_label.setText(f"GPU: {event['gpu']}")
            self.cuda_label.setText(f"CUDA: ready ({event['cuda']})")
        elif kind == "started":
            self._busy = True
            self.status_label.setText("Training: running")
            self.message.setText("Batched CUDA PPO is running. The map shows one sampled environment.")
            if event.get("results_directory"):
                self.results_label.setText(f"Results: {event['results_directory']}")
        elif kind in ("stopped", "finished"):
            self._busy = False
            self._show_steps(event["steps"])
            self.status_label.setText(f"Training: {kind}")
            self.message.setText("Policy retained. Save it, continue with a fresh optimizer, or Reset.")
            if event.get("results_directory"):
                self.results_label.setText(f"Saved data and graphs: {event['results_directory']}")
            if event.get("plot_error"):
                self.message.setText(f"Data saved; graph generation failed: {event['plot_error']}")
        elif kind == "evaluation":
            measured, best = event["metrics"], event["best_metrics"]
            coverage = measured.get("evaluation_unique_layouts")
            suffix = f" | {coverage} held-out layouts" if coverage is not None else ""
            self.evaluation_label.setText(f"Deterministic validation: {measured['success_rate']:.1%} | best {best['success_rate']:.1%}" + suffix)
        elif kind == "playback_started":
            self._replaying = True
            training_status = "idle" if event["policy_source"] == "loaded policy" else "budget complete"
            self.status_label.setText(f"Training: {training_status} | Playback: running")
            self.message.setText(f"Live deterministic playback of {event['policy_source']}. Training counters and saved results are frozen.")
        elif kind == "playback_stopped":
            self._replaying = False
            self.status_label.setText("Playback: stopped")
            self.message.setText("Policy retained. Load a policy to replay, Start Training to continue learning, or Reset.")
        elif kind == "reset":
            self._replaying = False
            self._busy = self._reset_pending = False
            self._clear_metrics()
            self.canvas.reset_view()
            self.status_label.setText("Training: idle")
            self.message.setText("Policy and training statistics reset.")
        elif kind == "unavailable":
            self._ready = self._busy = self._replaying = False
            self.cuda_label.setText("CUDA: unavailable")
            self.status_label.setText("Training: unavailable")
            self.message.setText(event["message"])
        elif kind == "error":
            self._busy = self._replaying = self._reset_pending = self._io_pending = False
            self.status_label.setText("Training: error")
            self.message.setText(event["message"])
        elif kind in ("saved", "loaded"):
            self._io_pending = False
            if kind == "loaded":
                self._run_id += 1
                self._clear_metrics()
                self.canvas.reset_view()
                self.status_label.setText("Training: idle")
            self.message.setText(f"Policy {kind}: {event['path']}")
        self._controls()

    def _show_steps(self, steps):
        self._display_steps = max(self._display_steps, steps)
        self.step_label.setText(f"{self._display_steps:,}")

    def on_metrics(self, metrics):
        if self._reset_pending or metrics.get("run_id", self._run_id) != self._run_id:
            return
        self._show_steps(metrics["steps"])
        reward, success = metrics["average_reward"], metrics["success_rate"]
        self.reward_label.setText("—" if reward is None else f"{reward:.3f}")
        self.success_label.setText("—" if success is None else f"{success:.1%}")
        self.update_label.setText(
            f"{metrics['updates']:,} PPO updates • {metrics['episodes']:,} completed episodes"
        )

    def on_preview(self, snapshot):
        if self._reset_pending or snapshot.get("run_id", self._run_id) != self._run_id:
            return
        self.canvas.set_snapshot(snapshot)
        self._show_steps(snapshot["steps"])
        self.episode_label.setText(
            f"World {snapshot['index']} • episode step {snapshot['episode_step']}"
        )
        if snapshot.get("mode") == "playback":
            self.episode_label.setText("Playback | " + self.episode_label.text())
        if snapshot.get("episode_outcome"):
            self.episode_label.setText(self.episode_label.text() + " | Episode: " + snapshot["episode_outcome"])
        if "layout_id" in snapshot:
            self.episode_label.setText(self.episode_label.text() + f" | Layout {snapshot['layout_id']}")
        if self.config.environment.team:
            progress = snapshot.get("robot_progress", [0, 0])
            labels = [f"R{i+1}: {p}/{len(r.destinations)}" + (" complete" if p == len(r.destinations) else " active")
                      for i, (p, r) in enumerate(zip(progress, self.config.environment.team.routes))]
            self.episode_label.setText(self.episode_label.text() + " | " + " | ".join(labels))
        if self.config.environment.route:
            count = len(self.config.environment.route.destinations)
            completed = snapshot.get("route_progress", 0)
            self.episode_label.setText(self.episode_label.text() +
                                       f" • Destination {min(completed + 1, count)} of {count} ({completed} reached)")

    def closeEvent(self, event):
        if self._can_close:
            event.accept()
            return
        event.ignore()
        self._closing = True
        self.status_label.setText("Training: closing")
        self.controller.request_close()
        self._controls()

    def _worker_closed(self):
        self._can_close = True
        self.close()
