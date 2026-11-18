"""Main-thread Qt adapter for a separate spawned compute process."""

import multiprocessing as mp
import queue
import time

from PySide6.QtCore import QObject, QTimer, Signal

from gpu_robot_platform.application.worker import compute_worker


class TrainingController(QObject):
    event = Signal(dict)
    metrics = Signal(dict)
    preview = Signal(dict)
    closed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        context = mp.get_context("spawn")
        self.commands = context.Queue(maxsize=16)
        self.events = context.Queue(maxsize=32)
        self.metric_queue = context.Queue(maxsize=2)
        self.preview_queue = context.Queue(maxsize=1)
        self.selections = context.Value("i", 0)
        self.stop = context.Event()
        self.shutdown = context.Event()
        self.process = context.Process(
            target=compute_worker,
            args=(self.commands, self.events, self.metric_queue, self.preview_queue,
                  self.selections, self.stop, self.shutdown),
            name="GPU-PPO-Compute", daemon=True,
        )
        self._closing_since = None
        self._exit_reported = False
        self._closed = False
        self.timer = QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self._poll)
        # Startup is deferred until the window has connected signals.
        self._start_timer = QTimer(self)
        self._start_timer.setSingleShot(True)
        self._start_timer.timeout.connect(self._launch)
        self._start_timer.start(0)

    def _launch(self):
        if self._closing_since is not None:
            self._finish_close()
            return
        try:
            self.process.start()
            self.timer.start()
        except Exception as error:
            self.event.emit({"kind": "unavailable", "message": str(error)})

    def command(self, kind, **fields):
        if kind == "load":
            self.stop.clear()
        try:
            self.commands.put_nowait({"kind": kind, **fields})
        except queue.Full:
            self.event.emit({"kind": "error", "message": "Compute command queue is busy."})

    def start_training(self, config, run_id=0):
        self.stop.clear()
        self.command("start", config=config, run_id=run_id)

    def stop_training(self):
        self.stop.set()

    def reset(self):
        self.stop.set()
        self.command("reset")

    def select(self, index):
        self.selections.value = index

    def request_close(self):
        if self._closing_since is None:
            self._closing_since = time.monotonic()
            self.stop.set()
            self.shutdown.set()
            self.timer.start()

    def _poll(self):
        for channel, signal in (
            (self.events, self.event), (self.metric_queue, self.metrics),
            (self.preview_queue, self.preview),
        ):
            for _ in range(32):
                try:
                    signal.emit(channel.get_nowait())
                except queue.Empty:
                    break
        if self._closing_since is not None:
            if self.process.pid is None or not self.process.is_alive():
                self._finish_close()
            elif time.monotonic() - self._closing_since > 5:
                # Final application shutdown only; never terminate on ordinary Stop.
                self.process.terminate()
        elif self.process.pid is not None and not self.process.is_alive() and not self._exit_reported:
            self._exit_reported = True
            self.event.emit({
                "kind": "unavailable",
                "message": f"Compute process exited (code {self.process.exitcode}).",
            })

    def _finish_close(self):
        if self._closed:
            return
        self._closed = True
        self.timer.stop()
        if self.process.pid is not None:
            self.process.join(timeout=0)
        for channel in (self.commands, self.events, self.metric_queue,
                        self.preview_queue):
            channel.cancel_join_thread()
            channel.close()
        self.closed.emit()
