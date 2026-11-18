"""Real spawned CUDA worker exports records on normal completion and Stop."""

import csv
import json
import multiprocessing as mp
import queue
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from gpu_robot_platform.application.presentation_config import presentation_config
from gpu_robot_platform.application.worker import compute_worker


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("stop_after_update", [False, True])
@pytest.mark.parametrize("scenario", ["dynamic", "route", "team"])
def test_spawned_worker_saves_dynamic_run_and_stopped_records(stop_after_update, tmp_path, scenario):
    context = mp.get_context("spawn")
    commands, events = context.Queue(16), context.Queue(32)
    metrics, previews = context.Queue(2), context.Queue(1)
    selected = context.Value("i", 0)
    stop, shutdown = context.Event(), context.Event()
    process = context.Process(target=compute_worker,
                              args=(commands, events, metrics, previews, selected, stop, shutdown))
    config = presentation_config(16, scenario=scenario, rollout_length=8, epochs=1,
                                 updates=100 if stop_after_update else 2)
    config = replace(config, name="worker-integration-test",
                     evaluation=replace(config.evaluation, episodes=16))
    directory = None
    terminal = None
    process.start()
    deadline = time.monotonic() + 60
    try:
        ready = events.get(timeout=20)
        assert ready["kind"] == "ready", ready
        commands.put({"kind": "start", "config": config, "run_id": 1,
                      "output_directory": str(tmp_path / "worker-run")})
        while time.monotonic() < deadline:
            try:
                report = metrics.get_nowait()
                if stop_after_update:
                    stop.set()
            except queue.Empty:
                pass
            try:
                event = events.get(timeout=.05)
            except queue.Empty:
                continue
            assert event["kind"] != "error", event
            if event["kind"] == "started":
                directory = Path(event["results_directory"])
            elif event["kind"] in ("finished", "stopped"):
                terminal = event
                break
        assert terminal is not None, "CUDA worker did not finish before the test deadline"
        assert terminal["kind"] == ("stopped" if stop_after_update else "finished")
        assert directory == (tmp_path / "worker-run").resolve()
        assert terminal.get("plot_error") is None
        summary = json.loads((directory / "summary.json").read_text())
        metadata = json.loads((directory / "metadata.json").read_text())
        assert metadata["fresh_policy"] and metadata["origin"] == "gui"
        assert metadata["observation_layout"] == config.environment.observations.layout_id
        assert summary["training_rows"] >= 1
        assert summary["evaluation_rows"] >= 1
        assert summary["status"] == terminal["kind"]
        with (directory / "training.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert int(rows[-1]["steps"]) == summary["last_training"]["steps"]
        assert (directory / "policy_final.pt").is_file()
        assert (directory / "policy_best.pt").is_file()
        assert (directory / "learning_curves.png").is_file()
        if scenario == "team":
            assert metadata["robots_per_world"] == 2
            assert metadata["parallel_world_count"] == 16
            assert summary["last_evaluation"]["team_success_rate"] == summary["last_evaluation"]["success_rate"]
        if scenario == "route":
            assert metadata["route"]["count"] == 3
            assert summary["last_evaluation"]["route_success_rate"] == summary["last_evaluation"]["success_rate"]
    finally:
        stop.set()
        shutdown.set()
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        for channel in (commands, events, metrics, previews):
            channel.cancel_join_thread()
            channel.close()
