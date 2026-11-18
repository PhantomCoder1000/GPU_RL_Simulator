"""Sparse records must remain visible without fabricating learning curves."""

import csv
import json

import numpy as np
import pytest

from gpu_robot_platform.visualization.learning_curves import (
    build_learning_figure, render_learning_curves,
)

METADATA = {"scenario": "dynamic-test", "configuration": {"name": "research-run"}}


def record(steps=128, *, reward=-2., success=0., length=8.):
    return {
        "steps": steps, "elapsed_seconds": steps / 100,
        "average_reward": reward, "success_rate": success, "average_episode_length": length,
        "interval_average_reward": reward, "interval_success_rate": success,
        "interval_average_episode_length": length,
    }


def test_one_training_point_has_a_visible_marker_in_all_panels():
    figure = build_learning_figure(METADATA, [record()], [record(0)], status="stopped")
    try:
        for axis in figure.axes:
            assert len(axis.lines) == 3
            for line in axis.lines:
                assert line.get_marker() not in (None, "None", "", " ")
                assert len(line.get_xdata()) == 1
            assert "one measurement" in axis.get_title()
        assert "Status: stopped" in figure._suptitle.get_text()
        # A real zero success measurement stays at zero, rather than becoming missing.
        assert figure.axes[2].lines[0].get_ydata()[0] == 0
    finally:
        figure.clear()


def test_empty_run_explains_absence_instead_of_plotting_zeroes():
    figure = build_learning_figure(METADATA, [], [], status="stopped")
    try:
        for axis in figure.axes:
            assert not axis.lines
            labels = axis.get_title() + " ".join(text.get_text() for text in axis.texts)
            assert "No training updates recorded" in labels
            assert "No deterministic evaluation recorded" in labels
            assert axis.get_legend() is None
    finally:
        figure.clear()


def test_no_completed_episode_is_not_drawn_as_zero_reward_or_success():
    missing = record(reward=None, success=None, length=None)
    figure = build_learning_figure(METADATA, [missing], [record(0)], status="stopped")
    try:
        for axis in figure.axes:
            assert len(axis.lines) == 1
            assert "Deterministic evaluation" in axis.lines[0].get_label()
            labels = axis.get_title() + " ".join(text.get_text() for text in axis.texts)
            assert "no completed-episode averages" in labels
            assert "Baseline evaluation only" in labels
    finally:
        figure.clear()


def test_missing_interval_remains_a_gap_and_full_history_retains_values():
    rows = [record(128, reward=1., success=.25),
            record(256, reward=2., success=.5),
            record(384, reward=3., success=.75)]
    rows[1]["interval_average_reward"] = None
    figure = build_learning_figure(METADATA, rows, [record(0)], status="finished")
    try:
        np.testing.assert_equal(figure.axes[0].lines[0].get_ydata(), [1., 2., 3.])
        np.testing.assert_equal(figure.axes[0].lines[1].get_ydata(), [1., np.nan, 3.])
        np.testing.assert_equal(figure.axes[2].lines[0].get_ydata(), [25., 50., 75.])
    finally:
        figure.clear()


def test_test_runs_are_labeled_and_rebuild_preserves_saved_data(tmp_path):
    metadata = {**METADATA, "configuration": {"name": "worker-integration-test"}}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (tmp_path / "summary.json").write_text(json.dumps({"status": "stopped"}), encoding="utf-8")
    rows = [record()]
    for filename in ("training.csv", "evaluation.csv"):
        with (tmp_path / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    originals = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    files = render_learning_curves(tmp_path)
    for filename, contents in originals.items():
        assert (tmp_path / filename).read_bytes() == contents
    svg = (tmp_path / "learning_curves.svg").read_text(encoding="utf-8")
    assert "INTEGRATION TEST" in svg and "one measurement" in svg
    assert (tmp_path / "learning_curves.png").read_bytes().startswith(b"\x89PNG")
    assert files == ["learning_curves.png", "learning_curves.svg"]


def test_rebuild_rejects_nonfinite_csv_values(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps(METADATA))
    (tmp_path / "summary.json").write_text(json.dumps({"status": "stopped"}))
    (tmp_path / "training.csv").write_text("steps,elapsed_seconds,average_reward\n1,1,nan\n")
    (tmp_path / "evaluation.csv").write_text("steps,elapsed_seconds,average_reward\n")
    with pytest.raises(ValueError, match="Non-finite"):
        render_learning_curves(tmp_path)


def test_route_graphs_match_counts_and_keep_sparse_markers_and_missing_values():
    metadata = {"scenario": "route-test", "configuration": {
        "environment": {"route": {"destinations": [[2, 1], [4, 1], [6, 1]]}}}}
    training = [{**record(), "average_destinations_reached": 1.5,
                 "interval_average_destinations_reached": None}]
    evaluation = [{**record(0), "average_destinations_reached": .75}]
    figure = build_learning_figure(metadata, training, evaluation, status="stopped")
    try:
        assert len(figure.axes) == 8
        assert figure.axes[2].get_ylabel() == "Complete-route success (%)"
        for axis in figure.axes[6:]:
            assert axis.get_ylabel() == "Destinations reached (count)"
            assert len(axis.lines) == 2
            assert axis.lines[0].get_ydata() == [1.5]
            assert axis.lines[1].get_ydata() == [.75]
            assert all(line.get_marker() not in (None, "None", "") for line in axis.lines)
            assert axis.get_ylim()[1] >= 3
    finally:
        figure.clear()
