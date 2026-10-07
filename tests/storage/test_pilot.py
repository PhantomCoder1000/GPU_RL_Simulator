"""Benchmark presentation never relabels a multicore baseline."""

import csv
import json
from pathlib import Path

import pytest

from gpu_robot_platform.storage.benchmark_results import (
    PILOT_LABEL, load_pilot, read_artifact,
)

ROOT = Path(__file__).resolve().parents[2]


def artifact(tmp_path, *, threads=1, scope="environment-only", invalid=False):
    directory = tmp_path / "experiments/environment_benchmark_test"
    directory.mkdir(parents=True)
    (directory / "metadata.json").write_text(json.dumps({
        "cpu_threads": threads, "scope": scope,
        "gpu": {"name": "NVIDIA GeForce RTX 4060 Laptop GPU"},
    }), encoding="utf-8")
    rows = json.loads((ROOT / "config/presentation_pilot.json").read_text(encoding="utf-8"))["rows"]
    if invalid:
        rows[-1]["speedup"] = 99
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return directory


def test_fallback_keeps_verified_values_and_single_thread_label(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/presentation_pilot.json").write_text(
        (ROOT / "config/presentation_pilot.json").read_text(encoding="utf-8"), encoding="utf-8",
    )
    pilot = load_pilot(tmp_path)
    assert pilot.label == PILOT_LABEL
    assert [row.speedup for row in pilot.rows] == [.270, .446, .783, 2.771, 6.569]
    assert pilot.rows[-1].cpu_steps_per_second == 335488
    assert pilot.rows[-1].gpu_steps_per_second == 2203673
    assert "User-verified" in pilot.source


def test_compatible_saved_artifact_preferred(tmp_path):
    directory = artifact(tmp_path)
    pilot = load_pilot(tmp_path)
    assert pilot.source == str(directory / "summary.csv")


@pytest.mark.parametrize("kwargs", [
    {"threads": 8}, {"scope": "PPO"}, {"invalid": True},
])
def test_misleading_artifacts_rejected(tmp_path, kwargs):
    with pytest.raises(ValueError):
        read_artifact(artifact(tmp_path, **kwargs))
