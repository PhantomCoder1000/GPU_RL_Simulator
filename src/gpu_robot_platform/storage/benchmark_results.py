"""Read verified environment-only pilot results, retaining baseline provenance."""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

PILOT_LABEL = "Pilot benchmark — single-thread CPU baseline"
PILOT_COUNTS = (1, 64, 256, 1024, 4096)


@dataclass(frozen=True)
class PilotRow:
    environment_count: int
    cpu_steps_per_second: float
    gpu_steps_per_second: float
    speedup: float


@dataclass(frozen=True)
class PilotResults:
    rows: tuple[PilotRow, ...]
    source: str
    gpu: str
    label: str = PILOT_LABEL


def _rows(records):
    result = {}
    for record in records:
        count = int(record["environment_count"])
        if count not in PILOT_COUNTS:
            continue
        if count in result:
            raise ValueError("duplicate pilot environment count")
        if record.get("cpu_status", "ok") != "ok" or record.get("gpu_status", "ok") != "ok":
            raise ValueError("pilot contains unsuccessful timing rows")
        numbers = tuple(float(record[key]) for key in (
            "cpu_steps_per_second", "gpu_steps_per_second", "speedup",
        ))
        if not all(math.isfinite(value) and value > 0 for value in numbers):
            raise ValueError("pilot numbers must be finite and positive")
        # User fallback is rounded; require consistency within rounding tolerance.
        if not math.isclose(numbers[1] / numbers[0], numbers[2], rel_tol=0.005):
            raise ValueError("pilot speedup is inconsistent with throughput")
        result[count] = PilotRow(count, *numbers)
    if set(result) != set(PILOT_COUNTS):
        raise ValueError("pilot requires all five verified counts")
    return tuple(result[count] for count in PILOT_COUNTS)


def read_artifact(directory) -> PilotResults:
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("pilot metadata must be an object")
    if metadata.get("cpu_threads") != 1:
        raise ValueError("artifact does not use the single-thread CPU baseline")
    scope = metadata.get("scope")
    if not isinstance(scope, str) or not scope.startswith("environment-only"):
        raise ValueError("artifact is not an environment-only benchmark")
    gpu = metadata.get("gpu")
    if not isinstance(gpu, dict) or gpu.get("name") != "NVIDIA GeForce RTX 4060 Laptop GPU":
        raise ValueError("artifact is not the verified RTX 4060 Laptop GPU pilot")
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as source:
        rows = _rows(csv.DictReader(source))
    return PilotResults(rows, str(directory / "summary.csv"), metadata["gpu"]["name"])


def load_pilot(root) -> PilotResults:
    root = Path(root)
    # Prefer the exact user-verified pilot, then compatible saved measurements.
    preferred = root / "experiments/environment_benchmark_20261007T011230_387458Z"
    candidates = [preferred] + sorted(
        (root / "experiments").glob("environment_benchmark_*"), reverse=True,
    )
    for directory in candidates:
        try:
            return read_artifact(directory)
        except (OSError, ValueError, KeyError, TypeError, csv.Error):
            continue
    fallback_path = root / "config/presentation_pilot.json"
    fallback = json.loads(fallback_path.read_text(encoding="utf-8"))
    if fallback.get("cpu_threads") != 1 or fallback.get("scope") != "environment-only":
        raise ValueError("invalid fallback pilot provenance")
    return PilotResults(
        _rows(fallback["rows"]), fallback["provenance"], fallback["gpu"],
    )
