import csv
import json
from unittest.mock import patch

import pytest
import torch

from gpu_robot_platform.benchmarking.cli import main, write_results
from gpu_robot_platform.benchmarking.runner import (
    Measurement, action_tape, benchmark_count, summarize,
)
from gpu_robot_platform.benchmarking.scenarios import benchmark_environment
from gpu_robot_platform.benchmarking.timing import timed_steps
from gpu_robot_platform.config.schema import BenchmarkConfig


def test_equivalent_action_tape_is_fixed_shape_and_reproducible():
    tape = action_tape(16)
    assert tape.shape == (72, 16)
    assert tape.dtype is torch.int64
    assert tape.device.type == "cpu"
    torch.testing.assert_close(tape, action_tape(16))
    assert tape.min() >= 0
    assert tape.max() <= 8


def test_throughput_and_speedup_use_equal_transitions():
    plan = BenchmarkConfig(measured_batch_steps=100, repeats=2)
    raw = [
        Measurement(16, "cpu", 0, 100, 1600, 2.0),
        Measurement(16, "cpu", 1, 100, 1600, 4.0),
        Measurement(16, "cuda", 0, 100, 1600, 1.0),
        Measurement(16, "cuda", 1, 100, 1600, 2.0),
    ]
    result = summarize(16, plan, raw, {"cpu": "", "cuda": ""})
    assert result.cpu_elapsed_seconds == 3.0
    assert result.gpu_elapsed_seconds == 1.5
    assert result.speedup == 2.0
    assert result.speedup == result.gpu_steps_per_second / result.cpu_steps_per_second


def test_missing_gpu_never_produces_fabricated_results():
    plan = BenchmarkConfig(measured_batch_steps=100, repeats=2)
    raw = [Measurement(1, "cpu", repeat, 100, 100, 1.0) for repeat in range(2)]
    result = summarize(1, plan, raw, {"cpu": "", "cuda": "CUDA unavailable"})
    assert result.gpu_elapsed_seconds is None
    assert result.gpu_steps_per_second is None
    assert result.speedup is None
    assert result.gpu_reason == "CUDA unavailable"


def test_timer_synchronizes_at_block_boundaries_only():
    events = []
    class Environment:
        device = torch.device("cuda", 0)
        def step(self, _):
            events.append("step")
    with patch("torch.cuda.synchronize", side_effect=lambda _: events.append("sync")):
        elapsed = timed_steps(Environment(), torch.zeros((2, 1), dtype=torch.int64), 5)
    assert elapsed > 0
    assert events == ["sync"] + ["step"] * 5 + ["sync"]


def test_cpu_benchmark_and_csv_artifacts_without_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    plan = BenchmarkConfig(environment_counts=(2,), warmup_batch_steps=2,
                           measured_batch_steps=4, repeats=2, cpu_threads=1)
    previous_threads = torch.get_num_threads()
    summary, raw = benchmark_count(benchmark_environment(), 2, plan)
    assert torch.get_num_threads() == previous_threads
    assert summary.cpu_elapsed_seconds > 0
    assert summary.gpu_elapsed_seconds is None
    assert "CUDA" in summary.gpu_reason
    assert len(raw) == 2
    assert all(m.transitions == 8 for m in raw)
    write_results(tmp_path, [summary], raw)
    with (tmp_path / "raw.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 2
    assert records[0]["environment_count"] == "2"


def test_cli_creates_reproducible_artifacts_and_reports_unavailable_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "benchmark"
    assert main(["--counts", "2", "--steps", "4", "--warmup", "2",
                 "--repeats", "2", "--cpu-threads", "1", "--output", str(output)]) == 0
    metadata = json.loads((output / "metadata.json").read_text())
    assert not metadata["cuda_available"]
    assert metadata["cpu_threads"] == 1
    assert metadata["scope"].startswith("environment-only")
    assert (output / "raw.csv").exists()
    assert (output / "summary.csv").exists()
    with pytest.raises(SystemExit):
        main(["--output", str(output)])


@pytest.mark.cuda
def test_small_real_cpu_cuda_benchmark():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    plan = BenchmarkConfig(environment_counts=(2,), warmup_batch_steps=2,
                           measured_batch_steps=4, repeats=2)
    summary, raw = benchmark_count(benchmark_environment(), 2, plan)
    assert summary.cpu_elapsed_seconds > 0
    assert summary.gpu_elapsed_seconds > 0
    assert summary.speedup == pytest.approx(
        summary.cpu_elapsed_seconds / summary.gpu_elapsed_seconds
    )
    assert len(raw) == 4

@pytest.mark.parametrize("kwargs", [
    {"elapsed_seconds": 0.0}, {"elapsed_seconds": float("nan")},
    {"transitions": 7}, {"backend": "fake"}, {"repeat": -1},
])
def test_invalid_measurement_cannot_produce_a_speedup(kwargs):
    values = dict(environment_count=2, backend="cpu", repeat=0,
                  batch_steps=4, transitions=8, elapsed_seconds=1.0)
    values.update(kwargs)
    with pytest.raises(ValueError):
        Measurement(**values)


def test_genuine_oom_is_reported_without_fabricating_gpu_timing(monkeypatch):
    def oom(*args, **kwargs):
        raise torch.OutOfMemoryError("test allocation cannot fit")
    monkeypatch.setattr("gpu_robot_platform.benchmarking.runner.CUDAEnvironment", oom)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    plan = BenchmarkConfig(environment_counts=(2,), warmup_batch_steps=2,
                           measured_batch_steps=4, repeats=2, cpu_threads=1)
    summary, raw = benchmark_count(benchmark_environment(), 2, plan)
    assert summary.gpu_elapsed_seconds is None
    assert "OutOfMemoryError" in summary.gpu_reason
    assert summary.speedup is None
    assert len(raw) == 2


def test_programming_errors_are_not_disguised_as_capacity_limits(monkeypatch):
    def bug(*args, **kwargs):
        raise RuntimeError("unexpected implementation error")
    monkeypatch.setattr("gpu_robot_platform.benchmarking.runner.CUDAEnvironment", bug)
    with pytest.raises(RuntimeError, match="implementation error"):
        benchmark_count(benchmark_environment(), 2, BenchmarkConfig())
