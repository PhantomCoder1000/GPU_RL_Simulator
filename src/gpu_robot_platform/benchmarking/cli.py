"""Environment-only command line interface with CSV and JSON artifacts."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import platform

import torch

from gpu_robot_platform.benchmarking.runner import (
    ACTION_PERIOD, BenchmarkSummary, Measurement, benchmark_count, measurement_dict,
)
from gpu_robot_platform.benchmarking.scenarios import benchmark_environment
from gpu_robot_platform.config.codec import config_to_dict, load_config
from gpu_robot_platform.config.schema import (
    DeviceConfig, ExperimentConfig, RunPurpose,
)


def _csv(path: Path, records: list[dict], fields: list[str]) -> None:
    # Write only completed artifacts; never modify an existing virtual environment.
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def write_results(output: Path, summaries: list[BenchmarkSummary], raw: list[Measurement]) -> None:
    _csv(output / "summary.csv", [asdict(s) for s in summaries],
         list(BenchmarkSummary.__dataclass_fields__))
    _csv(output / "raw.csv", [measurement_dict(m) for m in raw],
         list(Measurement.__dataclass_fields__) + ["environment_steps_per_second"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synchronized CPU/CUDA environment-only benchmark")
    parser.add_argument("--counts", nargs="+", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--config", type=Path, help="Existing experiment JSON; uses environment/benchmark fields")
    parser.add_argument("--output", type=Path, help="New directory; must not already exist")
    args = parser.parse_args(argv)
    source = load_config(args.config) if args.config else ExperimentConfig(
        purpose=RunPurpose.BENCHMARK, environment=benchmark_environment(),
    )
    overrides = {
        name: value for name, value in (
            ("environment_counts", None if args.counts is None else tuple(args.counts)),
            ("measured_batch_steps", args.steps), ("warmup_batch_steps", args.warmup),
            ("repeats", args.repeats), ("cpu_threads", args.cpu_threads),
        ) if value is not None
    }
    try:
        plan = replace(source.benchmark, **overrides)
        seed = source.seed if args.seed is None else args.seed
        request = replace(
            source, purpose=RunPurpose.BENCHMARK, seed=seed, benchmark=plan,
            device=DeviceConfig(index=args.device_index),
        )
        if len(source.environment.map.start_pool) != 1 or len(source.environment.map.target_pool) != 1:
            raise ValueError("paired benchmark requires singleton reset pools")
    except ValueError as error:
        parser.error(str(error))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output or Path("experiments") / f"environment_benchmark_{stamp}"
    # Explicit new output only. Never overwrite earlier measurements.
    output = output.resolve()
    protected = Path(__file__).resolve().parents[3] / ".venv"
    if output.is_relative_to(protected.resolve()):
        parser.error("benchmark output must not be inside .venv")
    if output.exists():
        parser.error(f"output already exists: {output}")
    output.mkdir(parents=True)
    cuda_available = torch.cuda.is_available()
    device_info = None
    if cuda_available and args.device_index < torch.cuda.device_count():
        properties = torch.cuda.get_device_properties(args.device_index)
        device_info = {
            "name": properties.name, "total_memory_bytes": properties.total_memory,
            "index": args.device_index,
        }
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
        "torch_version": str(torch.__version__), "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": cuda_available, "gpu": device_info,
        "cpu_threads": plan.cpu_threads or torch.get_num_threads(),
        "cpu_interop_threads": torch.get_num_interop_threads(),
        "action_period": ACTION_PERIOD, "preflight_steps": 16,
        "configuration": config_to_dict(request),
        "timing": "synchronized host wall time; median of repeated equal-work blocks",
        "scope": "environment-only; includes automatic resets; excludes setup/action upload",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    summaries, raw = [], []
    print(f"Environment-only; CPU threads={metadata['cpu_threads']}; repeats={plan.repeats}; steps/block={plan.measured_batch_steps}", flush=True)
    print(" N       CPU sec     GPU sec       CPU steps/s     GPU steps/s    speedup", flush=True)
    def display(value):
        return "-" if value is None else f"{value:.3f}"
    for count in plan.environment_counts:
        summary, measurements = benchmark_count(
            source.environment, count, plan, seed=seed, device_index=args.device_index,
        )
        summaries.append(summary)
        raw.extend(measurements)
        write_results(output, summaries, raw)
        print(
            f"{count:5d} {display(summary.cpu_elapsed_seconds):>13}"
            f" {display(summary.gpu_elapsed_seconds):>11}"
            f" {display(summary.cpu_steps_per_second):>17}"
            f" {display(summary.gpu_steps_per_second):>15} {display(summary.speedup):>10}",
            flush=True,
        )
        for backend, reason in (("CPU", summary.cpu_reason), ("CUDA", summary.gpu_reason)):
            if reason:
                print(f"  {backend} unavailable at N={count}: {reason}", flush=True)
    print(f"Saved metadata, raw blocks, and summaries to {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
