# GPU-Accelerated Autonomous Robot Training and Simulation Platform

Using Parallel Reinforcement Learning

A university research project for a native Windows desktop application. The
research question is how genuine GPU-parallel environment simulation changes
environment-step throughput and training time relative to a CPU baseline.

## Current status: Milestone 1

Only the project foundation is implemented:

- Immutable, validated configuration dataclasses and strict versioned JSON.
- Batched environment protocol and fixed-shape tensor/result contracts.
- Explicit CUDA-primary device selection and hardware information utilities.
- Explicit project paths and package-local UTC logging.
- Contract/configuration tests and architecture/benchmark documentation.

There is no environment simulator, PPO implementation, GUI, benchmark runner,
database, visualization, or packaged executable yet. PPO and benchmark
configuration types describe future work; they do not execute it.

CUDA is the primary training architecture. CPU is explicitly available for
correctness validation and research benchmarks, not as a parallel user-facing
training architecture. Missing CUDA raises an error rather than falling back.
The independent scalar correctness oracle will be implemented in Milestone 2.

## Existing development environment

Use the existing repository virtual environment and Python 3.11.9:

    C:\GPU_RL_Simulator\.venv\Scripts\python.exe

The development environment already supplies PyTorch with CUDA, PySide6, NumPy,
PyQtGraph, Pandas, Matplotlib, pytest, pytest-qt, PyInstaller, and Git.
Do not recreate the environment or reinstall Python, PyTorch, or CUDA for this
milestone. No package installation or editable install is needed.

The current package metadata is a foundation, not a distribution or dependency
lock file. Dependency locking and deployment are deferred.

## Run tests

From the repository root in PowerShell:

    & .\.venv\Scripts\python.exe -m pytest -q

pytest is configured to import the src package directly. The suite includes
configuration/JSON validation, geometry schema validation, tensor metadata,
device selection, path safety, logging, and side-effect-free imports.

Tests marked cuda use a tiny real CUDA tensor if CUDA is available, otherwise
they skip. To run only tests that do not require CUDA:

    & .\.venv\Scripts\python.exe -m pytest -q -m "not cuda"

These tests verify contracts, not CPU/CUDA simulation parity or performance.
A Python interpreter that cannot start is an execution-environment blocker,
not an application test failure.

## Structure

- src/gpu_robot_platform/config/: schemas and strict JSON loading.
- src/gpu_robot_platform/environments/: geometry and batched tensor contracts.
- src/gpu_robot_platform/utils/: device, validation, logging, and path helpers.
- config/defaults.json: full schema-version-1 example.
- tests/: foundation tests.
- [Architecture](docs/architecture.md): approved design and compute boundaries.
- [Benchmark protocol](docs/benchmark_protocol.md): controlled measurements.

Other modules will be introduced only when required by their milestones.
Imports create no directories, configure no logging, and do not query CUDA.
Device resolution is explicit. ProjectPaths requires an explicit existing
root; only create_run_directory() creates output directories.

## Configuration

All JSON configurations require schema_version 1. Omitted known fields use
validated defaults. Unknown fields, duplicate JSON keys, non-finite numbers,
invalid numeric types, and incompatible configurations are rejected.

config/defaults.json requests CUDA device 0 and 256 environments. Counts,
timing lengths, and PPO settings are initial configuration examples, not
validated performance or capacity recommendations. Counts of 2048 and 4096
are experimental targets on the RTX 4060 Laptop GPU.

CPU validation/benchmark configurations must explicitly set their purpose and
device, for example:

    {"schema_version": 1, "purpose": "validation", "device": {"backend": "cpu"}, "num_envs": 1}

Training configurations require CUDA and a PPO minibatch no larger than the
rollout batch. Environment-only benchmark configurations do not apply PPO
batch-size constraints; the future PPO benchmark runner must validate its
own workload before execution.

No throughput, speedup, memory-capacity, or learning-time claims have been made.

## Next milestone

Milestone 2 implements the independent scalar reference environment and tests
for movement, swept collisions, rewards, episode boundaries, observations,
and resets. It must precede the batched backends.
