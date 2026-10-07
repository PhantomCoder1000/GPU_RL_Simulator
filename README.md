# GPU-Accelerated Autonomous Robot Training and Simulation Platform

Using Parallel Reinforcement Learning

A university research project for a native Windows desktop application.
CUDA is the primary execution architecture; CPU provides validation and
benchmark baselines. No performance claims are made before measurement.

## Current status: functional simulation prototype

Implemented:

- Existing immutable configuration/tensor/environment contracts.
- Independent scalar Python/NumPy correctness oracle.
- Batched PyTorch CPU and CUDA navigation environments.
- Swept circular obstacle collisions, boundaries, target success, normalized
  progress rewards, termination, maximum-step truncation, masked autoresets.
- Deterministic oracle/CPU and CPU/CUDA parity, device, reset, and shape tests.
- Headless environment-only timing with warmup, repeated synchronized blocks,
  paired action/reset workloads, raw CSV results, and metadata.

PPO, GUI, compute-worker transport, database, designer, experiment manager,
advanced visualization, and packaging remain out of scope. The approved
separate GUI compute worker architecture is retained for a later stage.
No dependency installation or environment modification is needed.

## Existing environment and tests

Use the existing Python 3.11.9 environment from the repository root:

    & .\.venv\Scripts\python.exe -m pytest -q

Focused simulation and benchmark tests:

    & .\.venv\Scripts\python.exe -m pytest -q tests/environments tests/benchmarking

CPU/oracle tests when CUDA is unavailable:

    & .\.venv\Scripts\python.exe -m pytest -q -m "not cuda"

CUDA tests skip only when a CUDA device is unavailable. They include real mixed
episode batches and device checks. The sync-debug test detects supported host
synchronizations; structural guards also reject explicit hot-path host reads
and environment loops. These are not substitutes for eventual profiling.
An interpreter that cannot start is an execution-session blocker, not an
application test failure. Milestone 1 was verified locally: 131 passed,
1 skipped (Windows symlink creation unavailable).

Do not recreate .venv, reinstall Python/PyTorch/CUDA, or change system settings.
No editable install is required; pytest imports src directly and benchmark_env.py
bootstraps the checkout. Package metadata is not a final dependency lock or
deployment specification.

## Benchmark

Quick pilot (explicit single-thread CPU diagnostic):

    & .\.venv\Scripts\python.exe .\benchmark_env.py --counts 1 64 256 1024 4096 --steps 256 --warmup 64 --repeats 3 --cpu-threads 1

Full requested count matrix, using and recording current CPU thread settings:

    & .\.venv\Scripts\python.exe .\benchmark_env.py --counts 1 16 64 256 512 1024 2048 4096 --steps 2048 --warmup 256 --repeats 5

Optional --cpu-threads controls only this process. Compare a suitable documented
multicore CPU baseline before interpreting final speedup. Optional --config
loads existing experiment JSON; benchmark reset pools must be singleton for
equivalent workloads. Optional --output names a new output directory.

The terminal reports N, median CPU/GPU elapsed seconds, individual environment
steps/sec, and speedup. Default output goes to a unique UTC-stamped folder in
experiments/, containing:

- metadata.json: configuration, software/device/thread settings, timing scope.
- raw.csv: every completed backend/repetition timing block.
- summary.csv: median times/throughput, speedup, status and unavailable reasons.

Persistent allocation, geometry/action uploads, and parity preflight occur
outside timing. CUDA synchronizes at block boundaries, never each timed step.
Unavailable CUDA or actual allocation failures leave missing results blank
and report the reason. Unexpected bugs/parity failures stop execution.
2048/4096 are experimental targets, not guaranteed capacities.

## Environment API

Import the primary backend explicitly:

    from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
    import torch

    env = CUDAEnvironment(num_envs=256, seed=0)
    actions = torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)
    transition = env.step(actions)
    # All transition tensors are on CUDA.
    # Copy into owned rollout storage before the next mutating call.
    env.close()

CPUEnvironment uses the same tensor API for validation/benchmarks.
ReferenceEnvironment accepts one integer action and returns scalar fields and
NumPy observations; its geometry implementation is independent of torch.

All backends use nine discrete actions: wait, E, NE, N, NW, W, SW, S, SE.
Observations expose robot position, target displacement, and padded obstacle
geometry. See architecture documentation for normalization and event precedence.

step_observations describe the transition before automatic reset.
next_observations describe the next state after automatic reset. Terminal
statistics are valid only on ended episodes. Tensor results borrow reusable
buffers; freezing their dataclass does not freeze the buffers.

reset_mask uses device bool masks and preserves unselected visible state.
Fixed-size candidate generation advances the private RNG even for all-false
masks. Identical CPU/CUDA random streams are not assumed. set_state is a
device-local debug/test utility whose callers provide valid geometry/values.
snapshot explicitly copies selected display data to CPU; it is never called
by step. The CUDA step/reset computation has no CPU/GPU state transfer.

## Structure and documentation

- src/gpu_robot_platform/config/: existing strict versioned configuration.
- src/gpu_robot_platform/environments/: contracts, oracle, batched backends.
- src/gpu_robot_platform/benchmarking/: headless environment-only engine.
- src/gpu_robot_platform/utils/: device, paths, logging, validation.
- config/defaults.json: schema-version-1 example.
- tests/: foundation, simulation/parity, benchmark checks.
- [Architecture](docs/architecture.md)
- [Benchmark protocol](docs/benchmark_protocol.md)

Contract-only imports still avoid torch/CUDA initialization. Backend imports
load torch but do not allocate GPU state until an environment is constructed.
Map geometry uploads once at construction. Eager operations allocate transient
intermediates; performance optimization is deferred until measured.

## Next task

Run the complete local test suite, then pilot/full benchmarks and review actual
results. Once the simulation is verified, the next implementation stage is
headless PPO with a fully GPU-resident rollout/GAE/update pipeline. PPO and GUI
will not start automatically.
