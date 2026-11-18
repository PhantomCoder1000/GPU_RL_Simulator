# GPU-Accelerated Autonomous Robot Training and Simulation Platform

Using Parallel Reinforcement Learning

A university research project for a native Windows desktop application.
CUDA is the primary execution architecture; CPU provides validation and
benchmark baselines. No performance claims are made before measurement.

## Research attribution and contribution

The project implements established PPO and GAE algorithms. GPU-resident robot
learning is also established prior work, including Isaac Gym; this application
uses its own simple 2D PyTorch environment rather than the Isaac Gym simulator.
The contribution is the project-specific navigation task, desktop integration,
correctness checks and measured CPU/CUDA comparison on the available hardware.
This is not a claim of a new reinforcement learning algorithm or the first
GPU-parallel robot training platform.

See [research references and attribution](docs/references.md) and the
[scoped originality review](docs/originality_review.md). The project was developed
with AI assistance in this conversation; any submission should describe that
assistance according to the university's requirements.

## Current status: presentation prototype

Implemented:

- Existing immutable configuration/tensor/environment contracts.
- Independent scalar Python/NumPy correctness oracle.
- Batched PyTorch CPU and CUDA navigation environments.
- Swept circular obstacle collisions, boundaries, target success, normalized
  progress rewards, termination, maximum-step truncation, masked autoresets.
- Deterministic oracle/CPU and CPU/CUDA parity, device, reset, and shape tests.
- Headless environment-only timing with warmup, repeated synchronized blocks,
  paired action/reset workloads, raw CSV results, and metadata.

The presentation stage adds basic CUDA PPO, policy save/load and deterministic
evaluation, a separate Windows compute process, and one native PySide6 window.
Database, designer, experiment manager, eight finished pages and packaging remain
deferred. No dependency installation or environment modification is needed.

## Launch the presentation

    & .\.venv\Scripts\python.exe .\launch_gui.py

Stage 1 adds an optional **Stage 1: dynamic obstacles** scenario in the same
window. Selecting a scenario resets retained weights. Moving circles are orange;
static circles remain grey. Every GUI run saves CSV records, configuration,
checkpoints and PNG/SVG learning curves to a new `experiments/stage1_*` directory.
The window displays the saved path. The default static scenario and the
historical single-thread CPU pilot remain available and unchanged.

Fresh dynamic-obstacle training with periodic deterministic evaluation:

    & .\.venv\Scripts\python.exe .\train_ppo.py --config .\config\dynamic_obstacles.json --updates 64 --eval-interval 4 --eval-episodes 128 --balanced-evaluation --stop-on-target

The first measured Stage 1 CUDA run improved deterministic success from 0% to
75% on the configured map after 1,048,576 transitions. It did not meet the 80%
criterion. This single-seed result is not held-out generalization or a dynamic
CPU/GPU speedup result. See [Stage 1 semantics, outputs and acceptance gate](docs/stage1_dynamic_obstacles.md).
Old static policies cannot be loaded into the changed dynamic observation layout.

Small CUDA PPO smoke run (two updates and deterministic evaluation):

    & .\.venv\Scripts\python.exe .\train_ppo.py --num-envs 256 --rollout-length 32 --epochs 2 --minibatch-size 512 --updates 2 --eval-episodes 8 --save .\models\ppo_smoke.pt

The window renders one selected environment while PPO remains batched on CUDA.
Start/Stop/Reset run through a spawned compute process; GUI widgets stay on the
main thread. Save/Load persists policy weights while idle. Another Start keeps
weights with fresh optimizer state and per-run statistics; Reset discards them.
Short training runs establish functioning PPO, not convergence.

The performance panel loads the saved pilot, with the exact qualification
**Pilot benchmark — single-thread CPU baseline**. The measured 4,096-environment
result is CPU ~335,488 versus GPU ~2,203,673 env steps/s, ~6.57x. This is historical
environment-only performance, not PPO or multicore CPU performance. A tracked
fallback preserves the user-verified measurements if experiment artifacts are
absent. See [presentation contracts and limitations](docs/presentation_prototype.md).

## Presentation learning validation

The presentation now uses a separate short navigation map with varied starts,
targets in four directions, two collidable obstacles and stronger progress
shaping. The goal radius remains 0.25. The original benchmark workload/results
are unchanged. See the [20-point learning audit](docs/learning_diagnosis.md).

Fresh CUDA training with an untrained baseline, balanced periodic deterministic
evaluations and best-policy saving:

    & .\.venv\Scripts\python.exe .\train_ppo.py --config .\config\learning_validation.json --updates 64 --eval-interval 4 --eval-episodes 128 --balanced-evaluation --stop-on-target --save-best .\models\presentation_learning_best.pt

Each evaluation reports actual success, reward and episode length. The saved
policy is reloaded and checked; a missed 80% target is reported with exit code 2.
Results/configuration/history go to
models/presentation_learning_best.pt.validation.json. Validation refuses --load
so this command starts from scratch. Stop concurrent GUI training during the run,
then load the best policy through the existing GUI controls. Use Reset before
fresh GUI training.

No convergence result is claimed until measured locally.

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
1 skipped (Windows symlink creation unavailable). The subsequent simulation
stage was verified locally: 195 passed, 1 skipped, 0 failed. New presentation
tests require local execution; these earlier totals do not include PPO/GUI.

Do not recreate .venv, reinstall Python/PyTorch/CUDA, or change system settings.
No editable install is required; pytest imports src directly and benchmark_env.py
bootstraps the checkout. launch_gui.py and train_ppo.py do the same. Package metadata is not a final dependency lock or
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
- src/gpu_robot_platform/rl/: network, owned rollout, GAE, PPO, evaluation, checkpoints.
- src/gpu_robot_platform/application/: compute worker and presentation run configuration.
- src/gpu_robot_platform/gui/: main-thread controller, native window and map canvas.
- src/gpu_robot_platform/storage/: qualified pilot artifact reader.
- src/gpu_robot_platform/utils/: device, paths, logging, validation.
- config/defaults.json: schema-version-1 example.
- config/presentation_pilot.json: user-verified fallback benchmark measurements.
- tests/: foundation, simulation/parity, benchmark, PPO, transport and GUI checks.
- [Architecture](docs/architecture.md)
- [Benchmark protocol](docs/benchmark_protocol.md)

Contract-only imports still avoid torch/CUDA initialization. Backend imports
load torch but do not allocate GPU state until an environment is constructed.
Map geometry uploads once at construction. Eager operations allocate transient
intermediates; performance optimization is deferred until measured.

## Next task

Stage 2 ordered destinations is described in
[Stage 2 configuration, semantics and commands](docs/stage2_multiple_destinations.md).
Choose **Stage 2: ordered destinations** in the existing desktop, or run:

```powershell
& .\.venv\Scripts\python.exe .\train_ppo.py --config .\config\multiple_destinations.json --balanced-evaluation
```

This starts a fresh policy and saves a new stage2 run with ordered-route metrics,
best/final policies and PNG/SVG graphs. The historical pilot benchmark is unchanged.
Stage 3 (interacting robots) is not implemented or started automatically.

Run the full local suite, the short CUDA PPO smoke command and the desktop
presentation. Verify Stop/Reset/Save/Load while watching one selected robot.
Learning quality and training throughput still need measurement. No further
milestone, benchmark campaign or commit starts automatically.


### Stage 3: two interacting robots

Select **Stage 3: two interacting robots** in the existing GUI, or run:

```powershell
.venv\Scripts\python.exe train_ppo.py --config config/two_robots.json --updates 64 --eval-interval 4 --eval-episodes 32 --balanced-evaluation
```

N counts independent worlds, with **two collidable robots in each world**.
Each robot has its own ordered route. Completed robots stop and remain obstacles;
collisions fail the shared episode; team success requires both routes complete.
A shared PPO policy uses completion/episode masks and a new checkpoint layout.
See [Stage 3 semantics, masks and commands](docs/stage3_two_robots.md) and
[actual validation results](docs/stage3_completion.md). Previous scenario policies
and historical results remain separate. Stop scope is Stage 3.


### Corrected default scenarios: varied starts, goals and obstacles

The GUI/CLI now use 64 validated, obstructed layouts per scenario, resampled per
world episode. Training uses 48 layouts and validation uses a separate 16.
Selected-world snapshots carry actual routes, origins and static/moving geometry.
Restart the GUI and use Reset before fresh training; the old clear-lane 100%
result does not describe these harder scenarios. The bounded corrected Stage 3
run achieved 6.25% validation success and missed its target. See
[the correction, test evidence and learning limitations](docs/varied_layouts.md).


### Learned-policy playback and improved validation

Current varied training uses a 512-update ceiling, stronger exploration and
coordinate-aware shared policies. Stage 3 retains left/right information while
normalizing rotations. The final bounded run reached **93.75% validation team
success on 16 held-out layouts**, stopping at 80 updates. The 6.25% result above
is the earlier baseline. Full results and retained failed iterations are in
[learning improvement and continuous playback](docs/learning_and_playback.md).

Restart the GUI, select Stage 3 and Load
`experiments/learning_playback_quadrant_20261027_run1/policy_best_format2.pt`.
Loading or naturally finishing training starts inference-only playback. Stop
Playback and Reset remain responsive; training counters/files do not grow.
Cumulative training and deterministic validation success are labeled separately.
