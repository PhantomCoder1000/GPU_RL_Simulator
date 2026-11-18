# Stage 1 completion report

Date: 25 October 2026. Scope: dynamic obstacles and saved results only.
The next faculty stages have not been implemented. No commit was created.

## Files created

- `config/dynamic_obstacles.json`
- `src/gpu_robot_platform/storage/run_results.py`
- `tests/environments/test_dynamic_obstacles.py`
- `tests/storage/test_run_results.py`
- `tests/application/test_dynamic_worker.py`
- `docs/stage1_dynamic_obstacles.md`
- `docs/stage1_completion.md` (this report)

## Files modified in this stage

- `README.md`
- `docs/architecture.md`
- `src/gpu_robot_platform/application/presentation_config.py`
- `src/gpu_robot_platform/application/worker.py`
- `src/gpu_robot_platform/config/codec.py`
- `src/gpu_robot_platform/environments/api.py`
- `src/gpu_robot_platform/environments/reference_env.py`
- `src/gpu_robot_platform/environments/specs.py`
- `src/gpu_robot_platform/environments/tensor_env.py`
- `src/gpu_robot_platform/environments/tensor_kernels.py`
- `src/gpu_robot_platform/environments/tensor_state.py`
- `src/gpu_robot_platform/environments/tensors.py`
- `src/gpu_robot_platform/gui/main_window.py`
- `src/gpu_robot_platform/gui/map_canvas.py`
- `src/gpu_robot_platform/rl/checkpoint.py`
- `src/gpu_robot_platform/rl/cli.py`
- `src/gpu_robot_platform/rl/trainer.py`
- `src/gpu_robot_platform/rl/validation.py`
- `tests/environments/test_hot_path_structure.py`
- `tests/gui/test_presentation.py`
- `tests/rl/test_learning_configuration.py`

The preceding attribution edits in README/architecture were preserved. Existing
edits to `rl/ppo.py` and `rl/rollout.py`, the untracked originality/reference
documents, saved policies and presentation were not replaced by this stage.

## Implementation decisions

Moving circles use configurable axis-aligned corridors. A tick is one linear
segment to a clamped endpoint. A reached limit reverses velocity for the next
tick; unused travel is discarded. Relative swept circle collision handles both
robot and obstacle movement, including passing through a stationary robot.
Collision and termination precedence remain unchanged. The reward and goal
radius have not been weakened.

CUDA state includes per-environment obstacle geometry/velocity. Ended lanes reset
their motion phase using device masks; other lanes continue independently.
Static maps retain their shared geometry path. The independent scalar oracle
implements the same semantics separately. No individual-environment Python loop
or explicit CPU/GPU transfer appears in the CUDA step/reset hot path.

Static observations remain 68-dimensional by default. Motion observations add
signed velocities, producing 100 dimensions for 16 slots. Policies carry a layout
tag; incompatible or untagged motion policies fail clearly. Legacy static
policies still load in static mode. Scenario selection resets retained weights.

The existing spawned worker remains the only GUI-side CUDA owner. It records
all completed update metrics before dropping obsolete display frames, evaluates
separately, saves policies and exports graphs after compute. Qt tests render
moving obstacle snapshots offscreen; native interactive review remains a manual
acceptance step.

## Validation and actual outcomes

- Existing-suite baseline: **254 passed, 1 skipped** in 12.73 seconds.
- Final full suite: **278 passed, 1 skipped** in 37.42 seconds.
- Skip: Windows symlink creation unavailable in this session.
- Warning: PyTorch documents synchronization debug detection as a prototype.
- The suite includes actual CUDA parity/device checks and real spawned-worker
  tests for normal completion and cooperative Stop, with saved records/graphs.
- `git diff --check` passed.
- SHA-256 checks confirmed all **13 protected files** were unchanged: benchmark
  Python files, original pilot artifacts/fallback, existing saved policies and
  the virtual-environment configuration/interpreter. No packages were installed
  and no environment or system configuration was changed.

Tests used a fresh repository-local `--basetemp` directory, avoiding the earlier
session's denied atomic replacements in the sandbox's default temporary folder.
Checkpoint atomic replacement logic was not weakened.

The real fresh seed-0 CUDA validation ran 64 updates at 256 environments and
64-step rollouts, collecting **1,048,576 transitions**. Its saved best policy was
reloaded and evaluated again.

| Metric | Baseline | Best / final deterministic evaluation |
| --- | ---: | ---: |
| Success | 0% | **75% (96/128)** |
| Average episode reward | -2.50218 | **4.51219** |
| Average episode length | 7.9375 | **24.0625 steps** |
| Collision rate | 100% | **0%** |
| Timeout rate | 0% | **25%** |

Validation elapsed time was about **69.44 seconds**, excluding initial setup and
final graph export. Exit code **2** is the truthful missed-80%-target outcome,
not a unit-test failure. The task shows measurable learning but has not passed
the proposed learning-quality gate.

Artifacts are in:
`experiments/stage1_20261025T075938_363125Z_2d910c/`.
This contains 64 training CSV rows, 17 deterministic evaluation CSV rows,
metadata/summary JSON, best/final policy weights, the reload-validated JSON
history and PNG/SVG learning curves. The graph was inspected visually.
Generated logs, test outputs and run artifacts are separate from source files.

## Exact local commands

From `C:\GPU_RL_Simulator`, restart any already-open old application instance.

```powershell
.\.venv\Scripts\python.exe .\launch_gui.py
```

Select **Stage 1: dynamic obstacles** in the Scenario selector. New GUI runs
automatically save their own unique experiment directory and display its path.
The default static scenario remains available for old policies.

```powershell
.\.venv\Scripts\python.exe .\train_ppo.py --config .\config\dynamic_obstacles.json --updates 64 --eval-interval 4 --eval-episodes 128 --balanced-evaluation --stop-on-target
```

This is the actual validation command used; a repeated invocation creates a new
directory. It starts from scratch. Optional `--output` must name a new directory.
Use `--load` only for a compatible smoke continuation, not fresh validation.

```powershell
.\.venv\Scripts\python.exe -m pytest -q --basetemp .\logs\pytest_stage1_local_review
```

Choose a fresh basetemp name for each independent run. pytest owns that directory.

## Limitations and gate before Stage 2

Motion is deterministic kinematics, not physical obstacle interaction. Evaluation
uses the configured map and initial motion phase; 128 episodes repeat the 16
reset pairs rather than representing independent unseen maps. One seed does not
establish generalization or repeatability. Stochastic training averages differ
from deterministic evaluation and remain separately labeled. A forced process
termination may interrupt final exports; completed CSV rows are already saved.

No new CPU/GPU speedup claim has been made. The original approximately 6.57x pilot
still applies only to the original environment-only workload with the selected
single-thread CPU baseline. PPO, GAE and prior GPU simulation work retain their
attribution; no new algorithm or global novelty claim is made.

Before Stage 2, obtain faculty review of the dynamic behavior and saved curves.
Keep the parity/export tests passing. A proposed stronger learning gate is >=80%
deterministic success sustained over three checkpoints for at least three
independent training seeds under a documented budget. The measured first run
has not met this gate; additional campaigns and Stage 2 require a separate task.

Stage 2 should first specify ordered/unordered destination semantics. Stage 3
should add multiple interacting robots in one world with robot/robot collision
and coordination tests. Neither feature starts automatically.
