> Current GUI/CLI defaults were subsequently corrected to varied, obstructed episode layouts. This document describes the earlier fixed presentation task; see [the correction and its actual learning results](varied_layouts.md).

# Stage 3 completion report

Stage 3 only is implemented. Prior uncommitted Stage 1/2 code, policies, experiments, archives and historical benchmark records were retained. No commit, dependency installation, Python/PyTorch/CUDA update, `.venv` change or system configuration change was made. The existing interpreter required sandbox escalation to access its installed runtime.

## Actual verification

- Initial preservation check: **312 passed, 1 skipped**, matching the Stage 2 suite.
- Expanded full suite: **348 passed, 1 skipped, 0 failed, 0 errors**, 110.57 seconds. The skip is Windows symlink creation being unavailable. PyTorch emits its existing warning that synchronization debug mode does not detect every possible synchronization.
- Full command: `.venv\Scripts\python.exe -X utf8 -m pytest -q --basetemp logs/pytest_stage3_final_20261027 --junitxml logs/stage3_test_results.xml`.
- Reports: `logs/stage3_pytest_final_20261027.txt`, `logs/stage3_test_results.xml`, `logs/stage3_test_result.json`.
- New coverage includes configuration/clearance, independent movement and unequal route lengths, endpoint-exchange swept collisions, stationary completed robots, collision/completion/time-limit precedence, shared timeout and masked phase reset, scalar/CPU/CUDA random-tape agreement, exact tensor metadata/device checks, CUDA sync-debug checks, inactive gradient masks, completion/timeout GAE, finite CPU/CUDA optimizer updates, layout/checkpoint rejection, per-robot evaluation accounting, GUI colors/progress snapshots, CSV-derived graph consistency and real spawned CUDA worker completion/Stop exports. Previous scenario tests continue passing.
- Saved-data checks all passed: `logs/stage3_saved_data_checks.json` verifies configuration, row counts, monotonic steps, finite metrics, outcome rates, checkpoint readability/layouts, team/destination metrics and world/robot transition bounds.
- The actual learned policy was replayed for the selected-world GUI image `logs/stage3_selected_world.png`. PNG/SVG learning curves were visually inspected. The offscreen preview script loads the existing Segoe UI font into its own process; it makes no system font changes.

## One bounded fresh CUDA learning validation

Exact executed command, from `C:\GPU_RL_Simulator`:

```powershell
.venv\Scripts\python.exe -X utf8 train_ppo.py --config config/two_robots.json --updates 64 --eval-interval 4 --eval-episodes 32 --balanced-evaluation --output experiments/stage3_cuda_validation_20261027_run1
```

No tuning campaign or scripted training actions were used. Seed 0, CUDA, 256 parallel worlds with two robots each, 64-step rollouts, 64 PPO updates, 4 epochs, 1024-sample minibatches, 128/128 shared tanh actor/critic. Full settings and geometry are in the run's `metadata.json` and `config/two_robots.json` (evaluation episodes were overridden to 32 by the command).

| Measurement | Baseline deterministic | Final deterministic |
| --- | --- | --- |
| Team success | 0/32 (0%) | 32/32 (100%) |
| R1 route completion | 0% | 100% |
| R2 route completion | 0% | 100% |
| Destinations reached per world | 0 | 4 (2 per robot) |
| Mean summed episode reward | -4.458272 | 17.218782 |
| Mean shared episode length | 5 | 15 |
| Robot-robot collisions | 0 | 0 |
| Obstacle/boundary collisions | 32 | 0 |
| Timeouts | 0 | 0 |

Final training counters: **1,048,576 world transitions**, **2,020,479 active robot transitions**, 62,097 ended worlds. Cumulative sampled-policy team success was **95.68095%**; each robot's cumulative completion was R1 **96.02557%**, R2 **96.28323%**. Cumulative mean destinations reached 3.869672, reward 16.320657, episode length 16.857030. Training recorded 20 pair-collision events, 2,081 obstacle/boundary events and 582 timeouts. One world had both collision causes, so cause counters must not be added as disjoint outcomes. The last training interval had 1,085 ended worlds and 100% team success. These training measurements remain distinct from deterministic evaluation.

There are 64 training CSV rows and 17 evaluation CSV rows, including the untrained baseline. The best saved policy was selected at update 36 / 589,824 world transitions; it was reloaded and reproduced its evaluation. Final evaluation also achieved 100%. The 80% threshold and sustained criterion were met. Validation reported 183.831 seconds for training/evaluation/checkpoint I/O excluding initial setup and GUI; this is not an environment-only throughput benchmark.

**Coverage limitation:** all 32 evaluation worlds repeat the same configured two-robot initial positions/routes and one obstacle reset phase. Their rates describe one introductory joint task, not 32 independent scenarios. This is one training seed with separated nominal paths; crossing routes, bottlenecks, held-out maps/phases, learned coordination and multi-seed robustness remain unvalidated. Swept interaction is tested independently but no advanced coordination claim is made. The Stage 2 100% result likewise repeats four configured starts and one obstacle reset phase. The historical pilot remains explicitly a single-thread CPU baseline and is not Stage 3 performance evidence.

## Architecture and transitions

See `stage3_two_robots.md` for the exact transition and reward ordering. Public team observations are `[N,2,44]`, actions/rewards/route indices `[N,2]`; world boundaries and counters are `[N]`. Immutable geometry uploads once; batched CPU/CUDA tensor math handles all worlds/robots, and the Python/NumPy scalar implementation is independent. One swept unordered pair prevents tunneling and double counting. Collision suppresses arrival and rolls back both robots. Intermediate arrivals continue; final robot completion deactivates it while retaining its physical circle; both routes must finish for team success; one clock covers the shared episode. Only ended worlds reset both robots and obstacle phases.

A shared policy owns per-robot rewards. The collector stores active-before-step masks; completed-robot rows contribute neither loss nor counted samples. Completion cuts its own GAE; shared termination cuts both; active timeouts bootstrap final observations and stop recurrence. Observations include own position/velocity/active goal/progress/padded route, normalized static/moving geometry and the other robot's relative position/velocity/completion status. New `navigation-team-v4-m4-r2-s6` layout tagging rejects Stage 1/2 or untagged checkpoints, including same-dimension mismatches. Existing PPO/GAE attribution is retained. Checkpoints remain weights-only, without exact optimizer/environment resume.

## Files created or extended for Stage 3

New implementation/configuration:

- `src/gpu_robot_platform/environments/team_env.py`
- `src/gpu_robot_platform/environments/team_reference.py`
- `src/gpu_robot_platform/rl/team_metrics.py`
- `config/two_robots.json`

Extended existing implementation:

- `application/presentation_config.py`; `config/codec.py`.
- `environments/specs.py`, `tensors.py`, `cpu_env.py`, `cuda_env.py`, `reference_env.py`.
- `rl/trainer.py`, `rollout.py`, `ppo.py`, `evaluation.py`, `cli.py`.
- `gui/main_window.py`, `map_canvas.py`.
- `storage/run_results.py`; `visualization/learning_curves.py`.
- `scripts/archive_results.py` now records Stage 3 counters/consistency and evidence without replacing old snapshots.

All abbreviated package paths above are under `src/gpu_robot_platform/`.

Tests/docs:

- Created `tests/environments/test_team.py`, `tests/rl/test_team_training.py`.
- Extended `tests/gui/test_presentation.py` and the real worker scenario matrix in `tests/application/test_dynamic_worker.py`.
- Created this report and `docs/stage3_two_robots.md`; extended `README.md` and `docs/architecture.md`.
- Stage 3 logs contain test, validation, saved-data check and preview artifacts and the local edit/replay helper scripts. Files already modified before Stage 3 remain uncommitted.

## Launch and saved locations

```powershell
.venv\Scripts\python.exe launch_gui.py
```

Select **Stage 3: two interacting robots**. The window keeps the separate compute worker, colors/labels both robots, distinguishes their routes/progress/completion and labels team success. To load this policy, select Stage 3 first, then Load `experiments/stage3_cuda_validation_20261027_run1/policy_best.pt`. Starting again creates a new run with a new optimizer.

Results: `C:\GPU_RL_Simulator\experiments\stage3_cuda_validation_20261027_run1\`, containing full metadata, `training.csv`, `evaluation.csv`, `summary.json`, `policy_best.pt`, `policy_final.pt`, validation JSON, `learning_curves.png` and `learning_curves.svg`.

Run log: `logs/stage3_cuda_validation_20261027.jsonl`; stderr log is empty. A new snapshot is created with `.venv\Scripts\python.exe scripts/archive_results.py` in `experiments/results_snapshot_<new timestamp>/`. Its `results.zip`, SHA-256 manifest, indices and parameter/check records preserve all historical run folders and policies. The exact new snapshot path is provided in the final task response. No older snapshot is overwritten. Work stops at Stage 3.
