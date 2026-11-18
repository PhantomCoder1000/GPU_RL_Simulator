# Stage 2 completion report

Implemented ordered multiple destinations only, keeping one robot per environment.
Stage 3 and further application expansion have not started. No commit was made.
The existing Python 3.11 environment, PyTorch, CUDA and system settings were
not reinstalled or changed. Existing uncommitted work remains in place.

## Measured CUDA learning outcome

Fresh seed-0 run:
`C:\GPU_RL_Simulator\experiments\stage2_20261025T093804_518377Z_2f6e70`

| Measurement | Untrained deterministic baseline | Best/final deterministic policy |
| --- | ---: | ---: |
| Complete-route success | 0/128 (0%) | 128/128 (100%) |
| Average destinations reached | 0 / 3 | 3 / 3 |
| Destination completion fraction | 0 | 1 |
| Episode reward | -1.288567 | 11.205030 |
| Episode length | 62.5 steps | 42.25 steps |
| Collision rate | 50% | 0% |
| Timeout rate | 50% | 0% |

64 updates, 1,048,576 environment transitions, 4,096 optimizer steps.
Validation elapsed time: **86.55 seconds**, excluding initial setup, GUI and final
plot generation; includes training, periodic evaluation, checkpoint I/O and
reloading/re-evaluating the best checkpoint. This is not an environment benchmark.
The saved best policy reproduced its evaluation. Three consecutive evaluation
threshold checks were met; the full configured budget was run.

Evaluation is deterministic, balanced across four configured starts, with one
shared route and fixed obstacle reset phase. The 128 lanes repeat those four
initial conditions; they are not 128 distinct maps or independent training seeds.
This demonstrates learning on the presentation task, not held-out generalization
or guaranteed convergence on subsequent runs. No hyperparameter campaign ran.

Training metrics are separate: cumulative success over the entire learning run
was 39.229%, average reward 4.693 and destinations reached 1.818. The last training
interval had 98.477% success, reward 10.951 and 2.972 destinations reached.
The GUI displays cumulative training statistics, so its number can be lower than
the deterministic final-policy evaluation after learning.

## Semantics and architecture

The route is (3.0,4.5) -> (4.8,3.0) -> (3.0,1.5). Stage 1's two moving and two
static obstacles remain collidable. Config validation checks start/goal clearance
against static geometry and entire movement corridors, goal overlap/duplicates,
initial completion and observation capacity.

At most one ordered arrival occurs per tick. Intermediate arrival advances the
device-local route index without termination/reset. It preserves obstacle phase,
episode statistics and GAE recurrence. Collision wins over arrival; final ordered
arrival alone succeeds. The 96-step limit applies to the whole route, with true
termination taking precedence over truncation. Masked autoreset resets only ended
lanes, including their route progress and obstacle phase.

Progress shaping uses both distances relative to the pre-action target, then
the target switches. Intermediate bonus 0.5 is awarded once; final bonus 5 and
collision penalty 2 retain genuine outcomes. Progress weight 8, step cost 0.01,
robot/goal geometry and nine actions are documented in the Stage 2 specification.

New observation layout `navigation-route-v3-motion-m16-r4`, 114 inputs, appends
normalized completed fraction, route length/capacity, and four padded ordered
waypoint displacement/validity slots to Stage 1's motion-aware observations.
Completed and future goals stay visible. Intermediate transition observations
already include the next target; existing PPO/GAE bootstrap rules handle them
without changing PPO or GAE equations. Policies need the new explicit layout;
legacy static and Stage 1 policies still work only in their matching scenarios.

There are no individual-environment Python loops, host tensor reads, CPU/GPU
state transfers or explicit synchronizations in CUDA simulation step/reset/
observation calculations. Route geometry uploads once at construction. The
existing spawned CUDA worker and main-thread-only Qt widgets are preserved.
The minimal GUI adds a selectable route scenario, waypoint states and progress,
and a complete-route success caption.

## Tests and verification

Final full suite: **312 passed, 1 skipped, 0 failed**, 69.31 seconds in pytest's
terminal report. The XML suite timing is 69.28 seconds. One existing skip is
Windows symlink creation; one warning describes PyTorch's prototype CUDA
synchronization debug mode. No failures were suppressed.

28 additional cases cover configuration/JSON/clearance, configurable 2/3/4-goal
routes, ordering, intermediate/final events, reward continuity/duplicate bonuses,
collision precedence, whole-route timeouts, masked resets, independent lanes,
normalized observation padding, scalar/CPU and real CPU/CUDA parity, CUDA device
residency/no detected sync, continuing/truncated GAE with newly active targets,
checkpoint compatibility, deterministic first-episode evaluation, GUI progress,
spawned worker finish/stop and saved CSV/graph agreement. Legacy tests also pass.

The PNG/SVG learning graphs were generated from the 64 training and 17 evaluation
rows and visually inspected. They show cumulative training, interval training and
deterministic evaluation separately. Single-point/missing-data behavior remains
tested. The offscreen Qt fixture renders correctly with an existing bundled font
loaded only into that preview process because this headless Qt session exposes
no system fonts; native Windows font/display interaction still needs local use.
The application stylesheet and Windows font configuration were not changed.

Protected SHA-256 audit: all 90 pre-existing result/model/benchmark/core-PPO/
configuration/interpreter-marker files match their pre-stage hashes. Existing
snapshots are untouched. New tests store exports under pytest's local temporary
directory rather than adding research experiment folders. `git diff --check`
passes (Git may print existing LF/CRLF conversion notices); git status was inspected.

Commands used for final verification, from C:\GPU_RL_Simulator:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q --basetemp logs/pytest_stage2_final --junitxml logs/stage2_tests_final.xml
git diff --check
git status --short
```

## Exact local commands

```powershell
Set-Location C:\GPU_RL_Simulator
& .\.venv\Scripts\python.exe .\launch_gui.py
```

Select **Stage 2: ordered destinations**, then Start Training. To inspect the
measured policy instead, select Stage 2 and Load Policy from the run's
`policy_best.pt`. Starting again with loaded weights creates a new continuation
run with a fresh optimizer; the headless command below always trains from scratch.

```powershell
Set-Location C:\GPU_RL_Simulator
& .\.venv\Scripts\python.exe .\train_ppo.py --config .\config\multiple_destinations.json --balanced-evaluation
```

Every invocation creates a new run directory. Exit 0 indicates the measured
validation target/improvement passed, exit 2 records a missed learning target,
and exit 1 indicates a runtime error. Results are retained in every case.
This measured run took about 1.5 minutes after setup; runtime and convergence vary.

```powershell
& .\.venv\Scripts\python.exe .\scripts\archive_results.py
```

A new `C:\GPU_RL_Simulator\experiments\results_snapshot_<UTC>` snapshot is created
after this report with a ZIP, CSV indexes, complete parameters/checks, source
snapshot, manifest and hashes. Its exact directory is reported in the completion
message. Earlier snapshots and historical measurements are preserved.

## Files created for this stage

- C:\GPU_RL_Simulator\config\multiple_destinations.json
- C:\GPU_RL_Simulator\docs\stage2_multiple_destinations.md
- C:\GPU_RL_Simulator\docs\stage2_completion.md
- C:\GPU_RL_Simulator\tests\environments\test_routes.py
- C:\GPU_RL_Simulator\tests\rl\test_route_training.py

## Files modified during this stage

Some of these files were already modified or untracked before Stage 2; their
existing content was extended rather than replaced.

- C:\GPU_RL_Simulator\README.md
- C:\GPU_RL_Simulator\docs\architecture.md
- C:\GPU_RL_Simulator\docs\results_storage.md
- C:\GPU_RL_Simulator\scripts\archive_results.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\application\presentation_config.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\config\codec.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\environments\api.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\environments\reference_env.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\environments\specs.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\environments\tensor_env.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\environments\tensor_kernels.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\environments\tensor_state.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\environments\tensors.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\gui\main_window.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\gui\map_canvas.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\rl\cli.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\rl\evaluation.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\rl\trainer.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\storage\run_results.py
- C:\GPU_RL_Simulator\src\gpu_robot_platform\visualization\learning_curves.py
- C:\GPU_RL_Simulator\tests\application\test_dynamic_worker.py
- C:\GPU_RL_Simulator\tests\environments\test_hot_path_structure.py
- C:\GPU_RL_Simulator\tests\environments\test_simulation.py
- C:\GPU_RL_Simulator\tests\gui\test_presentation.py
- C:\GPU_RL_Simulator\tests\storage\test_run_results.py
- C:\GPU_RL_Simulator\tests\visualization\test_learning_curves.py

Generated research artifacts in the run directory: metadata.json, training.csv,
evaluation.csv, summary.json, policy_best.pt, policy_best.pt.validation.json,
policy_final.pt, learning_curves.png and learning_curves.svg.
Generated evidence under C:\GPU_RL_Simulator\logs includes protected-file hashes,
CUDA JSONL output, pytest XML reports, latest_test_result.json, GUI fixture preview,
and the saved-result consistency audit. Pytest scratch folders are not research runs.

## Limits and stopping point

One shared fixed route, one robot per lane, simple circular geometry and one seed
were tested for learning. There is no arbitrary-map reachability proof, held-out
phase/map campaign or multi-seed robustness claim. GPU transient allocations still
occur with eager PyTorch operations. Only selected display state and reporting
metrics cross to CPU outside simulation calculations. Checkpoints do not provide
exact optimizer/RNG/environment resume. No new speedup claim is made: the
historical pilot remains explicitly against a selected single-thread CPU baseline.
PPO/GAE attribution is retained. No database, designer, packaging or Stage 3 work
has been added. The appropriate next task, only when requested, is a separately
scoped Stage 3 design for multiple interacting robots and their evaluation.
