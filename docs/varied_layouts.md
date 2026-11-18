> Subsequent learning/frame changes achieved 93.75% validation success and added continuous policy playback. The 6.25% run below is retained as the earlier result; see [the current learning and playback report](learning_and_playback.md).

# Varied, obstructed scenarios correction

The previous presentation layouts made avoidance too easy: static circles could sit away from routes, Stage 3 robots used separated lanes, and route/team resets restored the same geometry and starts. The previously recorded 100% score described that limited task. Those historical measurements and policies are retained; they do not qualify the corrected defaults.

## Current behavior

GUI and CLI defaults for **static, Stage 1 moving obstacles, Stage 2 ordered destinations and Stage 3 interacting robots** now use 64 explicit validated episode layouts per scenario. Starts and goals receive independent position jitter; static obstacle centers/radii vary; moving obstacle phase, direction and speed vary; layouts rotate and reflect. This is a finite layout bank, not unlimited procedural worlds.

Every generated layout blocks the straight segment from each robot's start to its first destination with an expanded static circle. A setup-only grid connectivity check with clearance margins verifies a detour, conservatively treating each moving circle's whole corridor as occupied. The tests also check Stage 3 routes with the other robot's final parking region occupied. The grid check never supplies paths, actions, demonstrations or rewards to PPO.

A real episode reset samples a different layout ID for that world. Both robot starts, independent ordered routes, target positions, static/moving geometry, motion bounds and initial phases update together. Continuing worlds retain all state. An all-false reset mask preserves visible state. Explicit `reset(seed)` restarts the reproducible sequence; automatic unseeded resets exclude the immediately previous layout. CPU and CUDA RNG sequences need not match; correctness comparisons force the same layout ID.

The entire layout bank uploads once. Reset selection, gathers, masked updates, observations and simulation stay on the selected device. Per-world route tensors replace the old shared route geometry only when a layout bank is configured. Existing fixed configurations and historical benchmark fixtures remain supported. Static/moving collision, route completion, inactive-robot physics, team boundaries and PPO/GAE masks retain their established semantics and attribution.

The GUI consumes actual selected-world starts, routes and obstacle geometry. It shows the layout ID and episode-origin markers. Stage 3 dashed lines show destination order; solid lines show sampled movement. Previously the canvas could draw configuration-time waypoints/static obstacles even when live geometry changed. It now uses snapshot geometry for both. Padded waypoint slots are omitted.

## Training and evaluation

Layout IDs **0..47** are training layouts; IDs **48..63** are separate validation layouts. Balanced evaluation requires a multiple of 16 worlds and records both the unique count and IDs. Automatic resets during evaluation remain in the validation partition, and only the first episode per world counts. These layouts are used for checkpoint selection, so this is a validation set, not an untouched final test set. Full layout definitions are serialized in configuration metadata; newer runs also record the sampling rules explicitly.

The observation layout/dimension is unchanged: it already contains relative geometry, active goals and route information. Old policy files can remain structurally compatible while failing the harder task. **Restart the GUI, choose a scenario, press Reset, then train.** The old easy-layout policy is not a demonstrated solution to these defaults.

One bounded fresh CUDA run was executed:

```powershell
.venv\Scripts\python.exe -X utf8 train_ppo.py --config config/two_robots.json --updates 64 --eval-interval 8 --eval-episodes 32 --balanced-evaluation --output experiments/varied_layouts_cuda_20261027_run1
```

Seed 0, 256 two-robot worlds, 64-step rollouts, 64 updates: **1,048,576 world transitions**, **2,000,172 active robot samples**. Final deterministic validation achieved **2/32 team successes (6.25%)**, equivalent to **one successful layout out of 16**, each repeated twice. Both robots' route completion rates were 6.25%. Mean episode reward was -0.556038; mean length 8.375 steps. Validation recorded 2 robot-pair collision worlds, 28 obstacle/boundary collision worlds and no timeouts. Baseline team success was 0%. The best checkpoint was update 64 and reproduced its measured result after reload.

The 80% target was **missed**. Cumulative training team success was 10.24575%, and the last sampled training interval reached 31.92948%; these are distinct from deterministic validation. This change fixes scenario validity/variety and exposes the learning challenge. It does not claim a robust avoidance or coordination policy, multi-seed robustness, or unlimited-layout generalization. No further tuning campaign was run.

Results: `experiments/varied_layouts_cuda_20261027_run1/`, including full configuration, training/evaluation CSVs, JSON summaries, best/final policies, validation history and PNG/SVG learning curves. The process reports the missed target as an unsuccessful learning validation rather than inventing success.

## Verification and review

- Complete final suite: **377 passed, 1 skipped, 0 failed** in 61.83 seconds, using the existing `.venv`. The skip remains unavailable Windows symlink creation. The existing PyTorch synchronization-debug warning remains qualified.
- Command: `.venv\Scripts\python.exe -X utf8 -m pytest -q --basetemp logs/pytest_varied_complete_20261027 --junitxml logs/varied_complete_test_results.xml`.
- Test evidence: `logs/varied_pytest_complete_20261027.txt`, `logs/varied_complete_test_results.xml`, `logs/varied_test_result.json`.
- New tests cover all-stage variation/obstruction/connectivity, changing masked resets, repeatable seeds, scalar/CPU/CUDA agreement, actual observations/snapshots, naive straight-line collision, held-out partition reporting, finite CUDA optimizer updates, parked-robot clearance, padded route slots and GUI snapshot consistency.
- Rendered actual reset snapshots were inspected: `logs/varied_static_layouts.png`, `varied_dynamic_layouts.png`, `varied_route_layouts.png`, `varied_team_layouts.png`.
- `git diff --check` passed. No commit, installation or Python/PyTorch/CUDA/.venv/system configuration change was made. Existing experiment folders, historical policy files and snapshots remain intact.

New implementation: `environments/scenario_layouts.py`, `environments/layout_bank.py`. Integration extends configuration codecs/contracts, scalar and tensor environments, per-world observations/routes, preview payloads/canvas, evaluation partitions/metrics, CLI defaults and results metadata. New tests are in `tests/environments/test_varied_layouts.py`; GUI/regression fixtures were extended. Explicit `presentation_config(..., randomized=False)` retains historical analytic fixtures. Benchmark defaults and pilot configurations are unchanged.

Updated run configurations: `config/learning_validation.json` and `config/navigation_varied.json` (static), `config/dynamic_obstacles.json`, `config/multiple_destinations.json`, `config/two_robots.json`.

```powershell
.venv\Scripts\python.exe launch_gui.py
# Fresh unique output directory is generated automatically:
.venv\Scripts\python.exe train_ppo.py --config config/two_robots.json --updates 64 --eval-interval 8 --eval-episodes 32 --balanced-evaluation
```

The archival utility creates another new `experiments/results_snapshot_<timestamp>/` with the corrected code/configuration, results and evidence. Older snapshots are not overwritten. The final response identifies its exact location.
