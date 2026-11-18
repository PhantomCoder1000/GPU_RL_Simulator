# Learning improvement and continuous policy playback

Both requested changes are implemented. Restart the GUI to load the updated worker/code, select **Stage 3: two interacting robots**, and use **Load Policy** with:

`experiments/learning_playback_quadrant_20261027_run1/policy_best_format2.pt`

Playback starts automatically after Load and after a training run exhausts its budget. **Stop Playback** pauses the inference session. **Reset** stops it and discards the retained policy/statistics; **Start Training** begins another run with a fresh optimizer and the retained weights, if any. Existing experiment folders, older models and archives remain intact. No commit or Python/PyTorch/CUDA/.venv/system configuration change was made.

## Actual final learning result

The final fresh policy achieved **30/32 deterministic team successes (93.75%)**, representing **15 successful layouts out of 16**, with each validation layout repeated twice. Both robots' route-completion rates were 93.75%. This improved over the earlier varied-layout result of 6.25%.

| Final deterministic validation | Actual value |
| --- | --- |
| Team success | 93.75% (30/32) |
| Each robot's route completion | 93.75% |
| Destinations per world | 3.75 out of 4 |
| Mean summed episode reward | 19.172874 |
| Mean shared episode length | 32.125 steps |
| Robot-robot collision worlds | 0 |
| Obstacle/boundary collision worlds | 2 |
| Timeouts | 0 |

Training used seed 0, 256 worlds, two robots/world, 64-step rollouts, four PPO epochs, 1024-sample minibatches, learning rate 0.0003 and entropy coefficient 0.01. The ceiling was 512 updates, with deterministic evaluation every 16 updates and a stop after three consecutive evaluations at or above 80%. The final run stopped at **80 updates / 1,310,720 world transitions**. Best and final validation both achieved 93.75%; the saved best model and the portable format-2 copy were independently reloaded and reproduced that result.

Cumulative sampled training team success was 34.26737%; the final training interval was 97.91667%. These have different meanings from deterministic validation and are now labeled separately in the GUI. The cumulative average includes the initial failed learning episodes; it is not the final policy's success estimate.

Training layouts remain IDs 0..47 and validation layouts 48..63. Actual starts, routes, obstacle geometry, collision rules and success criteria are the same varied task as before. The validation set is used for checkpoint selection; this is not an untouched final test set. The result is one seed on 16 finite validation layouts, with one layout still failing. It does not establish 100% robustness or broad multi-seed generalization.

## Why learning changed

The old 64-update default was too short for the obstructed layout distribution. Current varied-scenario defaults have a 512-update ceiling and entropy coefficient 0.01 (previously 0.002), retaining exploration longer. GUI settings expose the budget; the headless stop-on-target option can finish earlier.

The actor/critic now normalizes vector observations in square varied worlds toward the active goal. The team policy uses **quarter-turn rotations (C4)** while preserving left/right geometry for passing decisions. Single-robot policies can additionally reflect the frame (**D4**). Own position transforms about the world center; goal, obstacle, route and other-robot displacements and velocities transform as vectors; scalar masks/progress fields are unchanged. Action logits map back to world directions with an exact inverse permutation. PPO still learns every action. There are no demonstrated or scripted navigation actions, and no paths from the layout connectivity checker enter learning.

The existing shared 128/128 tanh actor/critic, categorical nine-action head, GAE equations, completion/inactive masks and episode semantics are retained. PPO/GAE attribution remains in the code and `references.md`. Exact rotation/reflection, scalar-field preservation, inverse-action, gradient and checkpoint tests verify the new input/output normalization.

Three bounded engineering runs are retained, including the less successful ones:

| Saved run | Model / budget | Best validation |
| --- | --- | --- |
| `learning_playback_cuda_20261027_run1` | Original observation frame; 512 updates | 12.5% |
| `learning_playback_canonical_20261027_run1` | Full D4 frame in the team; 512 updates | 56.25% |
| `learning_playback_quadrant_20261027_run1` | Final C4 team frame; stopped at 80 of 512 allowed updates | 93.75% |

These are implementation/diagnostic iterations, not an isolated hyperparameter study or a formal speed comparison. Earlier failures are preserved rather than omitted.

## Continuous playback and UI semantics

`PolicyPlayback` owns a separate environment and only performs deterministic inference. There is no rollout buffer, optimizer or weight update. The worker schedules eight simulation ticks per second. Real terminal observations are shown for eight extra frames before the next episode; success, collision and timeout remain distinguishable. Both completed robots remain visible above destination graphics. Selected-world origins, routes and obstacle phases stay associated with the terminal layout even though the environment has already automatically reset internally.

Training counters, CSV/JSON records, graphs and saved policies are frozen during playback. The real spawned-worker test hashes the saved artifacts before/after replay and checks that they remain unchanged. World selection, Stop, Load, Reset and shutdown are tested across the worker process boundary. Qt widgets continue updating only in the GUI thread.

Natural training completion saves the final policy/results first, then replays the best saved policy and retains it for Save or later training. Manual Stop honors the request to stop instead of starting playback. Loading a policy starts playback directly. A loaded-policy session says training is idle; a naturally completed GUI training session says the budget completed. Neither status claims every route was solved. The metric card explicitly says cumulative training success; a separate label reports current/best deterministic validation and layout coverage.

## Checkpoints and artifacts

Coordinate-aware policies now use **checkpoint format 2**, so older raw-observation loaders reject them rather than silently interpreting the weights in the wrong frame. The checkpoint stores `coordinate_spec`; missing/unknown specifications are rejected. The current loader also supports earlier raw format-1 models and the explicitly tagged development checkpoints produced during these retained runs. Their saved specifications are honored; weights are not silently reinterpreted. The delivered `policy_best_format2.pt` is an additional portable copy; original measured files were not overwritten. Checkpoints remain weights-only, without optimizer/RNG/environment resume guarantees.

Final run: `C:\GPU_RL_Simulator\experiments\learning_playback_quadrant_20261027_run1\`. It contains full configuration, metadata, training/evaluation CSVs, summaries, best/final policies, validation history, the portable policy and its reloaded validation record, and PNG/SVG graphs. Actual learned-policy replay screenshots and the fixed-counter trace are `logs/playback_live_progress.png`, `logs/playback_live_success.png`, and `logs/playback_replay_trace.json`.

Commands from the project root:

```powershell
.venv\Scripts\python.exe launch_gui.py
# Select Stage 3, then Load Policy -> policy_best_format2.pt above.

# Fresh training, automatically selecting a new output directory:
.venv\Scripts\python.exe train_ppo.py --config config/two_robots.json --updates 512 --eval-interval 16 --eval-episodes 32 --balanced-evaluation --stop-on-target
```

The exact executed training command additionally specified `--output experiments/learning_playback_quadrant_20261027_run1`; existing output directories are rejected.

## Verification and files

Final complete suite: **406 passed, 1 skipped, 0 failed** in 160.93 seconds, using the existing `.venv`. The skip is unavailable Windows symlink creation; the existing PyTorch synchronization-debug warning remains qualified. Command:

```powershell
.venv\Scripts\python.exe -X utf8 -m pytest -q --basetemp logs/pytest_playback_complete_20261027 --junitxml logs/playback_complete_test_results.xml
```

Reports: `logs/playback_pytest_complete_20261027.txt`, `logs/playback_complete_test_results.xml`, `logs/playback_test_result.json`. The GUI success-frame and scientific learning graphs were visually reviewed. `git diff --check` passed.

New source: `application/playback.py`, `application/snapshots.py`, `rl/coordinates.py` under `src/gpu_robot_platform/`. Extended: worker lifecycle, GUI controller/window/canvas, actor/critic, trainer/checkpoint/CLI, presentation defaults, result metadata, configuration JSONs and archival evidence capture. New tests: `tests/application/test_playback.py`, `test_playback_worker.py`, `tests/rl/test_coordinates.py`; GUI/default tests were extended. No later stage, database, designer, packaging or communication system was added.

The existing archival utility creates a new timestamped results snapshot including all three runs, final code/configuration, tests and evidence, with SHA-256/integrity verification. Older snapshots are preserved. Its exact new location is in the final task response.
