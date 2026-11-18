> Current GUI/CLI defaults were subsequently corrected to varied, obstructed episode layouts. This document describes the earlier fixed presentation task; see [the correction and its actual learning results](varied_layouts.md).

# Stage 2: ordered destinations

One robot visits a configurable ordered route within one episode. Independent
parallel environments are not multiple interacting robots. Stage 3 is deferred.
Static and Stage 1 single-destination scenarios and their policies remain supported.

## Presentation configuration

`config/multiple_destinations.json` configures CUDA, seed 0, 256 environments,
64-step rollouts, 64 PPO updates (1,048,576 transitions), 4 PPO epochs,
1024-sample minibatches, learning rate 0.0003, entropy coefficient 0.002,
gamma 0.99 and GAE lambda 0.95. Evaluation uses 128 lanes, every 4 updates,
with a fresh-policy baseline and deterministic argmax actions. The existing
128/128 tanh actor/critic and categorical nine-action policy are unchanged.

The route is (3.0, 4.5) -> (4.8, 3.0) -> (3.0, 1.5), in a 6 by 6 world.
All four central starts and both moving obstacles from Stage 1 remain.
Two static circles remain at (1.5, 1.5) and (4.5, 4.5), radius 0.45.
Moving circles, radius 0.18, shuttle vertically at x=3.9 and x=2.1 with
speeds 0.6 and -0.45 and y limits [2,4]. Robot radius 0.25, stride 0.25,
and goal radius 0.25 are unchanged. A whole route has at most 96 steps.

Starts and waypoint centers are validated against boundary, static-obstacle,
and full moving-corridor clearance. Goal regions may not overlap, repeat,
or already contain a start. Consecutive straight segments clear the expanded
static circles; dynamic crossings require actual avoidance or timing.
Validation of arbitrary custom maps is local clearance, not a general path planner.
No demonstrations, scripted trajectories or successful actions enter PPO.

## Exact transition and reward semantics

1. Read the old active target and robot position.
2. Apply the selected movement and advance obstacle phase. Swept collision
   detection includes moving obstacles entering a stationary robot.
3. On collision retain the old robot position and terminate unsuccessfully.
   Collision takes precedence even if the retained position is inside a goal.
4. Otherwise, an endpoint within goal radius reaches the active destination.
   At most one destination advances per step; touching future goals out of order
   has no effect. Intermediate arrival preserves episode counters, return,
   obstacle phase, and continuing PPO/GAE recurrence.
5. Compute progress with BOTH distances relative to the OLD active target:
   `8 * (old_distance - new_distance) / world_diagonal - 0.01`.
   Add 0.5 once on each intermediate arrival, or 5 for final-route success.
   Subtract 2 on collision. Switching to a distant next target creates no reward jump.
6. Switch to the next target and expose the updated progress in the transition
   observation. Final ordered arrival alone sets success and termination.
7. If not terminated, reaching the episode limit truncates the whole route,
   including on an intermediate arrival. True termination wins over truncation.
8. Record ended episode statistics, then mask-reset only ended lanes: robot,
   target/index, moving obstacles and velocities, steps and running return.

`step_observations` are after target switching and before autoreset.
`next_observations` are after autoreset. The existing trainer values the former:
termination blocks bootstrap; truncation allows bootstrap but stops recurrence
across reset. Intermediate arrivals do neither. PPO and GAE equations are unchanged.

## Observation and policy compatibility

New layout: `navigation-route-v3-motion-m16-r4`, dimension 114.

| Range | Meaning |
| --- | --- |
| 0:2 | Robot x / width, y / height |
| 2:4 | Active target displacement / world dimensions |
| 4:100 | 16 obstacle slots: relative x/y, normalized radius, validity, vx/vy divided by robot speed |
| 100 | Completed ordered destinations / actual route length |
| 101 | Actual route length / padded destination capacity |
| 102:114 | Four ordered slots: relative destination x/y / world dimensions, validity |

Completed and future waypoints are both retained in the ordered slots so the
next leg is observable; progress identifies which are completed. Invalid slots
are exactly zero. The active target is clamped to the last waypoint in terminal
pre-reset observations with progress 1. After reset progress is 0.

Legacy static policies (68 inputs, including older untagged policies) still
work in matching static scenarios; Stage 1 motion policies (100 inputs) still
work in Stage 1. Neither can be loaded as Stage 2 policies. The new explicit
layout tag is required even for an equal-dimension unknown policy. Different
route lengths within the same configured capacity use the same observation
semantics; compatibility does not imply generalization to a different route.
Changing scenarios clears retained GUI policy weights.

Route geometry uploads once at construction. Route indices, gathers, masks,
observations, rewards, rollout, GAE and PPO remain on the selected device.
Simulation step/reset/observation functions have no per-environment Python
loops, CPU reads/transfers, or explicit synchronization. GAE's loop is over
time, not environments. Selected preview snapshots and reporting metrics are
explicit throttled transfer boundaries outside simulation calculations.

## GUI and results

Launch from PowerShell in C:\GPU_RL_Simulator:

```powershell
& .\.venv\Scripts\python.exe .\launch_gui.py
```

Choose **Stage 2: ordered destinations**, then Start Training. Numbered goals
show completed (muted), active (green), and remaining (purple) destinations.
The selected-environment label reports Destination 2 of 3, for example.
Complete-route success is the cumulative completed-episode training metric;
deterministic evaluation is recorded separately. Widgets remain on the GUI
thread; the existing spawned compute process owns CUDA.

Run bounded fresh headless training/evaluation:

```powershell
& .\.venv\Scripts\python.exe .\train_ppo.py --config .\config\multiple_destinations.json --balanced-evaluation
```

No --load is allowed for validation. Each command creates a unique
`experiments/stage2_<UTC>_<id>/` with metadata, full configuration/route/PPO
parameters, policy architecture, training.csv, evaluation.csv, summary.json,
policy_best.pt, policy_final.pt, best-policy validation JSON, learning_curves.png
and learning_curves.svg. Do not reuse an existing --output directory.
Exit 2 means the measured learning target was missed; exit 1 is a runtime error.
The threshold is a reporting target, not a guaranteed result.

Training CSV separates cumulative and interval measurements. Success counts
only complete ordered routes, including in best-policy selection. Average
destinations reached includes all completed episodes, even failed/time-limited
ones; completion fraction divides it by route length. A 2/3 fraction is NOT
complete-route success. Collision and timeout rates remain separate. Empty
episode averages stay blank, and zero success remains a real zero.
Graphs show reward, route success, length and destinations reached, versus both
transitions and elapsed time, with visible single-point markers. Tests write
results under pytest temporary directories, not research experiment folders.

Balanced evaluation repeats configured start positions with one shared ordered
route and fixed obstacle reset phase; `map.target_pool` is ignored in route mode.
It is not held-out map/phase testing.
Seeds do not guarantee bit-identical training across devices/software.
Checkpoints save policy weights and layout, not exact optimizer/RNG/environment
resume. See the accompanying completion report for actual measurements.

Run the full suite with a fresh local temporary directory:

```powershell
$runStamp = Get-Date -Format 'yyyyMMdd_HHmmss_ffff'
& .\.venv\Scripts\python.exe -m pytest -q --basetemp ".\logs\pytest_stage2_$runStamp"
```

Create a new archive without overwriting earlier snapshots:

```powershell
& .\.venv\Scripts\python.exe .\scripts\archive_results.py
```

The historical approximately 6.57x pilot remains an environment-only result
against a selected single-thread CPU baseline. It is not a Stage 2 or PPO
speedup claim. PPO, GAE and GPU-resident simulation are established methods;
see [research attribution](references.md). This stage adds ordered-route
simulation, device-local route state, correctness checks and recorded outcomes
within this prototype. It does not claim algorithmic novelty.
