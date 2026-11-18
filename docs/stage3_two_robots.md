> Current GUI/CLI defaults were subsequently corrected to varied, obstructed episode layouts. This document describes the earlier fixed presentation task; see [the correction and its actual learning results](varied_layouts.md).

# Stage 3: two interacting robots

Stage 3 adds `team`, alongside the existing static, moving-obstacle and ordered-route scenarios. N is the number of independent **worlds**; each Stage 3 world has exactly two robots with physical mutual collisions. Increasing N is not a multi-robot simulation.

## Configuration and layout

`config/two_robots.json` is the reproducible introductory configuration. The 6 x 6 world has robot radius 0.2, speed 1, timestep 0.25, goal radius 0.25 and a shared 80-step limit. R1 starts at (1,2), with route (2.5,2) -> (4.5,2). R2 starts at (5,4), with route (3.5,4) -> (1.5,4). A static circle at (3,3), radius 0.3, and a moving circle of radius 0.15 at (2,0.8), velocity (0.5,0), limits (2,0.8)..(4,0.8), remain collidable.

This deliberately easy layout separates the nominal paths. Robots can still leave them, interact and collide. It does not establish learned coordination in a crossing/bottleneck task. Configuration validates both fixed starts and independent routes against boundaries and static/full moving-corridor clearance; starts cannot overlap. Goal regions include conservative robot clearance, including between robots, to prevent overlapping final parking regions. This is local geometric validation, not a general connectivity proof. Routes may have different lengths within the configured capacity.

`CPUEnvironment` and `CUDAEnvironment` dispatch team configurations to `TeamEnvironment`, which batches every world and robot. `ReferenceEnvironment` dispatches to `TeamReferenceEnvironment`, using only Python/NumPy and the independent existing scalar obstacle math. There are no per-world Python loops or host tensor reads in the tensor transition/observation/reset functions. Immutable geometry/routes upload during construction. Dynamic obstacle state belongs to each world, shared by both robots; obstacle-kernel reuse expands the robot axis on device. Ordinary scenarios retain their previous implementations and layout IDs.

| Field | Shape |
| --- | --- |
| robot positions, last realized velocities | [N,2,2] |
| route indices, active masks, actions, rewards | [N,2] |
| observations | [N,2,D] |
| obstacles, velocities | [N,M,3], [N,M,2] |
| shared episode steps, returns, success/termination/truncation/reset masks | [N] |
| policy rollout | [T,N*2,D], with [T,N*2] validity and boundary masks |

States/observations/rewards are float32; actions/counters are int64; masks are bool. All simulation, policy, rollout, GAE and optimizer tensors stay on the selected CPU/CUDA device. Selected snapshots and aggregate reporting are explicit CPU transfer boundaries.

## Exact shared transition

1. Save the active-before-step mask and old active goals. Apply independent nine-direction actions. Inactive robots have zero motion regardless of action.
2. Advance each world's obstacle centers once, with the existing clamp-and-reverse-for-next-step motion model. Test swept relative robot/obstacle segments and boundary contact for both robots, including inactive robots.
3. Test the **one unordered robot pair**. Let relative start be p2-p1 and relative motion be d1-d2. Clamp t = dot(relative,relative_motion)/||relative_motion||^2 to [0,1], using t=0 for zero motion. A distance at t of at most 2*robot_radius is a collision. This catches exchanging endpoints; there are no self-pairs or duplicate pair events.
4. Any collision ends the whole world unsuccessfully and takes precedence over every arrival, final completion and time limit. Both robots retain their previous positions. Obstacle centers have advanced in the terminal observation.
5. Otherwise, each active robot whose endpoint is within goal radius advances exactly one ordered destination. Intermediate arrival does not end the world. Final arrival deactivates that robot: it stays stationary, remains collidable, and receives no later step costs, progress rewards or repeat bonuses.
6. Team success requires both routes complete and no collision. Increment the shared episode clock once. An otherwise continuing world at the whole-episode time limit truncates. Termination and truncation are disjoint.
7. Save final observations, world return/length and each robot's completion/destination counts. Automatically reset only ended worlds: both positions, velocities, routes, return, clock and obstacle phases. Continuing worlds retain all state. `reset_mask` takes [N] bool; all-false preserves all visible state.

Reward belongs to each active robot: 8*(old_distance-new_distance)/world_diagonal - 0.01, plus 0.5 for an intermediate arrival or 5 for its final arrival, minus 2 on a shared collision. Completed robots receive zero, even if another robot later collides. The world episode reward is the sum of both robots' rewards. Both distances use the **old** target, so changing goals creates no artificial progress reward. There is no extra team bonus and no timeout penalty.

Pair and obstacle/boundary event counters each count at most once per world transition. A world can have both kinds of contact on the same step; these cause-specific counters may overlap. Overall collision rate counts the world once.

## Observations, PPO and checkpoints

Layout ID is `navigation-team-v4-m{M}-r{K}-s{slot_size}`. With M=4, K=2, velocity-aware slots, D=44. Per observing robot, fields are:

1. Own position / (width,height), then active goal displacement / (width,height): 4.
2. M obstacle slots: relative center / world size, radius / min(world size), validity, velocity / robot speed: 6M. Invalid slots are zero. Static-only custom layouts may use 4-field slots.
3. Own completed-destination count / own route length and own route length / K: 2.
4. K ordered waypoint slots: relative displacement / world size and validity: 3K. Invalid slots are zero.
5. Own last realized velocity / speed (2), own active flag (1), other's relative position / world size (2), other's last realized velocity / speed (2), other's completed flag (1): 8.

The shared policy is the existing two-layer 128/128 tanh actor/critic, categorical nine-action head. No scripted navigation, demonstrations or successful action tapes enter production training or evaluation. Analytic action fixtures appear only in correctness tests.

The collector flattens worlds and robots into N*2 lanes for the policy rollout. Each sample records active-before-step validity. A robot's final-arrival sample is valid and terminal for its critic. Subsequent inactive samples are invalid. A shared collision/termination terminates both critic lanes. A shared timeout truncates each still-active robot, bootstrapping from its final observation, never the reset world. Intermediate arrivals bootstrap the new-goal observation and preserve GAE recurrence.

GAE retains the existing equations: delta = reward + gamma*(1-terminal)*V(final_observation) - V(observation); carry = delta + gamma*lambda*(1-(terminal|truncated))*next_carry. Completion, collision and timeout prevent carry crossing the corresponding boundary. Invalid entries are excluded from advantage normalization, policy loss, value loss and entropy; inputs are masked before exponentiation/squaring to avoid zero-times-infinity NaNs. Fixed-size masked batches avoid CUDA host reads/compaction; policy inference can evaluate inactive rows but they never contribute training samples or counted robot transitions.

Checkpoint format retains the existing weights-only contract and records the new layout ID/dimension. Stage 1/2 or untagged policies fail compatibility checks. Same-dimension wrong-layout policies also fail. This does not add exact optimizer/RNG/environment resume. PPO and GAE remain established methods: [PPO](https://arxiv.org/abs/1707.06347), [GAE](https://arxiv.org/abs/1506.02438); see `references.md`.

## GUI, results and commands

The existing window adds Stage 3 selection, world-count wording, two labeled/color-coded robots and their numbered routes/completion status, and team-success labeling. The spawned compute worker owns CUDA/PPO. Widgets render copied CPU snapshots on the GUI thread.

Every run creates a new directory; explicit existing output directories are rejected. Full configuration, seed, robots/world, N, starts/routes, static/moving geometry, reward/PPO parameters, layouts, architecture and policy origin are saved in metadata. Training cumulative, training interval and deterministic evaluation rows remain separate. CSV/JSON report team success, each route completion/destination count, episode reward/length, pair collisions, obstacle/boundary collisions and timeouts. PNG/SVG plots derive from CSV and retain visible isolated measurements and missing-data labels.

`steps`/`world_transitions` count N per batched training step. `robot_transitions` count only active-before-step robot samples, at most twice world transitions. They are not interchangeable throughput measures. Evaluation counts the first ended episode per world, including failures/timeouts; later autoreset episodes are ignored. The configured Stage 3 starts/routes and obstacle reset phase are fixed: 32 evaluation worlds repeat one identical initial joint state. A high success rate is not independent-case or held-out coordination evidence. No new performance comparison is claimed.

From `C:\GPU_RL_Simulator`, using the existing environment:

```powershell
.venv\Scripts\python.exe launch_gui.py
# Select "Stage 3: two interacting robots" before Start.
.venv\Scripts\python.exe train_ppo.py --config config/two_robots.json --updates 64 --eval-interval 4 --eval-episodes 32 --balanced-evaluation
.venv\Scripts\python.exe -m pytest -q --basetemp logs/pytest_stage3_NEW_UNIQUE_NAME
.venv\Scripts\python.exe scripts/archive_results.py
```

The headless command creates a unique `experiments/stage3_*` directory. To review the best saved policy in the GUI, choose Stage 3, then Load its `policy_best.pt` (Start creates a new run and optimizer). See `stage3_completion.md` for the actual bounded validation outcome and saved paths.

The previous Stage 2 100% deterministic result repeats **four configured starts and one obstacle reset phase**, not broad generalization. The historical pilot remains a **single-thread CPU baseline**, unrelated to Stage 3 throughput. No database, designer, communication system, packaging or later stage is included.
