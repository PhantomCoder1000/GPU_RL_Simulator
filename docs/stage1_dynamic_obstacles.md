> Current GUI/CLI defaults were subsequently corrected to varied, obstructed episode layouts. This document describes the earlier fixed presentation task; see [the correction and its actual learning results](varied_layouts.md).

# Stage 1: dynamic obstacles and saved research results

This implements the first faculty-requested stage only. Each parallel environment
still contains one robot pursuing one target per episode. The existing target
pool chooses that target at reset; it is not a multiple-destination task.
Sequential/multiple destinations and interacting robots remain future stages.

## Motion and collision semantics

`MovingCircleObstacle` specifies center, radius, signed velocity, and lower/upper
center limits. Exactly one velocity component is nonzero. The limits define an
axis-aligned horizontal or vertical corridor inside the world.

During a tick, the obstacle moves on a straight segment from its current center
to `clamp(center + velocity * timestep, lower, upper)`. At a reached limit, its
velocity reverses for the next tick. Unused travel is discarded; there is no
within-tick bounce. This is an explicit kinematic model, not rigid-body physics.
There are no obstacle/obstacle interactions. Existing static circles remain fixed.

Robot and obstacle displacement occur over the same tick. Collision minimizes
the separation of their relative-motion segment over the closed interval [0,1],
using the sum of their radii. This detects a moving circle passing through a
waiting robot and moving bodies exchanging endpoints. Boundary/obstacle contact
is collision. Collision overrides target success, and termination overrides
time-limit truncation. The robot keeps its last valid position on a colliding
transition. Success still requires reaching the unchanged goal radius 0.25.

Reset pools must stay clear of the whole obstacle corridor. On episode completion,
only ended lanes reset robot/target/counters AND obstacle positions/velocities to
their configured initial phase. Other lanes continue independently. An all-false
reset mask preserves visible motion state. Reset RNG behavior is otherwise the
existing contract. Arbitrary map connectivity is not guaranteed by validation.

## CUDA ownership and observations

Static mode retains shared geometry `[M,3]` and the original observation dimension
`4 + 4*M` (68 for 16 padded slots), identified as `navigation-static-v1`.

Moving maps own geometry `[N,M,3]` and signed velocities `[N,M,2]`. Initial geometry,
initial velocities and motion limits upload once at construction. Movement,
relative swept collisions, observations, rewards and masked resets execute as
batched PyTorch operations on the selected device. Neither the step helpers nor
masked resets use individual-environment Python loops or explicit host reads.
Eager tensor expressions still create temporary intermediates.

Motion observations use layout `navigation-motion-v2`, dimension `4 + 6*M`
(100 for 16 slots). The first four values are unchanged robot position and target
displacement. Each obstacle slot contains:

1. Relative x divided by world width.
2. Relative y divided by world height.
3. Radius divided by the minimum world dimension.
4. Valid-slot indicator.
5. Signed x velocity divided by robot speed.
6. Signed y velocity divided by robot speed.

Static obstacle velocities and all invalid slots are zero. Velocity normalization
does not imply every configurable speed lies in [-1,1]. Motion bounds are fixed
scenario configuration, not additional policy inputs. The default map has two
static circles and two moving circles; its reset pools and reward weights match
the preceding presentation task. The scalar oracle implements motion/collision
separately, without importing the tensor backend.

Checkpoint format 1 gains an optional observation-layout tag. Existing untagged
static checkpoints still load in static mode. New policies record their layout;
dimension mismatches, unknown motion layouts and incompatible tags fail clearly.
Selecting a different GUI scenario resets retained weights. Checkpoints are policy
weights, not complete optimizer/environment/RNG resumes.

## Running and reading results

From `C:\GPU_RL_Simulator`, using the existing environment:

```powershell
.\.venv\Scripts\python.exe .\launch_gui.py
```

Select **Stage 1: dynamic obstacles**, choose the parallel environment count and
click Start Training. Orange circles show the selected lane's current moving
obstacles. Grey circles are static. The existing process boundary and throttled
selected preview remain; the GUI never performs training or graph export.

Fresh headless training and deterministic evaluation:

```powershell
.\.venv\Scripts\python.exe .\train_ppo.py --config .\config\dynamic_obstacles.json --updates 64 --eval-interval 4 --eval-episodes 128 --balanced-evaluation --stop-on-target
```

A two-update functional smoke run (not a convergence test):

```powershell
.\.venv\Scripts\python.exe .\train_ppo.py --scenario dynamic --num-envs 16 --rollout-length 8 --epochs 1 --updates 2 --eval-episodes 16
```

Each command creates a unique `experiments/stage1_<UTC>_<suffix>/` directory.
Optional `--output` names a new directory; an existing directory is rejected.
Validation starts fresh and refuses `--load`. Smoke continuation permits `--load`
when the policy layout matches, and metadata records `fresh_policy: false`.
The same recorder serves normal GUI runs, including cooperative Stop.

| File | Meaning |
| --- | --- |
| `metadata.json` | Full configuration, seed, obstacle settings, layout, device/software, origin and metric definitions |
| `training.csv` | Every completed PPO update, cumulative and interval completed-episode metrics, losses, steps and elapsed time |
| `evaluation.csv` | Deterministic first-episode evaluation, raw success counts, reward, episode length, collision and timeout rates |
| `policy_final.pt` | Retained final policy, including stopped-run weights |
| `policy_best.pt` | Best evaluated policy (GUI and validation runs) |
| `policy_best.pt.validation.json` | Headless validation baseline, history, best-policy reload check and criterion outcome |
| `summary.json` | Terminal status, last measured metrics, validation outcome, saved outputs and any errors |
| `learning_curves.png`, `.svg` | Reward, success and episode length versus transitions and elapsed time |

Rates in CSV are fractions, while success graphs use percent. Unprefixed training
averages are cumulative; `interval_*` fields summarize completed episodes since
the preceding completed update. Empty averages mean no completed episodes, not
zero performance. Evaluation uses a separate environment/reset RNG and cannot
change training state. It covers the same map and initial motion phase; 128 lanes
repeat the 16 configured start/target pairs eight times, not 128 unique scenarios.

Sparse-run plots show markers for individual measurements. If there is only one
point, the graph says there is no trend yet. If an update has no completed episode,
its missing averages stay missing; the exporter does not replace them with zeros.
Missing evaluation and baseline-only evaluation are labeled explicitly. Automated
worker tests now save under pytest's temporary directory rather than the main
experiment list. Older test artifacts remain but their rebuilt plots identify
them as integration tests rather than learning experiments.

Evaluation runs before training, every four updates and at normal completion.
Stop avoids starting another evaluation. CSV rows flush at reporting boundaries;
summary/checkpoints/graphs finalize on normal completion or cooperative stop.
Forced termination can leave a `running` summary and incomplete final exports.
A stopped policy can include a partial optimizer update, which the summary flags.
Completed records never silently turn into a claimed full run. Plot failures leave
CSV data intact and surface as `plot_error`; headless execution returns an error.

Elapsed records include training, reporting, evaluation and preceding checkpoint
I/O after setup, not a clean simulation-only timing. Final plot export is outside
the plotted time range. Historical static environment-only benchmarks remain
separate, with their selected single-thread CPU qualification.

## First actual CUDA validation

On 25 October 2026, a fresh seed-0 run used the RTX 4060 Laptop GPU, 256 environments,
64-step rollouts, four PPO epochs and 64 updates (1,048,576 transitions).
Artifacts: `experiments/stage1_20261025T075938_363125Z_2d910c/`.

| Deterministic metric | Untrained baseline | Saved best / final |
| --- | ---: | ---: |
| Success rate | 0% | 75% (96/128) |
| Average episode reward | -2.50218 | 4.51219 |
| Average episode length | 7.9375 | 24.0625 |
| Collision rate | 100% | 0% |
| Truncation rate | 0% | 25% |

The validation measured about 69.44 seconds before graph export. Exit code 2
correctly reports the missed 80% criterion. This shows measurable learning on the
configured scenario; it does not establish convergence, robustness to unseen
motion phases/maps, multi-seed reliability or dynamic CPU/GPU speedup. Episode
length alone is not quality: the short baseline episodes ended in collisions.
The final cumulative sampled-training success (48.70%) differs from current
deterministic policy success (75%); both are retained and labeled.

## Acceptance gate and next stages

Before stage 2, review the moving-obstacle GUI, Stop/Reset/Save/Load behavior and
saved artifacts with the faculty. Require the full parity/device/collision suite
to pass and raw CSV values to agree with graphs. For a learning-quality gate,
use a fixed budget and at least three independent seeds, seeking >=80% deterministic
success sustained over three evaluation checkpoints per run, with genuine failures
retained. This first seed has NOT passed that proposed learning gate. Any larger
campaign requires a separate task; it does not start automatically.

Stage 2 should define multiple-destination semantics (for example ordered
waypoints), completion metrics and tests before implementation. Stage 3 should
define interacting robots in one world, robot/robot collisions and coordination;
raising the number of independent environments is not that feature. Full-app
conversion follows validated stages, rather than preceding them.
