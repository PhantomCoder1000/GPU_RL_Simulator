# Approved architecture and Milestone 1 contracts

## Priorities and scope

The target is a heavyweight native Windows desktop application, not a website.
CUDA is the primary execution architecture. CPU serves correctness validation,
environment/PPO benchmarks, and a performance baseline.

Milestone 1 supplied schemas, APIs, tensor specifications, utilities, and tests.
The rapid prototype now adds the independent scalar oracle, batched CPU/CUDA
environments, deterministic parity tests, and a headless environment benchmark.
The presentation stage adds basic PPO, a spawned CUDA worker, a single PySide6
window, selected-state rendering and a qualified benchmark file reader.
Database, full designer, eight finished pages and packaging remain deferred.
CUDA remains the primary architecture. Create later modules incrementally.
See [presentation implementation contracts](presentation_prototype.md).
Stage 1 extends these contracts with per-lane moving circles, motion observations,
and saved training/evaluation records. See [the Stage 1 specification](stage1_dynamic_obstacles.md).
The original static tensor layout and benchmark remain supported.

The existing .venv, Python 3.11, PyTorch/CUDA installation, and system
configuration must remain intact.

## Layers and eventual modules

| Module | Responsibility |
| --- | --- |
| application | Immutable run requests, worker lifecycle, commands/events, cancellation |
| gui | Native PySide6 pages and interaction, main-thread widgets |
| environments | Scalar oracle, batched CPU baseline, GPU-primary tensor simulation |
| rl | Actor/critic, policy, rollout collection, GAE, PPO, evaluation |
| benchmarking | Environment-only and PPO campaigns, timing, raw results, statistics |
| monitoring | Timestamped utilization, memory, temperature, clock capability probes |
| visualization | Selected CPU snapshots, PyQtGraph live plots, Matplotlib exports |
| storage | Versioned metadata, metrics, checkpoints, later experiment index |
| utils | Explicit device selection, paths, logging, common validation |

Config, environment backends/contracts, utilities and environment benchmarking exist.
train_ppo.py runs headless CUDA PPO. launch_gui.py opens the one-window desktop
presentation. benchmark_env.py remains a separate environment-only research utility.

Eventual desktop pages are Dashboard, Environment Designer, Training Control,
Live Simulation, Parallel Environment Viewer, CPU vs GPU Benchmark, Training
Analytics, and Experiment Manager. Training controls default to CUDA. CPU
choices belong to validation and benchmark workflows.

## Compute isolation and ownership

The GUI process owns Qt widgets and rendering. A separately spawned compute
process owns the CUDA context, environment batch, policy, optimizer, and rollout
buffers. It also runs headless benchmark jobs. The GUI must never call step()
or PPO optimization directly.

Use guarded Windows worker startup with no import-time application work.
One compute job per GPU runs initially; formal benchmarks exclude training.
Commands contain CPU configuration/identifiers, not live CUDA tensors.
Worker events contain errors, progress, aggregated metrics, and small copied
display snapshots. Use bounded channels, coalesce obsolete visual frames, and
retain run completion/errors. Poll or receive through a nonblocking Qt adapter.
Pause/stop are cooperative at safe boundaries, not forceful process termination.

Qt GUI objects stay on the main thread:
[Qt threading guidance](https://doc.qt.io/qtforpython-6.8/overviews/qtdoc-thread-basics.html).

Maps/configurations are immutable per run. Designer changes affect future runs.
The presentation worker and lifecycle now implement these ownership boundaries;
full application job scheduling remains deferred.

## Version 1 environment semantics

Coordinates are continuous in a rectangle [0, width] x [0, height], with y
increasing upward. Time, speed, and lengths use consistent configured units.
A circular robot has instantaneous bounded velocity without inertia or heading.
Static obstacles are circles. The map is shared by all environments initially.

Action indices are fixed:

| Index | Direction |
| --- | --- |
| 0 | stationary |
| 1 | east |
| 2 | northeast |
| 3 | north |
| 4 | northwest |
| 5 | west |
| 6 | southwest |
| 7 | south |
| 8 | southeast |

Diagonal directions are unit normalized. Proposed displacement is
direction * speed * timestep. Swept segment-circle checks prevent tunneling.
Boundary or obstacle contact counts as collision. On a colliding move, retain
the previous valid robot position; terminate with a collision penalty.
Success is endpoint distance to target <= goal_radius, after collision checks.
Collision takes precedence over success. True termination takes precedence
over an external max-step truncation; terminated and truncated are disjoint.

Let distance be Euclidean distance divided by the map diagonal. Reward is
progress_weight * (previous_distance - new_distance) - step_cost, plus
success_bonus on success or minus collision_penalty on collision. Truncation
adds no separate penalty. Reset positions use validated start/target pools.
The geometry schema rejects invalid reset clearance and initially successful
start/target pairs. It does not prove map connectivity or navigability.

Observation order is:
1. Robot x/width, y/height.
2. Target displacement x/width, y/height.
3. For each padded obstacle slot: relative center x/width, y/height,
   radius/min(width,height), and valid indicator (0 or 1).

Invalid obstacle slots are all zero. Dimension is D = 4 + 4*M.
No ray sensor or partial-observation mode is implemented.
Version 1 float computation uses float32; actions/counters use int64.

The scalar oracle and batched backends implement these rules.

## Batched tensor interface

BatchedEnvironment exposes device, num_envs, layout, reset(seed),
reset_mask(mask), step(actions), snapshot(indices), and close().
CPU and CUDA backends accept/return PyTorch tensors with the same shapes and
semantics, on their selected device. They must not silently upload CPU actions.

| Tensor | Shape | Dtype |
| --- | --- | --- |
| actions | [N] | int64 |
| observations | [N,D] | float32 |
| robot/target positions | [N,2] | float32 |
| shared obstacle center/radius | [M,3] | float32 |
| obstacle validity | [M] | bool |
| reset/termination/truncation/success | [N] | bool |
| rewards, running/final episode returns | [N] | float32 |
| running/final episode lengths | [N] | int64 |

Zero obstacle slots are supported. Action values must be in [0,8]; value
invariants are checked in correctness/debug tests, not using host reductions
in every CUDA step. Layout metadata checks inspect shape, dtype, and device
without value transfers or synchronization.

Each step produces one real transition for every environment, including
environments that end. Automatic reset occurs inside that same call.
StepResult.step_observations contains all observations before reset;
next_observations contains all observations after reset. On continuing
episodes they have equivalent values. Episode returns/lengths are valid only
where terminated or truncated. success is true only for successful termination.

Returned tensors may borrow backend buffers until the next mutating call.
The collector copies them into preallocated owned rollout storage on the same
device before stepping again. Frozen dataclasses do not freeze tensor contents.

reset_mask uses a fixed-size on-device bool mask and returns full observations;
an all-false mask preserves visible simulation state. Fixed-size candidate generation advances the private RNG, even for an all-false mask. Initial seeding occurs at a reset boundary.
Later reset sampling remains on CUDA and avoids Python loops or unbounded
per-environment rejection. The scalar oracle uses independent NumPy math and
may expose scalar state; it is not the headline CPU performance baseline.

## GPU-resident training pipeline

GPU-resident simulation and policy training are established prior work, including
[Isaac Gym (Makoviychuk et al., 2021)](https://arxiv.org/abs/2108.10470).
This project implements a separate, simpler 2D PyTorch simulator and does not
use Isaac Gym as its simulation backend. This citation records related work,
not a claim that Isaac Gym was the project's originally selected base paper.
See [references and contribution boundaries](references.md).

CUDA state -> observations -> PPO inference -> actions -> environment step
-> rewards -> rollout buffer -> GAE -> PPO optimization

All these tensors and operations stay on CUDA. Map upload happens at setup.
Movement, collision, distance, reward, termination, observation, random reset
selection, and counter updates use batched tensor operations.
CPU owns orchestration, GUI, disk I/O, and hardware telemetry.

Python loops over rollout time, PPO epochs/minibatches, and GAE time are allowed.
Each iteration works across all environments; individual CUDA environment
loops are excluded from the hot path. Start with one CUDA stream and eager
float32 operations. Optimize launch overhead only after measurement.

Rollouts have shape [T,N,...], flattened to B=T*N for PPO minibatches.
For each transition, the implemented GAE uses:

    delta = reward + gamma * (1 - terminated) * V(step_observation) - V(observation)
    advantage = delta + gamma * lambda * (1 - (terminated | truncated)) * next_advantage

These are mathematical formulas; implementations cast Boolean masks to the
appropriate numeric dtype before arithmetic.
Truncated transitions bootstrap from the final observation, never a reset
observation. Both termination kinds stop advantage propagation into a new
episode. Rollout cuts bootstrap continuing state but stop the finite backward
advantage recursion. Evaluation uses a separate environment/RNG on the same presentation map.
Held-out scenario evaluation remains future research work.

Termination/truncation semantics:
[Gymnasium time-limit guidance](https://gymnasium.farama.org/v0.26.3/tutorials/handling_time_limits/).
PPO collection/update structure:
[Original PPO paper](https://arxiv.org/abs/1707.06347).
Advantage estimator:
[GAE paper](https://arxiv.org/abs/1506.02438).

## Transfers and synchronization

No per-step .item(), .cpu(), .numpy(), printing CUDA values, or Python
branches on CUDA predicates. Use fixed-size masks rather than nonzero()/dynamic
compaction for resets. Avoid repeated tensor creation and map uploads.
Transfer small selected snapshots and aggregate metrics at bounded cadences.
GUI results must not alias live worker tensors.

CUDA nonzero() synchronizes the host:
[PyTorch nonzero documentation](https://docs.pytorch.org/docs/stable/generated/torch.nonzero.html).
Host timing must account for asynchronous CUDA execution:
[PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda).

## Reproducibility and eventual storage

Persist schema version, full configuration, map content/hash, code revision,
device/runtime versions, RNG seeds, dtype, CPU thread count, and raw metrics.
Later storage uses JSON/CSV, a standard-library SQLite index, and PyTorch
checkpoints. Checkpoints include model/optimizer, counters, RNG states, and
normalization state; exact continuation also needs environment state.
Checkpoint at completed update boundaries initially. Files use atomic final
replacement. The presentation persists policy weights/dimensions only; full
optimizer/RNG/environment resume and the storage index remain deferred.

Imports do not query CUDA or modify logging/files. Device utilities never set
the global device or silently fallback. Path roots are explicit and output
directories are created only by explicit calls. Logging is package-local, uses
UTC timestamps, and preserves root logger configuration.

## Risks and acceptance gates

- Float/RNG differences: compare prerecorded trajectories with tolerances;
  do not expect CPU/CUDA random sequences to be bitwise identical.
- Shared-kernel bugs: retain an independent scalar oracle.
- Invalid reset geometry/reward exploits: test edge cases and held-out maps.
- Incorrect bootstrapping: verify final observations and boundary masks.
- VRAM pressure: rollout storage scales with T*N*D and collision work with N*M.
- Low-count launch overhead: report measured CPU/GPU crossover.
- GUI backlog: bound communication and render a subset.
- Thermal variation: record power/temperature and repeat measurements.
- Windows spawn/packaging: introduce guarded startup; test packaging later.

Environment counts 2048/4096 are targets, not promised supported capacities.
Only measured, qualified results may be reported. The user-verified pilot uses
an explicitly selected single-thread CPU baseline; it does not establish PPO
speedup or comparison against a multicore CPU baseline.

## Milestones

1. Foundation/contracts: completed and locally verified.
2. Independent scalar reference environment and correctness tests.
3. Batched CPU baseline verified against the oracle.
4. GPU-parallel CUDA environment with device-residency/parity checks.
5. Environment-only synchronized benchmark engine and raw exports.
6. PPO correctness and held-out evaluation in a headless harness.
7. Complete GPU-resident PPO integration and measured training comparisons.
8. Desktop shell, isolated worker, dashboard, training controls.
9. Environment designer and live/parallel viewers.
10. Analytics, experiment management, checkpoint resume/export.
11. Multi-seed research campaign and final results.
12. Windows packaging and demonstration.

Simulation and environment-only benchmarking from milestones 2-5 were locally
verified (195 passed, 1 skipped) and the qualified RTX 4060 pilot was measured.
The presentation implements basic PPO/device residency and a small desktop
worker/window from milestones 6-8. Held-out evaluation, training comparisons
and the full desktop shell remain deferred. New PPO/GUI behavior needs local
runtime verification. No further milestone begins automatically.

## Prototype implementation details

- reference_env.py uses independent Python geometry/NumPy observations.
- tensor_state.py uploads immutable map/reset pools once at construction.
- tensor_kernels.py implements batched swept collision and observations.
- tensor_env.py owns preallocated state/result buffers and masked device resets.
- cpu_env.py and cuda_env.py select placement for the same tensor computation.
- step() and its tensor helpers contain no individual-environment loops,
  host reads, nonzero compaction, or CPU/GPU transfers.
- snapshot() is an explicit display transfer outside the simulation hot path.
- State loading is a device-local debug boundary, not part of normal stepping.
- Device-local reset candidates are generated for the full batch every step.
  CPU/CUDA RNG sequences are not required to match; parity tests use singleton pools.
- Eager PyTorch operations still allocate transient intermediates. Persistent
  state, geometry, output buffers, and action tapes are allocated before timing.
- Environment benchmarking remains headless and separate from PPO/GUI.
- The presentation compute process now owns CUDA/PPO, with bounded CPU-only
  events/metrics/snapshots and a main-thread Qt polling adapter.
- rl/ implements actor/critic, owned rollout, GAE, clipped PPO and evaluation.
- gui/ renders one selected state and the qualified historical pilot panel.
- See presentation_prototype.md for implementation limits and local commands.

## Stage 2 extension: ordered destinations

The route is immutable configuration/geometry; tensor_state.py uploads it once.
tensor_env.py keeps an independent device-local route index per lane and advances
targets with a gather. The scalar oracle implements the same semantics independently.
Route mode uses a new observation layout with progress and ordered future goals;
static and Stage 1 layouts stay compatible with their matching policies.
Intermediate arrivals continue the same episode and GAE recurrence. Reward uses
the old active target, then the trainer bootstraps from the new-target observation.
Final arrival alone succeeds; collision precedes arrival; the time limit covers
the complete route. Existing PPO/GAE equations and worker separation are retained.
RunResults exports full route configuration, complete-route success, destination
counts/fractions and standard metrics; plotting adds a route-count row. The
existing desktop displays one lane with numbered waypoint states and progress.
See [Stage 2 contracts and commands](stage2_multiple_destinations.md).
Multiple interacting robots and subsequent application expansion remain deferred.


## Stage 3 extension: two interacting robots

Stage 3 now implements the two-robot shared-world scenario alongside previous
scenarios. CPU/CUDA factories select `team_env.py`; the scalar factory selects
`team_reference.py`. N counts worlds, R=2 counts physical robots. World episode
boundaries and per-robot completion/validity masks are distinct. The shared actor
and critic use [N,2,D] observations and [N,2] actions, with world/robot axes
flattened only in owned rollout storage. One swept unordered pair check catches
robot exchanges and collisions with completed stationary robots. World-local
obstacle phases advance once. A collision rolls back both moves and suppresses
arrivals; completion requires both routes. PPO masks completed samples and
bootstraps active timeout samples from final observations. New layout IDs prevent
silent Stage 1/2 checkpoint reuse. Exports distinguish world transitions from
active robot samples. The existing spawned worker and GUI-thread rendering remain.
See [the exact Stage 3 contract](stage3_two_robots.md). Later stages stay deferred.


## Varied presentation layouts correction

GUI/CLI defaults now select validated episode layout banks for every scenario.
`scenario_layouts.py` generates obstructed but connected layouts at setup;
`layout_bank.py` uploads geometry once and performs device-local per-world masked
selection. Routes, starts, obstacle phases and motion bounds belong to each
selected world. The scalar oracle selects the same explicit layouts independently.
Training and validation use disjoint layout subsets; evaluation reports actual
coverage. Rendering consumes live snapshot geometry and route positions.
Historical fixed fixtures/benchmark workloads remain supported. See
[varied scenario semantics and actual validation outcomes](varied_layouts.md).


## Learning frame and inference playback

Square varied tasks normalize policy vector features toward the active goal,
using C4 rotations for teams (preserving handedness) and optional D4 reflections
for single robots. Inverse action-logit permutations retain world action meanings.
Derived tensor buffers stay on the policy device. Coordinate-aware format-2
checkpoints persist this interpretation and reject unsafe older readers.
The worker creates an independent `PolicyPlayback` environment after natural
training completion or Load. It owns deterministic stepping and terminal-frame
holds, without optimizer/rollout/statistics mutation; selected CPU snapshots still
cross to the GUI at bounded cadence. Best/final policies and all metric streams
remain separate. See [actual validation and lifecycle tests](learning_and_playback.md).
