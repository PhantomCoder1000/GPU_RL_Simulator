# CPU/GPU benchmark protocol

The rapid prototype includes a basic headless engine following the timing and
equivalent-work rules below. Advanced campaign/statistical/monitoring sections
remain the research protocol, not implemented features. No results have been
fabricated; run the local benchmark to obtain measurements.

## Research comparisons

1. Environment-only: prove whether simulation benefits from GPU parallelism.
2. End-to-end PPO: measure practical collection/update/training throughput.
3. Learning quality: measure wall time and transitions to comparable success.

Never substitute neural-network CUDA acceleration for an environment benchmark.
Headline CPU simulation is batched PyTorch CPU, not only the scalar oracle.
The independent scalar NumPy oracle supports correctness, with optional
separately labeled scalar timing.

## Correctness prerequisite

Before timing, verify CPU/CUDA against the oracle for fixed initial states and
actions: movement including diagonals, swept collision, contact boundaries,
distance/reward, success/collision precedence, termination, time-limit
truncation, observation padding, and masked resets. Check mixed episodes
ending inside one batch and all-false/all-true reset masks.

Use tolerances for float32 and require identical logical outcomes away from
numerically ambiguous boundaries. Near-boundary tests follow the explicit
contact contract. Supply identical reset candidates for parity; matching RNG
seeds alone do not establish identical CPU/CUDA random streams.

Profile separately to confirm movement, collision, rewards, observations,
termination, and resets actually execute on CUDA and state remains device-local.
Profiler overhead is excluded from formal timing. Automated parity tests exist; new runtime results must be verified locally.

## Environment-only campaign

Requested counts: 1, 16, 64, 256, 512, 1024, 2048, 4096.
Other positive counts are allowed. Each request must pass runtime memory/device
checks; failures are recorded as unsupported or failed, never as zero throughput.
Actual support on the RTX 4060 Laptop GPU is determined experimentally.

Pair CPU and CUDA at the same N, map, obstacle count, timestep, robot model,
float32 dtype, action schedule, reset workload, and number of batch steps.
Actions are prepared on the destination device before measurement.
Transfers/setup/action generation are not hidden inside a simulation-only
comparison; report setup/upload time separately.

Include movement, collisions, observation generation, rewards, episode
boundaries, and automatic resets in the measured step. Test low-reset and
frequent-reset workloads, plus multiple obstacle counts. Control reset
schedules/pools for paired timing and validate comparable event counts.
A separate realistic seeded-random workload may differ in episode schedules;
label that fact instead of claiming exact paired trajectories.

One batch step counts N individual environment transitions. Reset-only calls
do not count as transitions. Version 1 same-step autoreset prevents extra
reset-only batch calls.

## Timing

- Allocate state/actions and initialize CUDA before warmup.
- Warm up both devices; exclude warmup and setup from steady-state results.
- Initial defaults: 256 warmup batch steps, 2048 measured batch steps, 5 repeats.
  These are starting values; extend blocks if timer noise remains significant.
- For CUDA wall time: synchronize the selected device, start a monotonic timer,
  submit the whole measured block, synchronize, then stop the timer.
- Do not synchronize after each step in a steady-state throughput block.
- Collect CUDA-event device-timeline time as a distinct supplemental metric.
- Measure optional single-step latency in a separately labeled synchronized test.
- Disable rendering, visualization transfers, per-step logging, and checkpoints.
- Keep metadata/debug checks and profiler instrumentation outside measured blocks.

Asynchronous CUDA execution requires explicit timing boundaries:
[PyTorch CUDA timing](https://docs.pytorch.org/docs/stable/notes/cuda).

## CPU fairness and laptop controls

Record CPU model, physical/logical cores, PyTorch intra/inter-op thread settings,
and actual selected thread count. Provide a single-thread diagnostic and a
documented multicore baseline. A null configured cpu_threads means choose and
record an explicit runtime policy, not an unknown/unreported setting.

Use the same AC-power and power-mode conditions; record device temperature and
clocks when available. Record OS, Python/PyTorch/runtime/driver versions, GPU
name/memory, seed, configuration/map hash, dtype, and code revision.
Avoid competing compute jobs. Alternate/randomize paired CPU/GPU order and
retain block timestamps to detect drift or throttling.

Utilization/memory sampling is low frequency, outside the step hot path.
Report monitoring cadence and device-wide scope. PyTorch allocated, reserved,
and peak memory differ from device-wide NVML memory. Unsupported telemetry is
unavailable, not zero. Compare monitored/unmonitored overhead before the final
campaign. NVML support is capability-dependent:
[NVIDIA NVML documentation](https://docs.nvidia.com/deploy/nvml-api/latest/).

## Metrics and raw records

    transitions = N * measured_batch_steps
    environment_steps_per_second = transitions / synchronized_wall_seconds
    batch_calls_per_second = measured_batch_steps / synchronized_wall_seconds
    speedup = GPU_environment_steps_per_second / CPU_environment_steps_per_second
    time_reduction = 1 - GPU_wall_seconds / CPU_wall_seconds

Compute ratios only for equivalent work. Label wall time, event time, setup
time, single-step latency, and end-to-end time separately.

Retain one raw row per backend/block, including:
run/pair/block identifiers; N; map/hash; obstacle count; reset profile and actual
ended-episode count; seed/action workload identifier; warmup/measured steps;
transitions; wall seconds; optional CUDA-event milliseconds; CPU thread count;
device/version metadata reference; memory peaks; telemetry reference; timestamp;
status and error detail.

Report repeated-block medians, spread, and paired speedup confidence intervals.
Do not discard unfavorable blocks without a recorded exclusion rule.
Raw results and full settings must be exportable for independent recalculation.

## PPO campaign

Primary comparison: CPU environments + CPU PPO versus CUDA environments +
CUDA PPO, under benchmark purpose. CUDA remains the product training mode.
Optional CPU-environment/CUDA-PPO runs measure transfer costs and are labeled
separately.

At fixed N, hold model architecture, rollout horizon T, minibatch size, epochs,
optimizer, dtype, reward/task semantics, evaluation schedule, and total
transition budget constant. Verify minibatch size <= N*T before starting.
Record collection time, advantage time, optimizer time, evaluation/checkpoint
time, and total elapsed time. Include required transfers in end-to-end timing.
No-render runs are primary; display-enabled overhead is a separate experiment.

Across N, fixed T changes B=N*T, update count, and optimization behavior.
Show fixed-T scaling explicitly. A separate fixed-B campaign changes T and
therefore trajectory/GAE characteristics. Do not imply all these variables can
remain constant while varying N.

GPU-resident collection, action sampling, rollout buffers, GAE, losses,
backpropagation, and optimizer updates are the CUDA reference architecture.

## Learning quality

Freeze a held-out map/start/target set and evaluation action-selection policy.
Use independent evaluation RNG state; do not perturb training RNG.
Report average return, success rate, and episode length against both collected
transitions and elapsed time.

Initial criterion: >=80% success over 100 held-out episodes, sustained across
three evaluation checkpoints. Freeze the final criterion before the campaign.
Record time and transitions to criterion, sample budget, and unsuccessful runs.
Treat threshold time as checkpoint-resolution measurement, not an exact instant.

Use at least five independent training seeds for final results. Pair research
settings across CPU/GPU without claiming CPU/CUDA RNG identity. Independent
runs, not episodes within one run, are the statistical replicates.
Report uncertainty and failures, not only the fastest seed.

No speedup, supported-capacity, or training-time claims are made before these
measurements and correctness gates are complete.

## Running the prototype

From the repository root, using the existing virtual environment:

    & .\.venv\Scripts\python.exe .\benchmark_env.py --counts 1 16 64 256 512 1024 2048 4096 --steps 2048 --warmup 256 --repeats 5

A shorter pilot with an explicitly labeled single-thread CPU baseline:

    & .\.venv\Scripts\python.exe .\benchmark_env.py --counts 1 64 256 1024 4096 --steps 256 --warmup 64 --repeats 3 --cpu-threads 1

Repeat with a suitable documented multicore thread count before making a
headline comparison. Omitting --cpu-threads uses and records PyTorch's current
thread count. No global/system thread settings are changed; overrides are
process-local and restored by the benchmark runner.

The built-in map has four circles, 16 padded obstacle slots, singleton reset
pools, and a 64-step episode limit. A 72-tick action tape holds each direction
for eight ticks, phase-shifted by environment. CPU and CUDA receive identical
tapes, uploaded before timing. Custom --config JSON uses existing schemas;
paired benchmark reset pools must each contain exactly one point.

Before timing, CPU/CUDA execute a 16-step parity preflight with explicit result
copies to CPU. Those copies are outside timing and are not in step().
Each repeated block warms up and then resets to matching initial states.
CUDA synchronizes once before and once after the complete measured block,
never after each timed step. CPU/CUDA order alternates across repeats.

The engine reports median elapsed seconds, individual environment steps/sec,
and speedup = median CPU elapsed / median CUDA elapsed. It retains all raw
blocks in raw.csv, summaries/status/reasons in summary.csv, and configuration,
software/hardware/thread metadata in metadata.json. Optional --output must
name a new directory. Existing measurements are not overwritten.

Unavailable CUDA, invalid device requests, and genuine allocation failures
are reported with reasons and blank GPU timing/speedup. Unexpected exceptions
or parity failures stop the run rather than being labeled capacity limits.
Counts are runtime experiments, not guaranteed support. Device-event timings,
confidence intervals, NVML telemetry, driver identification, and PPO benchmarks
are not implemented in this prototype.
