# Presentation prototype: CUDA PPO and one native window

## Run from the existing repository environment

PowerShell, working directory C:\GPU_RL_Simulator:

    & .\.venv\Scripts\python.exe .\launch_gui.py

Small headless smoke run (two PPO updates, then deterministic evaluation):

    & .\.venv\Scripts\python.exe .\train_ppo.py --num-envs 256 --rollout-length 32 --epochs 2 --minibatch-size 512 --updates 2 --eval-episodes 8 --save .\models\ppo_smoke.pt

Load a saved policy for another short run:

    & .\.venv\Scripts\python.exe .\train_ppo.py --load .\models\ppo_smoke.pt --updates 2 --save .\models\ppo_continued.pt

Full suite and focused new tests:

    & .\.venv\Scripts\python.exe -m pytest -q
    & .\.venv\Scripts\python.exe -m pytest -q tests/rl tests/gui tests/application tests/storage

CUDA-specific checks:

    & .\.venv\Scripts\python.exe -m pytest -q -m cuda

No package installation, environment activation, or editable install is required.
The launchers add src to their own import path. CUDA absence is reported explicitly;
the presentation does not fall back to CPU training.

## PPO computational contract

ActorCritic uses two shared 128-unit tanh layers and separate categorical actor
(9 logits) and scalar critic heads. Hidden layers use orthogonal initialization;
the actor starts with a small output gain. Training uses sampled actions.
Evaluation uses argmax actions and a separate environment batch/RNG.

The owned rollout holds float32 observations [T,N,D], rewards/values/old log
probabilities/next values/advantages/returns [T,N], int64 actions [T,N], and bool
termination/truncation masks [T,N]. All are on the environment device.
The collector copies borrowed environment results before the next mutation.

For each transition:

    delta = r + gamma * (~terminated) * V(pre_reset_observation) - V(observation)
    A[t] = delta + gamma * lambda * (~(terminated | truncated)) * A[t+1]
    return[t] = A[t] + V(observation)

Termination blocks bootstrap. Time-limit truncation allows bootstrap using
step_observations, and stops recurrence into the reset episode. The finite
rollout boundary bootstraps the continuing value with zero further recurrence.
Tests include hand-calculated continuing, terminated, truncated and rollout-cut
examples plus a known critic that distinguishes pre-reset and reset observations.

PPO flattens T*N, normalizes advantages once per rollout, shuffles indices on the
policy device, and applies the clipped policy objective, half squared value loss,
entropy bonus and gradient norm clipping. Adam uses the configured learning rate;
CUDA uses capturable Adam with CUDA optimizer step counters. Epoch/minibatch/time
loops orchestrate batches; there are no Python loops over individual environments.

One aggregated metric transfer occurs after a completed update. The default
64-step rollout, 4 epochs, 1,024 minibatch and 256 environments are starting
settings, not a tuned training recipe. The GUI caps minibatch size to T*N for
small counts and runs a configurable number of complete updates. CPU trainers
exist only in correctness tests; public training commands are CUDA-primary.

Save/load uses a versioned, weights-only-readable policy file with network
dimensions and step metadata. Files are replaced atomically after serialization.
This is policy persistence, not exact optimizer/RNG/environment resume.
Another Start retains weights but creates a new optimizer and per-run counters.
Reset discards the retained policy. GUI Save/Load occur while idle.

Deterministic evaluation records the first completed episode of each lane. It runs
a fixed max-episode-length bound so it does not poll GPU completion scalars each
step. This initial evaluation uses the same simple map; held-out map generalization
is deferred. Short smoke runs demonstrate functioning updates, not convergence.

## Desktop/process contract

The GUI process owns QApplication, widgets, QPainter map rendering and a 50-ms
QTimer IPC adapter. It does not import Torch or initialize CUDA. Windows spawn
creates a separate persistent compute process; that process owns CUDA, environment,
policy, optimizer and rollout storage. Launchers guard startup under __main__.

Commands contain CPU configuration or filenames. Bounded IPC has independent
critical events, aggregate metrics and selected snapshots. Obsolete display
messages may be dropped; completion/errors use the event channel. Run IDs prevent
old frames from restoring a prior run after Reset/Start. Widgets update only from
main-thread Qt signal handlers.

Stop is an out-of-band event checked at each rollout step and PPO minibatch.
Partial rollouts are discarded. Stop can retain weights from a partial optimization;
it is not a transactional rollback. Reset queues after the active run stops.
Ordinary Stop never terminates the process. Closing remains asynchronous and has a
five-second final shutdown termination fallback for an unresponsive worker.

Only one selected environment's position/target/counter is copied at up to 8 Hz,
with a bounded 400-point sampled trajectory. A preview copies post-reset state;
the final collision/target frame can be skipped. Trajectories reset at episode or
selection changes. These explicit display transfers synchronize the compute worker
and have overhead; they are excluded from the historical environment benchmark.
GUI responsiveness does not imply cost-free visualization.

Average reward and success are cumulative completed-episode training statistics
at the last report, including time-limit episodes in the denominator. They are
not deterministic evaluation results. No synthetic reward trend is displayed.

## Learning-specific presentation correction

The presentation configuration is now independent of the benchmark map. It uses
a 6x6 world, four varied starts, four target directions, two collidable circles,
progress weight 8 and entropy coefficient 0.002. Goal radius remains 0.25.
PPO arithmetic, GUI code and benchmark artifacts are unchanged.

Use [the learning audit and validation command](learning_diagnosis.md) to compare
the untrained baseline with periodically evaluated deterministic policies and save
the best. Smoke training remains a two-update infrastructure check.

## Qualified pilot measurements

The label is always:

**Pilot benchmark — single-thread CPU baseline**

The reader first loads the saved user-verified pilot directory, then compatible
environment-only RTX 4060 Laptop GPU artifacts with metadata cpu_threads=1.
It rejects multicore, PPO, incomplete, non-finite or inconsistent result sets.
If ignored experiment artifacts are absent from a checkout, the tracked
config/presentation_pilot.json preserves the measurements supplied by the user,
with explicit provenance. This fallback is historical data, not a new measurement.

| N | CPU env steps/s | GPU env steps/s | Speedup |
| --- | ---: | ---: | ---: |
| 1 | 3,111 | 840 | 0.270x |
| 64 | 115,825 | 51,698 | 0.446x |
| 256 | 254,066 | 198,975 | 0.783x |
| 1,024 | 312,064 | 864,713 | 2.771x |
| 4,096 | 335,488 | 2,203,673 | 6.569x |

These measured speedups concern environment-only execution against the explicitly
selected single-thread CPU pilot. They make no claim about multicore CPU performance,
PPO speedup, training time improvement, policy quality, or guaranteed batch capacity.
PPO needs additional rollout/optimizer memory; environment-only capacity does not
guarantee PPO capacity. The GUI remains separate from the benchmark engine.

## Verification and remaining scope

The preceding simulation stage was verified locally: 195 passed, 1 skipped.
New tests exercise policy and tensor shapes, known GAE values, pre-reset truncation
bootstrap, finite loss, real optimizer changes, device placement including Adam,
policy persistence, deterministic evaluation, cancellation, pilot provenance,
native map rendering, controls and stale-message filtering.

The assistant attempted the full pytest suite, compileall and both launcher help
commands. Every Python command exited 103 before executing: the venv launcher
could not access its base Python311 executable in this session. This is an
execution-session limitation, not an application test failure.

Git diff --check passed. Static delimiter/string, local-import, whitespace and
saved-pilot consistency checks passed; they do not replace Python compilation,
tests or visual inspection. PPO training and desktop rendering have not been run
in this session. Run the above suite and smoke/GUI commands in the user's working
local VS Code terminal.

No full designer, experiment database, eight finished pages, deployment bundle,
advanced theming, benchmark campaign or PPO tuning is included. Next: locally
validate this presentation, confirm CUDA update/checkpoint behavior and inspect a
short learning run before expanding scope.
