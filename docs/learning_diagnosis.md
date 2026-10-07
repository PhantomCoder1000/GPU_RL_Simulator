# Presentation learning diagnosis and validation

## Classification and evidence

The inspected implementation supports **B: presentation environment/reward design**
as the primary explanation. **C: task-dependent hyperparameter suitability** remains
a plausible contributor, especially exploration versus deterministic action
preferences. No PPO arithmetic bug (A) or success-counting bug (D) was found in the
code audit. D does include a reporting limitation: the GUI rounds cumulative
success to one decimal percent. This is a static diagnosis, not a controlled
CUDA ablation result.

The user observed GUI success of 0.0% after 1,048,576 transitions, 64 updates
and 17,577 completed episodes, with cumulative mean reward about -1.981.
The raw successful-episode count was not supplied: at that denominator, 1-8
successes would also round to 0.0%. The learning result is poor in either case.
The preceding presentation accidentally reused the environment-only benchmark
scenario as its learning task:

- Start (1,1), target (9,9), distance sqrt(128) = 11.314 units.
- Stride 0.25, maximum episode length 64, goal radius 0.25.
- Obstacles at (3,3) and (5,5) block the straight approach.
- Dense progress reward is divided by the 14.142-unit world diagonal. Its largest
  possible nonterminal value is 0.25/14.142 - 0.01 = +0.00768.
- Collision penalty is 10. Waiting to the time limit returns -0.64.
- An initially uniform nine-action random walk has unbounded free-space RMS
  displacement sqrt(64 * (8/9) * 0.25^2) = 1.886 units. This calculation is not a
  measured exploration success rate; boundaries and obstacle terminations make
  the actual process different.

The old target is feasible: a clear route along y=1 and then x=9 enters the
unchanged goal circle by step 63. That geometric feasibility does not make
discovery easy for an initially diffuse policy. Avoiding collisions and surviving
to truncation can improve return without discovering the distant success bonus.
Distance shaping also points toward obstacles on the direct route.

## Audit of all requested items

| Item | Finding |
| --- | --- |
| 1. Reward | Formula is implemented consistently by scalar and tensor backends. Relative dense-progress/penalty scale is poor for initial presentation learning. |
| 2. Observation | Robot position, target displacement, relative circle geometry and validity masks expose the task. No missing target coordinate was found. |
| 3. Actions | Wait/E/NE/N/NW/W/SW/S/SE are consistent. Diagonals have unit magnitude; +y is north. |
| 4. Target condition | True success requires no collision and center distance <= goal_radius. Radius remains 0.25. |
| 5. Collision | Swept segment-circle checks use robot-expanded obstacle radii. Boundary contact collides; the last valid position is retained before reset. |
| 6. Reset | Ended rows reset through tensor masks. Event/statistic buffers survive reset; the collector owns copied observations. Independent CPU/CUDA RNG streams are expected. |
| 7. End types | Termination wins over time-limit truncation. Truncations bootstrap from pre-reset state, and both end types stop episode recurrence. |
| 8. GAE | Correct delta and backward recurrence. gamma*lambda=0.9405 discounts long-range credit; the new short task supplies feedback within that range. |
| 9. Advantages | Full-rollout mean/std normalization uses unbiased=False and an epsilon clamp. Constant/singleton advantages avoid division by zero. |
| 10. Clipped objective | exp(new_log_prob-old_log_prob), signed minimum and negative loss are correct. Added tests check gradient direction. |
| 11. Value loss | Half squared error with coefficient 0.5 is valid. Large collision targets can dominate shared-feature gradients; reduce presentation penalty rather than change correct math. |
| 12. Entropy | 0.01 is not intrinsically erroneous. Presentation uses 0.002 as an unvalidated starting point for sharper learned actions. Comparing entropy directly with raw rewards alone is insufficient because advantages are normalized. |
| 13. Learning rate | Keep 0.0003. No evidence of an optimizer/LR wiring bug was found. |
| 14. Rollout | Keep 64. Owned [T,N,...] transitions and continuing-state bootstrap are correct. |
| 15. Minibatch | Keep 1,024 with 256*64=16,384 transitions; 16 minibatches per epoch. |
| 16. Epochs | Keep 4: 64 optimizer steps per update. These settings still need empirical validation. |
| 17. Scaling | Positions/displacements are divided by world dimensions; radii by minimum world dimension; validity is 0/1. Padding is zeroed. No additional running normalization is introduced. |
| 18. Reachability | Old task is reachable but demands long consistent motion and detours. Every new reset pair has a collision-free cardinal-grid endpoint within the same goal radius in <=10 moves. |
| 19. Obstacles | New presentation obstacles sit outside the initial short corridors. Collision detection and penalties remain active. The benchmark map is unchanged. |
| 20. Metrics | Training sums actual success flags and completed-episode returns before buffer reuse. GUI averages are cumulative and success is rounded to one decimal percent, masking rare successes/recent improvement. Headless training now reports the raw successful-episode count; periodic evaluation measures current deterministic behavior independently. |

The formulas are consistent with the primary references:
[PPO-Clip](https://spinningup.openai.com/en/latest/algorithms/ppo.html),
[GAE paper](https://arxiv.org/abs/1506.02438), and
[time-limit bootstrapping](https://gymnasium.farama.org/v0.26.3/tutorials/handling_time_limits/).
Agreement with a formula is not a substitute for executable tests.

## Presentation settings only

config/learning_validation.json and presentation_config() share:

- World 6x6; robot radius 0.25; stride 0.25; unchanged goal radius 0.25.
- Starts (2.6,2.6), (3.4,2.6), (2.6,3.4), (3.4,3.4).
- Targets (4.5,3), (1.5,3), (3,4.5), (3,1.5).
- Two real circular obstacles, radius 0.45, at (1.5,1.5) and (4.5,4.5).
- Progress weight 8, step cost 0.01, success bonus 5, collision penalty 2.
- Maximum episode length 64; unchanged 68-dimensional observation layout.
- CUDA, 256 environments, horizon 64, minibatch 1,024, 4 epochs, LR 0.0003,
  gamma 0.99, lambda 0.95, clip 0.2, entropy 0.002, value coefficient 0.5,
  gradient norm limit 0.5.
- Up to 64 updates / 1,048,576 transitions; evaluation every 4 updates.

The shortest reset distance is 1.170 units; the longest is 1.942.
The new maximum nonterminal progress reward is +0.2257. Waiting still costs -0.01
per step and never earns success. Moving away loses progress reward. Success
bonus is awarded solely by the unchanged real target-distance/collision condition.

Actions are sampled from the randomly initialized neural policy during training.
No demonstrations, action labels, teacher policy, scripted paths, curriculum
success overrides or pretrained checkpoint initialize validation.
Geometric feasibility checks are tests, not trajectories supplied to PPO.

This is a simple learnability task. It does not establish performance on the old
obstacle-detour task or unseen maps. Benchmark implementation, data and GUI code
are preserved.

## Exact local command

Use the working local VS Code PowerShell terminal in C:\GPU_RL_Simulator.
Stop any concurrent GUI training while measuring this headless validation.

    & .\.venv\Scripts\python.exe .\train_ppo.py --config .\config\learning_validation.json --updates 64 --eval-interval 4 --eval-episodes 128 --balanced-evaluation --stop-on-target --save-best .\models\presentation_learning_best.pt

Validation refuses --load. It begins with update-zero evaluation of a fresh
policy. Each deterministic evaluation equally covers all 16 configured start/target
pairs (eight repetitions each), on a separate environment batch/private RNG.
It reports actual success rate/count, mean reward, mean episode length, collision
rate and truncation rate. JSON success_rate is a fraction: 0.8125 means 81.25%. The first completed episode of each lane is counted;
subsequent auto-reset episodes cannot inflate the metric.

Training metrics remain cumulative sampled-policy statistics. Evaluation records
are labeled separately and report current argmax-policy behavior.

Best-policy selection prioritizes success rate, then reward, then shorter length.
Even a zero-success best result is saved and labeled honestly. The saved file is
loaded and evaluated again before the final result is emitted.

Output:

- models/presentation_learning_best.pt
- models/presentation_learning_best.pt.validation.json: effective configuration,
  untrained baseline, evaluation history, best/final results and elapsed seconds.

With --stop-on-target, training stops early only after three successive evaluations
reach >=80% and success has improved over the untrained baseline.
Exit 0 means the saved/re-evaluated best policy meets >=80% with success improvement.
Exit 2 means that learning target was not met; the actual result is still saved.
Exit 1 is an execution error; exit 130 is interruption. Best and final policy
metrics are reported separately; an earlier best can outperform the last update.

For the existing desktop, restart it to pick up the presentation configuration.
Use Reset before fresh GUI training, or Load Policy to display/use the validated
best checkpoint. No GUI layout/control code was changed.

## Tests, runtime and limitations

Run all existing/new tests:

    & .\.venv\Scripts\python.exe -m pytest -q

Focused checks:

    & .\.venv\Scripts\python.exe -m pytest -q tests/environments/test_presentation_learning.py tests/rl/test_learning_validation.py tests/rl/test_learning_configuration.py tests/rl/test_policy_rollout.py tests/rl/test_training.py tests/gui/test_presentation.py

New tests cover reset-pair reachability/clearance, stronger reward sign/scale,
scalar/CPU and CPU/CUDA parity, strict goal radius, collision/truncation precedence,
policy/value gradient signs, balanced evaluation, real success-event accounting,
a deliberately failing waiting-policy evaluation, best-selection ordering,
checkpoint reload and explicit missed-target reporting. GUI test expectations
read the configuration's start point instead of the previous hard-coded (1,1).

Allow roughly 1-5 minutes for the 64-update headless run as an unmeasured planning
estimate on the RTX 4060 Laptop GPU. Early stop can shorten it; power mode, CPU
overhead, GPU contention and thermals can lengthen it. The command prints actual
elapsed/evaluation times. Environment-only benchmark throughput is not used to
claim PPO runtime or speedup. Convergence within that budget is not guaranteed.

The assistant's repository interpreter cannot start in this execution session
(code 103, inaccessible base Python311 path). Automated tests and CUDA learning
cannot be measured here. No >=80% result is claimed. The user's original GUI-reported 0.0%
remains the last observed learning result until this command is run locally.
No package/environment changes or benchmark campaigns are required.

Balanced evaluation repeats only 16 initial tasks; those 128 episodes do not
represent 128 independent geometries or held-out-map generalization. One seed is
a presentation check, not multi-seed research evidence. Policy files still do not
include optimizer/environment/RNG resume state. No further milestone is started.
