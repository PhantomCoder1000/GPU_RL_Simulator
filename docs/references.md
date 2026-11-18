# Research references and attribution

This project applies established reinforcement learning and parallel simulation
methods. The references below identify those methods and related work. A citation
to a paper attributes an idea; it does not establish the provenance of source
code, nor replace the attribution and notices for any code actually reused.

## Algorithm references

1. John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford and Oleg Klimov.
   **Proximal Policy Optimization Algorithms.** 2017. arXiv:1707.06347.
   [Paper](https://arxiv.org/abs/1707.06347).
   Supports the clipped policy objective and repeated minibatch optimization in
   `src/gpu_robot_platform/rl/ppo.py`. PPO is not a new algorithm from this project.

2. John Schulman, Philipp Moritz, Sergey Levine, Michael Jordan and Pieter Abbeel.
   **High-Dimensional Continuous Control Using Generalized Advantage Estimation.**
   First submitted in 2015. arXiv:1506.02438.
   [Paper](https://arxiv.org/abs/1506.02438).
   Supports GAE in `src/gpu_robot_platform/rl/rollout.py`. This project adds its
   environment-specific termination/truncation integration, not a new estimator.

## Related work on GPU simulation

3. Viktor Makoviychuk, Lukasz Wawrzyniak, Yunrong Guo, Michelle Lu, Kier Storey,
   Miles Macklin, David Hoeller, Nikita Rudin, Arthur Allshire, Ankur Handa and
   Gavriel State. **Isaac Gym: High Performance GPU-Based Physics Simulation
   For Robot Learning.** 2021. arXiv:2108.10470.
   [Paper](https://arxiv.org/abs/2108.10470).
   Related work on keeping physics and policy training on a GPU and exchanging
   tensors directly. The current project uses a custom 2D PyTorch simulation,
   not Isaac Gym or its PhysX backend. Its reported performance numbers are not
   results of this project. This reference was added during the subsequent
   literature discussion; it was not in the original presentation's references.

## Technical guidance

- OpenAI, [Spinning Up: Proximal Policy Optimization](https://spinningup.openai.com/en/latest/algorithms/ppo.html):
  PPO equations and explanatory reference used in the learning diagnosis.
- Farama Foundation, [Handling Time Limits](https://gymnasium.farama.org/v0.26.3/tutorials/handling_time_limits/):
  distinguishes termination from external time-limit truncation for bootstrapping.
- PyTorch, [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html):
  device placement, asynchronous execution and timing considerations.
- Qt, [Threading Basics](https://doc.qt.io/qtforpython-6.8/overviews/qtdoc-thread-basics.html):
  GUI ownership and background computation guidance.

## Contribution and evidence boundaries

Describe the contribution as a custom 2D navigation implementation, native desktop
integration, scalar/CPU/CUDA correctness validation and reproducible measurements
on the available RTX 4060 Laptop GPU. The reward shaping, categorical actor/critic,
GAE and PPO objective are established techniques. Global uniqueness has not been
demonstrated by a systematic literature review.

The environment-only pilot is stored in
`experiments/environment_benchmark_20261007T011230_387458Z/` with a user-verified
fallback in `config/presentation_pilot.json`. Its approximately 6.57x result at
4,096 environments uses a selected single-thread CPU baseline. It is not a PPO
training-time comparison or a result from the papers above. Training GUI success
is not independent deterministic evaluation or held-out map generalization.

This repository was developed with AI assistance in this conversation. This
statement does not certify the provenance of every generated line. Record any
external code, figures or passages later introduced with their actual sources
and required notices; do not claim unaided authorship or conceal reused material.
