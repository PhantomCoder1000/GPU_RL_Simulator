"""Small presentation scenario built from the verified benchmark map."""

from gpu_robot_platform.benchmarking.scenarios import benchmark_environment
from gpu_robot_platform.config.schema import DeviceConfig, ExperimentConfig, PPOConfig


def presentation_config(
    num_envs=256, *, rollout_length=64, epochs=4, minibatch_size=1024,
    learning_rate=0.0003, updates=64, seed=0, device_index=0,
):
    batch = num_envs * rollout_length
    return ExperimentConfig(
        name="presentation-navigation", num_envs=num_envs, seed=seed,
        device=DeviceConfig(index=device_index),
        environment=benchmark_environment(),
        ppo=PPOConfig(
            rollout_horizon=rollout_length, epochs=epochs,
            minibatch_size=min(minibatch_size, batch), learning_rate=learning_rate,
            total_transitions=batch * updates,
        ),
    )
