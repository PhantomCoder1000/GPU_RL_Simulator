"""Synchronized wall timing of complete API calls, not kernel submission."""

from time import perf_counter

import torch


def run_steps(environment, actions: torch.Tensor, steps: int) -> None:
    # This is a time loop, not a loop over parallel environments.
    period = actions.shape[0]
    for timestep in range(steps):
        environment.step(actions[timestep % period])


def timed_steps(environment, actions: torch.Tensor, steps: int) -> float:
    device = environment.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    run_steps(environment, actions, steps)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    if elapsed <= 0.0:
        raise RuntimeError("nonpositive elapsed time; no throughput can be reported")
    return elapsed
