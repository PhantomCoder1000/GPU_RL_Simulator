"""Repeated, paired environment-only benchmark. No rendering or learning."""

from dataclasses import asdict, dataclass
from statistics import median

import torch

from gpu_robot_platform.benchmarking.timing import run_steps, timed_steps
from gpu_robot_platform.config.schema import BenchmarkConfig
from gpu_robot_platform.environments.cpu_env import CPUEnvironment
from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
from gpu_robot_platform.environments.specs import EnvironmentConfig
from gpu_robot_platform.utils.device import DeviceUnavailableError
from gpu_robot_platform.utils.validation import integer, number

ACTION_PERIOD = 72


@dataclass(frozen=True)
class Measurement:
    environment_count: int
    backend: str
    repeat: int
    batch_steps: int
    transitions: int
    elapsed_seconds: float

    def __post_init__(self) -> None:
        integer("environment_count", self.environment_count, minimum=1)
        integer("repeat", self.repeat)
        integer("batch_steps", self.batch_steps, minimum=1)
        integer("transitions", self.transitions, minimum=1)
        number("elapsed_seconds", self.elapsed_seconds, positive=True)
        if self.backend not in ("cpu", "cuda"):
            raise ValueError("backend must be cpu or cuda")
        if self.transitions != self.environment_count * self.batch_steps:
            raise ValueError("transitions do not match the measured workload")

    @property
    def steps_per_second(self) -> float:
        return self.transitions / self.elapsed_seconds


@dataclass(frozen=True)
class BenchmarkSummary:
    environment_count: int
    cpu_elapsed_seconds: float | None
    gpu_elapsed_seconds: float | None
    cpu_steps_per_second: float | None
    gpu_steps_per_second: float | None
    speedup: float | None
    cpu_status: str
    gpu_status: str
    cpu_reason: str
    gpu_reason: str


def action_tape(num_envs: int) -> torch.Tensor:
    """Prepared CPU tape: hold each direction for 8 ticks, phase-shift by lane."""
    lanes = torch.arange(num_envs, dtype=torch.int64, device="cpu")
    ticks = torch.arange(ACTION_PERIOD, dtype=torch.int64, device="cpu")
    return ((ticks[:, None] // 8 + lanes[None, :]) % 9).contiguous()


def summarize(
    count: int, plan: BenchmarkConfig, measurements: list[Measurement],
    reasons: dict[str, str],
) -> BenchmarkSummary:
    durations = {}
    for backend in ("cpu", "cuda"):
        values = [m.elapsed_seconds for m in measurements
                  if m.environment_count == count and m.backend == backend]
        durations[backend] = median(values) if len(values) == plan.repeats and not reasons[backend] else None
    cpu, gpu = durations["cpu"], durations["cuda"]
    transitions = count * plan.measured_batch_steps
    return BenchmarkSummary(
        count, cpu, gpu,
        None if cpu is None else transitions / cpu,
        None if gpu is None else transitions / gpu,
        None if cpu is None or gpu is None else cpu / gpu,
        "ok" if cpu is not None else "unavailable",
        "ok" if gpu is not None else "unavailable",
        reasons["cpu"], reasons["cuda"],
    )


def _verify_pair(cpu, cuda, cpu_actions, cuda_actions) -> None:
    """Untimed deterministic preflight; transfer only at this test boundary."""
    cpu.reset(0)
    cuda.reset(0)
    for timestep in range(16):
        a = cpu.step(cpu_actions[timestep])
        b = cuda.step(cuda_actions[timestep])
        for spec in cpu.layout.step_fields:
            torch.testing.assert_close(
                getattr(a, spec.name), getattr(b, spec.name).cpu(),
                rtol=1e-5, atol=2e-5,
            )



def _capacity_error(error: BaseException) -> bool:
    if isinstance(error, (torch.OutOfMemoryError, MemoryError)):
        return True
    message = str(error).lower()
    return isinstance(error, RuntimeError) and "defaultcpuallocator" in message and any(
        text in message for text in ("not enough memory", "can't allocate memory", "out of memory")
    )

def benchmark_count(
    config: EnvironmentConfig, count: int, plan: BenchmarkConfig,
    *, seed: int = 0, device_index: int = 0,
) -> tuple[BenchmarkSummary, list[Measurement]]:
    """Persistent setup and action uploads occur outside timed blocks."""
    integer("seed", seed)
    if seed > 2**63 - 1:
        raise ValueError("seed must be <= 2**63 - 1")
    integer("environment count", count, minimum=1)
    integer("device_index", device_index)
    # Singleton pools guarantee equivalent reset workloads without RNG parity.
    if len(config.map.start_pool) != 1 or len(config.map.target_pool) != 1:
        raise ValueError("benchmark requires singleton start/target pools for paired resets")
    environments = {"cpu": None, "cuda": None}
    tapes = {"cpu": None, "cuda": None}
    reasons = {"cpu": "", "cuda": ""}
    raw = []
    previous_threads = torch.get_num_threads()
    try:
        if plan.cpu_threads is not None:
            torch.set_num_threads(plan.cpu_threads)
        for backend in ("cpu", "cuda"):
            try:
                if backend == "cpu":
                    environments[backend] = CPUEnvironment(config, count, seed=seed)
                    tapes[backend] = action_tape(count)
                else:
                    environments[backend] = CUDAEnvironment(
                        config, count, seed=seed, device_index=device_index
                    )
                    # Exactly one action-tape upload per backend/count setup.
                    tapes[backend] = action_tape(count).to(environments[backend].device)
            except (RuntimeError, MemoryError) as error:
                if not isinstance(error, DeviceUnavailableError) and not _capacity_error(error):
                    raise
                reasons[backend] = f"{type(error).__name__}: {error}"
                if environments[backend] is not None:
                    environments[backend].close()
                environments[backend] = None
                tapes[backend] = None
                if backend == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if environments["cpu"] is not None and environments["cuda"] is not None:
            try:
                _verify_pair(environments["cpu"], environments["cuda"], tapes["cpu"], tapes["cuda"])
            except (RuntimeError, MemoryError) as error:
                if not _capacity_error(error):
                    raise
                # Pair validation itself must fit before reporting either timing.
                for backend in ("cpu", "cuda"):
                    reasons[backend] = f"parity preflight could not fit: {type(error).__name__}: {error}"
                    environments[backend].close()
                    environments[backend] = None
                    tapes[backend] = None
                torch.cuda.empty_cache()
        with torch.inference_mode():
            for repeat in range(plan.repeats):
                order = ("cpu", "cuda") if repeat % 2 == 0 else ("cuda", "cpu")
                for backend in order:
                    environment, tape = environments[backend], tapes[backend]
                    if environment is None:
                        continue
                    try:
                        environment.reset(seed)
                        run_steps(environment, tape, plan.warmup_batch_steps)
                        # Restore equivalent initial state after warmup, outside timing.
                        environment.reset(seed)
                        elapsed = timed_steps(environment, tape, plan.measured_batch_steps)
                        raw.append(Measurement(
                            count, backend, repeat, plan.measured_batch_steps,
                            count * plan.measured_batch_steps, elapsed,
                        ))
                    except (RuntimeError, MemoryError) as error:
                        if not _capacity_error(error):
                            raise
                        reasons[backend] = f"{type(error).__name__}: {error}"
                        environment.close()
                        environments[backend] = None
                        tapes[backend] = None
                        if backend == "cuda":
                            torch.cuda.empty_cache()
        return summarize(count, plan, raw, reasons), raw
    finally:
        for environment in environments.values():
            if environment is not None:
                environment.close()
        if plan.cpu_threads is not None:
            torch.set_num_threads(previous_threads)


def measurement_dict(measurement: Measurement) -> dict:
    return {**asdict(measurement), "environment_steps_per_second": measurement.steps_per_second}
