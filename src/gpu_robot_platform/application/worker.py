"""Windows spawn worker owns CUDA; bounded CPU-only IPC carries display data."""

import queue
import traceback


def put_latest(channel, payload):
    """Drop obsolete presentation data rather than blocking compute."""
    try:
        channel.put_nowait(payload)
        return
    except queue.Full:
        pass
    try:
        channel.get_nowait()
    except queue.Empty:
        pass
    try:
        channel.put_nowait(payload)
    except queue.Full:
        pass


def compute_worker(commands, events, metrics, previews, selections, stop, shutdown):
    # Importing this module in the GUI process does not initialize CUDA.
    import torch

    from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
    from gpu_robot_platform.rl.checkpoint import load_model, save_model
    from gpu_robot_platform.rl.trainer import PPOTrainer
    from gpu_robot_platform.utils.device import resolve_device
    from gpu_robot_platform.config.schema import DeviceConfig

    model = None
    selected = 0
    last_steps = 0
    run_id = 0
    try:
        device = resolve_device(DeviceConfig())
        events.put({
            "kind": "ready", "gpu": torch.cuda.get_device_name(device),
            "cuda": torch.version.cuda,
        })
    except Exception as error:
        events.put({"kind": "unavailable", "message": f"{type(error).__name__}: {error}"})
        return

    def cancelled():
        return stop.is_set() or shutdown.is_set()

    def preview(trainer):
        nonlocal selected
        selected = max(0, min(int(selections.value), trainer.environment.num_envs - 1))
        payload = trainer.preview(selected)
        payload['run_id'] = run_id
        put_latest(previews, payload)

    while not shutdown.is_set():
        try:
            command = commands.get(timeout=0.1)
        except queue.Empty:
            continue
        kind = command["kind"]
        environment = None
        trainer = None
        candidate = None
        try:
            if kind == "reset":
                model = None
                last_steps = 0
                torch.cuda.empty_cache()  # Idle boundary only.
                events.put({"kind": "reset"})
            elif kind == "save":
                if model is None:
                    raise ValueError("train or load a policy before saving")
                save_model(model, command["path"], steps=last_steps)
                events.put({"kind": "saved", "path": command["path"]})
            elif kind == "load":
                candidate = load_model(command["path"], device)
                expected_dimension = command["observation_dim"]
                if candidate.observation_dim != expected_dimension or candidate.action_count != 9:
                    raise ValueError("checkpoint dimensions do not match this map")
                model = candidate
                last_steps = 0
                events.put({"kind": "loaded", "path": command["path"]})
            elif kind == "start":
                config = command["config"]
                run_id = command["run_id"]
                # GUI resets stop before enqueueing start; never clear it here, which
                # would lose a Stop click made while CUDA setup is still in progress.
                environment = CUDAEnvironment(
                    config.environment, config.num_envs, seed=config.seed,
                    device_index=config.device.index,
                )
                trainer = PPOTrainer(
                    environment, config.ppo, seed=config.seed, model=model,
                )
                model = trainer.model
                events.put({"kind": "started", "num_envs": config.num_envs, "run_id": run_id})
                preview(trainer)
                while trainer.total_steps < config.ppo.total_transitions and not cancelled():
                    report = trainer.update(cancelled, preview)
                    if report is None:
                        break
                    last_steps = trainer.total_steps
                    report["run_id"] = run_id
                    put_latest(metrics, report)
                    preview(trainer)
                # Retain learned weights for Save or another Start; a new Start
                # creates fresh optimizer state and per-run statistics.
                last_steps = trainer.total_steps
                events.put({
                    "kind": "stopped" if cancelled() else "finished",
                    "steps": last_steps, "run_id": run_id,
                })
        except Exception as error:
            events.put({
                "kind": "error", "message": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            })
        finally:
            if environment is not None:
                environment.close()
            trainer = None  # Release old rollout/optimizer before the next allocation.
            candidate = None  # Do not retain a second reference to a loaded policy.
    events.put({"kind": "closed"})
