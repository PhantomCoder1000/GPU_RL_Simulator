"""Windows spawn worker owns CUDA; bounded CPU-only IPC carries display data."""

import queue
import traceback
import time
from pathlib import Path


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
    from gpu_robot_platform.rl.checkpoint import load_model, save_model, check_model_compatibility
    from gpu_robot_platform.rl.evaluation import evaluate
    from gpu_robot_platform.rl.validation import evaluation_score
    from gpu_robot_platform.storage.run_results import RunResults
    from gpu_robot_platform.rl.trainer import PPOTrainer
    from gpu_robot_platform.utils.device import resolve_device
    from gpu_robot_platform.config.schema import DeviceConfig

    from gpu_robot_platform.application.playback import PolicyPlayback

    model = None
    playback = None
    next_playback = 0.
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
            command = commands.get(timeout=0.025 if playback is not None else 0.1)
        except queue.Empty:
            if playback is not None:
                if stop.is_set():
                    playback.close()
                    playback = None
                    events.put({"kind": "playback_stopped", "run_id": run_id})
                elif time.monotonic() >= next_playback:
                    try:
                        index = max(0, min(int(selections.value), playback.environment.num_envs - 1))
                        payload = playback.advance(index)
                        payload["run_id"] = run_id
                        put_latest(previews, payload)
                        next_playback = time.monotonic() + playback.interval_seconds
                    except Exception as error:
                        playback.close()
                        playback = None
                        events.put({"kind": "error", "run_id": run_id,
                                    "message": f"Playback failed: {type(error).__name__}: {error}"})
            continue
        kind = command["kind"]
        if kind in ("start", "reset", "load") and playback is not None:
            playback.close()
            playback = None
        environment = None
        trainer = None
        candidate = None
        results = evaluation_environment = None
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
                check_model_compatibility(candidate, expected_dimension,
                                          command.get("observation_layout", "navigation-static-v1"))
                model = candidate
                last_steps = 0
                events.put({"kind": "loaded", "path": command["path"]})
                if command.get("config") is not None:
                    config = command["config"]
                    run_id = command.get("run_id", run_id)
                    replay_env = CUDAEnvironment(config.environment, config.num_envs,
                        seed=config.seed + 991, device_index=config.device.index)
                    playback = PolicyPlayback(replay_env, model, last_steps,
                        seed=config.seed + 991, source="loaded policy")
                    next_playback = 0.
                    events.put({"kind": "playback_started", "run_id": run_id,
                                "policy_source": "loaded policy"})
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
                results = RunResults(Path(__file__).resolve().parents[3], config, device,
                                     origin="gui", fresh_policy=model is None,
                                     output=command.get("output_directory"))
                model = trainer.model
                evaluation_environment = CUDAEnvironment(
                    config.environment, config.evaluation.episodes, seed=config.seed + 123,
                    device_index=config.device.index,
                )
                best_score = best_metrics = None
                best_steps = 0
                last_evaluation_update = -1

                def measure_policy():
                    nonlocal best_score, best_metrics, best_steps, last_evaluation_update
                    measured_at = time.perf_counter()
                    measured = evaluate(model, evaluation_environment, seed=config.seed + 123,
                                        balanced_resets=True)
                    evaluation_seconds = time.perf_counter() - measured_at
                    score = evaluation_score(measured)
                    is_best = best_score is None or score > best_score
                    if is_best:
                        save_model(model, results.directory / "policy_best.pt", steps=trainer.total_steps)
                        best_score, best_metrics, best_steps = score, measured, trainer.total_steps
                    results.record({"event": "evaluation", "steps": trainer.total_steps,
                                    "update": trainer.updates, "deterministic": True,
                                    "eval_seed": config.seed + 123, "balanced_resets": True,
                                    "evaluation_seconds": evaluation_seconds,
                                    "saved_best": is_best, **measured})
                    events.put({"kind": "evaluation", "run_id": run_id,
                                "metrics": measured, "best_metrics": best_metrics})
                    last_evaluation_update = trainer.updates

                events.put({"kind": "started", "num_envs": config.num_envs, "run_id": run_id,
                            "results_directory": str(results.directory)})
                preview(trainer)
                if not cancelled():
                    measure_policy()
                while trainer.total_steps < config.ppo.total_transitions and not cancelled():
                    report = trainer.update(cancelled, preview)
                    if report is None:
                        break
                    last_steps = trainer.total_steps
                    report["run_id"] = run_id
                    results.record({"event": "training", **report})
                    put_latest(metrics, report)
                    preview(trainer)
                    if trainer.updates % config.evaluation.interval_updates == 0 and not cancelled():
                        measure_policy()
                # Retain learned weights for Save or another Start; a new Start
                # creates fresh optimizer state and per-run statistics.
                last_steps = trainer.total_steps
                if not cancelled() and last_evaluation_update != trainer.updates:
                    measure_policy()
                status = "stopped" if cancelled() else "finished"
                saved = results.finish(status, model, validation={"best_evaluation": best_metrics},
                                       collected_steps=trainer.total_steps)
                events.put({
                    "kind": status, "results_directory": str(results.directory),
                    "plot_error": saved.get("plot_error"),
                    "steps": last_steps, "run_id": run_id,
                    "best_evaluation": best_metrics,
                })
                if status == "finished" and not cancelled():
                    # Training artifacts are saved before inference begins.
                    model = load_model(results.directory / "policy_best.pt", device)
                    last_steps = best_steps
                    replay_env = CUDAEnvironment(config.environment, config.num_envs,
                        seed=config.seed + 991, device_index=config.device.index)
                    playback = PolicyPlayback(replay_env, model, trainer.total_steps,
                        seed=config.seed + 991, source="best saved policy")
                    next_playback = 0.
                    events.put({"kind": "playback_started", "run_id": run_id,
                                "policy_source": "best saved policy"})
        except Exception as error:
            results_error = None
            if results is not None and not results.finished:
                try:
                    results.finish("error", model, error=f"{type(error).__name__}: {error}",
                                   collected_steps=trainer.total_steps if trainer else None)
                except Exception as storage_error:
                    results_error = f"Results finalization also failed: {storage_error}"
            events.put({
                "kind": "error", "message": f"{type(error).__name__}: {error}",
                "results_directory": str(results.directory) if results else None,
                "results_error": results_error,
                "traceback": traceback.format_exc(),
            })
        finally:
            if environment is not None:
                environment.close()
            if evaluation_environment is not None:
                evaluation_environment.close()
            trainer = None  # Release old rollout/optimizer before the next allocation.
            candidate = None  # Do not retain a second reference to a loaded policy.
    if playback is not None:
        playback.close()
    events.put({"kind": "closed"})
