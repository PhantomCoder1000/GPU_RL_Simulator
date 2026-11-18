"""CUDA smoke training or fresh, periodically evaluated learning validation."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from gpu_robot_platform.application.presentation_config import (
    presentation_config, presentation_environment, dynamic_presentation_environment,
    route_presentation_environment, team_presentation_environment,
)
from gpu_robot_platform.config.codec import config_to_dict, load_config
from gpu_robot_platform.config.schema import Backend, DeviceConfig, RunPurpose


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Strict experiment JSON; enables validation")
    parser.add_argument("--scenario", choices=("static", "dynamic", "route", "team"), help="Override the navigation scenario")
    parser.add_argument("--output", type=Path, help="New run directory; existing directories are rejected")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--rollout-length", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--minibatch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device-index", type=int)
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--eval-interval", type=int, help="PPO updates between evaluations")
    parser.add_argument("--balanced-evaluation", action="store_true")
    parser.add_argument("--stop-on-target", action="store_true",
                        help="Stop after sustained evaluation success and improvement")
    parser.add_argument("--save-best", type=Path, help="Validation policy checkpoint")
    parser.add_argument("--save", type=Path, help="Smoke checkpoint or validation best path")
    parser.add_argument("--load", type=Path, help="Smoke continuation only; validation is fresh")
    return parser


def build_training_config(args):
    validation = bool(
        args.config or args.eval_interval is not None or args.save_best
        or args.balanced_evaluation or args.stop_on_target
    )
    if validation and args.load:
        raise ValueError("learning validation starts from scratch; omit --load")
    if args.eval_interval is not None and args.eval_interval < 1:
        raise ValueError("eval-interval must be positive")

    def selected(value, default):
        return default if value is None else value

    if args.config:
        base = load_config(args.config)
    else:
        base = presentation_config(
            selected(args.num_envs, 256),
            rollout_length=selected(args.rollout_length, 64 if validation else 32),
            epochs=selected(args.epochs, 4 if validation else 2),
            minibatch_size=selected(args.minibatch_size, 1024 if validation else 512),
            learning_rate=selected(args.learning_rate, 0.0003),
            updates=selected(args.updates, 512 if validation else 2),
            seed=selected(args.seed, 0), device_index=selected(args.device_index, 0),
        )
    if base.purpose is not RunPurpose.TRAINING or base.device.backend is not Backend.CUDA:
        raise ValueError("PPO commands require a CUDA training configuration")
    if args.scenario:
        factories = {"static": presentation_environment, "dynamic": dynamic_presentation_environment,
                     "route": route_presentation_environment, "team": team_presentation_environment}
        from gpu_robot_platform.environments.scenario_layouts import varied_environment
        base = replace(base, environment=varied_environment(args.scenario))
    count = selected(args.num_envs, base.num_envs)
    horizon = selected(args.rollout_length, base.ppo.rollout_horizon)
    if count < 1 or horizon < 1:
        raise ValueError("num-envs and rollout-length must be positive")
    batch = count * horizon
    updates = selected(args.updates, (base.ppo.total_transitions + batch - 1) // batch)
    if updates < 1:
        raise ValueError("updates must be positive")
    episodes = selected(args.eval_episodes, base.evaluation.episodes if validation else 8)
    config = replace(
        base, num_envs=count, seed=selected(args.seed, base.seed),
        device=DeviceConfig(index=selected(args.device_index, base.device.index)),
        ppo=replace(
            base.ppo, rollout_horizon=horizon,
            epochs=selected(args.epochs, base.ppo.epochs),
            minibatch_size=min(selected(args.minibatch_size, base.ppo.minibatch_size), batch),
            learning_rate=selected(args.learning_rate, base.ppo.learning_rate),
            total_transitions=batch * updates,
        ),
        evaluation=replace(
            base.evaluation, episodes=episodes,
            interval_updates=selected(args.eval_interval, base.evaluation.interval_updates),
        ),
    )
    if args.balanced_evaluation:
        pairs = len(config.environment.episode_layouts)//4 if config.environment.episode_layouts else 1 if config.environment.team else len(config.environment.map.start_pool) * (1 if config.environment.route
                                                        else len(config.environment.map.target_pool))
        if config.evaluation.episodes % pairs:
            raise ValueError("balanced eval-episodes must be a multiple of reset-pair count")
    return config, updates, validation


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config, updates, validation = build_training_config(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    environment = evaluation_environment = trainer = results = None
    try:
        import torch

        from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
        from gpu_robot_platform.rl.checkpoint import load_model, save_model
        from gpu_robot_platform.rl.evaluation import evaluate
        from gpu_robot_platform.rl.trainer import PPOTrainer
        from gpu_robot_platform.storage.run_results import RunResults

        environment = CUDAEnvironment(
            config.environment, config.num_envs, seed=config.seed,
            device_index=config.device.index,
        )
        model = load_model(args.load, environment.device) if args.load else None
        trainer = PPOTrainer(environment, config.ppo, seed=config.seed, model=model)
        results = RunResults(Path(__file__).resolve().parents[3], config, trainer.device,
                             origin="headless-validation" if validation else "headless-smoke",
                             fresh_policy=not bool(args.load), output=args.output)
        print(json.dumps({"event": "results_directory", "path": str(results.directory)}), flush=True)
        evaluation_environment = CUDAEnvironment(
            config.environment, config.evaluation.episodes, seed=config.seed + 123,
            device_index=config.device.index,
        )
        if validation:
            from gpu_robot_platform.rl.validation import train_with_validation
            print(json.dumps({
                "event": "configuration", "configuration": config_to_dict(config),
                "gpu": torch.cuda.get_device_name(environment.device),
                "fresh_policy": True,
            }, allow_nan=False), flush=True)
            result = train_with_validation(
                trainer, evaluation_environment, updates=updates,
                eval_interval=config.evaluation.interval_updates,
                best_path=args.save_best or args.save or results.directory / "policy_best.pt",
                eval_seed=config.seed + 123, balanced_resets=args.balanced_evaluation,
                threshold=config.evaluation.success_threshold,
                sustained_evaluations=config.evaluation.sustained_evaluations,
                stop_on_target=args.stop_on_target, configuration=config_to_dict(config),
                results=results,
            )
            saved = results.finish("finished", trainer.model, validation=result)
            if "plot_error" in saved:
                raise RuntimeError(saved["plot_error"])
            # A missed target is a reported learning outcome, not a fabricated pass.
            return 0 if result["validation_passed"] else 2
        for _ in range(updates):
            record = {"event": "training", **trainer.update()}
            results.record(record)
            print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)
        checkpoint = args.save or results.directory / "policy_final.pt"
        save_model(trainer.model, checkpoint, steps=trainer.total_steps)
        measured = evaluate(trainer.model, evaluation_environment, seed=config.seed + 123)
        # A smoke run has one evaluated policy, which is its best measured policy.
        if config.environment.team:
            save_model(trainer.model, results.directory / "policy_best.pt", steps=trainer.total_steps)
        results.record({"event": "evaluation", "steps": trainer.total_steps,
                        "update": trainer.updates, "deterministic": True,
                        "eval_seed": config.seed + 123, "balanced_resets": False, **measured})
        saved = results.finish("finished", trainer.model)
        if "plot_error" in saved:
            raise RuntimeError(saved["plot_error"])
        print(json.dumps({
            "evaluation": measured, "checkpoint": str(checkpoint),
        }, allow_nan=False), flush=True)
        return 0
    except KeyboardInterrupt:
        if results is not None:
            results.finish("interrupted", trainer.model if trainer else None,
                           collected_steps=trainer.total_steps if trainer else None)
        print("Training interrupted.", flush=True)
        return 130
    except Exception as error:
        if results is not None and not results.finished:
            results.finish("error", trainer.model if trainer else None, error=str(error),
                           collected_steps=trainer.total_steps if trainer else None)
        print(f"Training failed: {type(error).__name__}: {error}", flush=True)
        return 1
    finally:
        for env in (environment, evaluation_environment):
            if env is not None:
                env.close()
