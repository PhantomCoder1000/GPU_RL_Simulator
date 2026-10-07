"""CUDA-primary smoke training. No silent CPU fallback."""

import argparse
import json
from pathlib import Path

from gpu_robot_platform.application.presentation_config import presentation_config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--rollout-length", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--save", type=Path, default=Path("models/ppo_smoke.pt"))
    parser.add_argument("--load", type=Path)
    args = parser.parse_args(argv)
    if args.updates < 1 or args.eval_episodes < 1:
        parser.error("updates and eval-episodes must be positive")
    environment = evaluation_environment = None
    try:
        from gpu_robot_platform.environments.cuda_env import CUDAEnvironment
        from gpu_robot_platform.rl.checkpoint import load_model, save_model
        from gpu_robot_platform.rl.evaluation import evaluate
        from gpu_robot_platform.rl.trainer import PPOTrainer
        config = presentation_config(
            args.num_envs, rollout_length=args.rollout_length, epochs=args.epochs,
            minibatch_size=args.minibatch_size, learning_rate=args.learning_rate,
            updates=args.updates, seed=args.seed, device_index=args.device_index,
        )
        environment = CUDAEnvironment(
            config.environment, config.num_envs, seed=config.seed,
            device_index=args.device_index,
        )
        model = load_model(args.load, environment.device) if args.load else None
        trainer = PPOTrainer(environment, config.ppo, seed=config.seed, model=model)
        for _ in range(args.updates):
            print(json.dumps(trainer.update(), sort_keys=True), flush=True)
        save_model(trainer.model, args.save, steps=trainer.total_steps)
        evaluation_environment = CUDAEnvironment(
            config.environment, args.eval_episodes, seed=args.seed + 123,
            device_index=args.device_index,
        )
        print(json.dumps({"evaluation": evaluate(
            trainer.model, evaluation_environment, seed=args.seed + 123,
        ), "checkpoint": str(args.save)}), flush=True)
        return 0
    except KeyboardInterrupt:
        print("Training interrupted.", flush=True)
        return 130
    except Exception as error:
        print(f"Training failed: {type(error).__name__}: {error}", flush=True)
        return 1
    finally:
        for env in (environment, evaluation_environment):
            if env is not None:
                env.close()
