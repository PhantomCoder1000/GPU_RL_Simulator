"""Periodic learning validation; real evaluation decides the best policy."""

import json
import math
import time
from pathlib import Path

from gpu_robot_platform.rl.checkpoint import load_model, save_model
from gpu_robot_platform.rl.evaluation import evaluate


def evaluation_score(metrics):
    """Prioritize true goal success, then reward, then shorter episodes."""
    success = float(metrics["success_rate"])
    reward = float(metrics["average_reward"])
    length = float(metrics["average_episode_length"])
    if not (all(math.isfinite(value) for value in (success, reward, length))
            and 0 <= success <= 1 and length > 0):
        raise ValueError("invalid evaluation metrics")
    return success, reward, -length


def _emit_json(record):
    print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)


def train_with_validation(
    trainer, evaluation_environment, *, updates, eval_interval, best_path,
    eval_seed=123, balanced_resets=True, threshold=0.8,
    sustained_evaluations=3, stop_on_target=False, configuration=None,
    emit=_emit_json, results=None,
):
    """No demonstrations, action hints or success overrides enter training.

    An update-zero baseline exposes the untrained policy's actual behavior.
    Evaluation uses separate environment state and private reset RNG.
    """
    if min(updates, eval_interval, sustained_evaluations) < 1:
        raise ValueError("validation counts must be positive")
    if not 0 < threshold <= 1:
        raise ValueError("validation threshold must be in (0,1]")
    best_path = Path(best_path)
    started = time.perf_counter()
    history = []
    best_score = None
    best_metrics = None
    best_update = 0
    best_steps = 0
    streak = 0

    def publish(record):
        if results is not None:
            results.record(record)
        emit(record)

    def measure():
        nonlocal best_score, best_metrics, best_update, best_steps
        measured_at = time.perf_counter()
        metrics = evaluate(
            trainer.model, evaluation_environment, seed=eval_seed,
            balanced_resets=balanced_resets,
        )
        evaluation_seconds = time.perf_counter() - measured_at
        score = evaluation_score(metrics)
        is_best = best_score is None or score > best_score
        if is_best:
            save_model(trainer.model, best_path, steps=trainer.total_steps)
            best_score = score
            best_metrics = dict(metrics)
            best_update, best_steps = trainer.updates, trainer.total_steps
        record = {
            "event": "evaluation", "update": trainer.updates,
            "steps": trainer.total_steps, "deterministic": True,
            "balanced_resets": balanced_resets, "eval_seed": eval_seed,
            **metrics, "saved_best": is_best,
            "evaluation_seconds": evaluation_seconds,
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(record)
        publish(record)
        return metrics

    baseline = measure()
    final_metrics = baseline
    for update_index in range(1, updates + 1):
        report = trainer.update()
        if report is None:
            raise RuntimeError("validation training was cancelled")
        publish({
            "event": "training", **report,
            "elapsed_seconds": time.perf_counter() - started,
        })
        if update_index % eval_interval == 0 or update_index == updates:
            final_metrics = measure()
            streak = streak + 1 if final_metrics["success_rate"] >= threshold else 0
            if (stop_on_target and streak >= sustained_evaluations
                    and best_metrics["success_rate"] > baseline["success_rate"]):
                break

    # Validate the actual saved file, rather than only the in-memory final model.
    saved_model = load_model(best_path, trainer.device)
    verified_best = evaluate(
        saved_model, evaluation_environment, seed=eval_seed,
        balanced_resets=balanced_resets,
    )
    if not all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5) for a, b in zip(
        evaluation_score(verified_best), best_score,
    )):
        raise RuntimeError("saved best policy does not reproduce its evaluation")
    improved = verified_best["success_rate"] > baseline["success_rate"]
    summary = {
        "event": "validation_result", "format_version": 1,
        "scope": "headless PPO training/evaluation/checkpoint I/O; excludes initial setup and GUI",
        "device": str(trainer.device), "configuration": configuration,
        "baseline": baseline, "final_evaluation": final_metrics,
        "best_evaluation": verified_best, "best_update": best_update,
        "best_steps": best_steps, "best_policy": str(best_path),
        "updates_completed": trainer.updates, "steps": trainer.total_steps,
        "threshold": threshold, "target_met": verified_best["success_rate"] >= threshold,
        "learning_improved": improved,
        "success_improvement": verified_best["success_rate"] - baseline["success_rate"],
        "sustained_target_met": streak >= sustained_evaluations,
        "validation_passed": improved and verified_best["success_rate"] >= threshold,
        "elapsed_seconds": time.perf_counter() - started,
        "evaluation_history": history,
    }
    summary_path = best_path.with_suffix(best_path.suffix + ".validation.json")
    summary["summary_path"] = str(summary_path)
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    publish({key: value for key, value in summary.items()
          if key not in ("evaluation_history", "configuration")})
    return summary
