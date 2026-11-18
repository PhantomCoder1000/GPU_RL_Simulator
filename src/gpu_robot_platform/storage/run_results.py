"""Per-run research records. Called at reporting boundaries, never by step()."""

import csv
import json
import platform
import sys
import time
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from gpu_robot_platform.config.codec import config_to_dict
from gpu_robot_platform.utils.paths import ProjectPaths

TRAINING_FIELDS = (
    "steps", "updates", "elapsed_seconds", "episodes", "successful_episodes",
    "average_reward", "success_rate", "average_episode_length", "collision_rate",
    "truncation_rate", "interval_episodes", "interval_average_reward",
    "interval_success_rate", "interval_average_episode_length",
    "interval_collision_rate", "interval_truncation_rate",
    "loss", "policy_loss", "value_loss", "entropy", "optimizer_steps",
    "route_success_rate", "average_destinations_reached", "destination_completion_rate",
    "interval_route_success_rate", "interval_average_destinations_reached", "interval_destination_completion_rate",
)
EVALUATION_FIELDS = (
    "steps", "update", "elapsed_seconds", "evaluation_seconds", "episodes",
    "successful_episodes", "average_reward", "success_rate", "average_episode_length",
    "collision_rate", "truncation_rate", "deterministic", "eval_seed",
    "balanced_resets", "saved_best",
    "route_success_rate", "average_destinations_reached", "destination_completion_rate",
)


TEAM_FIELDS = ('team_success_rate', 'robot_1_completion_rate', 'robot_2_completion_rate', 'robot_1_average_destinations_reached', 'robot_2_average_destinations_reached', 'robot_robot_collisions', 'obstacle_boundary_collisions', 'robot_robot_collision_rate', 'obstacle_boundary_collision_rate', 'timeouts', 'world_transitions', 'robot_transitions', 'robots_per_world')
TRAINING_FIELDS += TEAM_FIELDS + tuple("interval_" + key for key in TEAM_FIELDS if key not in ("world_transitions", "robot_transitions", "robots_per_world"))
EVALUATION_FIELDS += TEAM_FIELDS + ("evaluation_layouts_available", "evaluation_unique_layouts", "evaluation_layout_ids", "evaluation_distribution")

def _json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class RunResults:
    """Unique output, durable CSV rows, terminal summary and static scientific plots."""

    def __init__(self, root, config, device, *, origin, fresh_policy, output=None):
        if output is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            self.directory = ProjectPaths(Path(root)).create_run_directory(
                ("stage3_" if config.environment.team else "stage2_" if config.environment.route else "stage1_") + stamp + "_" + uuid4().hex[:6],
            )
        else:
            self.directory = Path(output).resolve()
            self.directory.mkdir(parents=True, exist_ok=False)
        import torch

        self.started = time.perf_counter()
        self.training = []
        self.evaluations = []
        self.finished = False
        self.metadata = {
            "format_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
            "origin": origin, "fresh_policy": fresh_policy,
            "scenario": config.environment.map.name,
            "task_id": "two-robot-team-v1" if config.environment.team else "ordered-route-v1" if config.environment.route else "single-destination-v1",
            "route": ({"ordered_destinations": [[p.x, p.y] for p in config.environment.route.destinations],
                       "count": len(config.environment.route.destinations)} if config.environment.route else None),
            "observation_layout": config.environment.observations.layout_id,
            "configuration": config_to_dict(config),
            "robots_per_world": 2 if config.environment.team else 1,
            "parallel_world_count": config.num_envs,
            "action_layout": "int64 [world, robot], nine compass/hold actions per robot" if config.environment.team else "int64 [world], nine actions",
            "observation_shape": [config.num_envs, 2, config.environment.observations.dimension] if config.environment.team else [config.num_envs, config.environment.observations.dimension],
            "layout_sampling": ({"layout_count": len(config.environment.episode_layouts),
                "training_ids": [0, (len(config.environment.episode_layouts)-len(config.environment.episode_layouts)//4)-1],
                "evaluation_ids": [(len(config.environment.episode_layouts)-len(config.environment.episode_layouts)//4), len(config.environment.episode_layouts)-1],
                "selection": "seeded uniform reset selection excluding immediate repeats; per world",
                "geometry": "complete validated layout bank stored in configuration.episode_layouts"}
                if config.environment.episode_layouts else None),
            "evaluation_coverage": (f"held-out final quarter of {len(config.environment.episode_layouts)} validated layouts; deterministic policy"
                                    if config.environment.episode_layouts else "repeated identical two-robot starts/routes and one obstacle reset phase; no held-out coverage"
                                    if config.environment.team else "configured reset pools and one obstacle reset phase"),
            "execution_device": str(device), "python": sys.version,
            "platform": platform.platform(), "pytorch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else None,
            "cpu_threads": torch.get_num_threads(),
            "timing_scope": "training, reporting, evaluation and checkpoint I/O after run setup; not an environment-only benchmark",
            "metric_definitions": {
                "steps": "world transitions (N per batched step); never interchangeable with robot samples",
                "world_transitions": "N per batched training step, or summed first-episode lengths for evaluation",
                "robot_transitions": "active-before-step robot samples; completed robots excluded; at most twice world transitions",
                "team_success_rate": "both robots completed their routes without a collision / ended worlds",
                "robot_completion_rate": "robot route complete at world end / ended worlds, including unsuccessful worlds",
                "robot_robot_collisions": "one swept unordered pair event per colliding world; no self-pairs or duplication",
                "obstacle_boundary_collisions": "worlds with any robot-obstacle/boundary contact; may overlap a pair event",
                "team_reward": "world episode reward is sum of both robots' rewards; inactive robots receive zero",
                "timeouts": "worlds ending at the shared time limit without termination",
                "training": "sampled-policy completed episodes; unprefixed averages are cumulative per run",
                "interval": "completed episodes since the preceding completed PPO update",
                "evaluation": "first completed episode per lane, deterministic argmax; same configured map",
                "rates": "fractions in [0,1]; plots show success as percent",
                "empty_interval": "missing averages are empty CSV cells, not fabricated zeroes",
                "route_success_rate": "complete ordered routes / completed episodes; identical to success_rate in route mode",
                "average_destinations_reached": "ordered destinations completed / completed episodes, including failed and timed-out routes",
                "destination_completion_rate": "average destinations reached / configured route count; not route success",
                "evaluation_budget": "balanced pairs repeat the configured start/target combinations, not held-out maps",
            },
        }
        _json(self.directory / "metadata.json", self.metadata)
        for name, fields in (("training.csv", TRAINING_FIELDS), ("evaluation.csv", EVALUATION_FIELDS)):
            with (self.directory / name).open("w", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, fields).writeheader()
        _json(self.directory / "summary.json", {"status": "running", "metadata": "metadata.json"})

    def record(self, record):
        if self.finished:
            raise RuntimeError("cannot append to a finished run")
        kind = record.get("event", "training")
        if kind not in ("training", "evaluation"):
            return
        fields = TRAINING_FIELDS if kind == "training" else EVALUATION_FIELDS
        row = {field: record.get(field) for field in fields}
        row["elapsed_seconds"] = record.get("elapsed_seconds", time.perf_counter() - self.started)
        # Reject NaN/Infinity before persisting any row.
        json.dumps(row, allow_nan=False)
        with (self.directory / (kind + ".csv")).open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fields).writerow(row)
        (self.training if kind == "training" else self.evaluations).append(row)

    def finish(self, status, model=None, *, validation=None, error=None, collected_steps=None):
        from gpu_robot_platform.rl.checkpoint import save_model

        if self.finished:
            return self.summary
        completed_steps = self.training[-1]["steps"] if self.training else 0
        collected_steps = completed_steps if collected_steps is None else collected_steps
        checkpoint = None
        if model is not None:
            self.metadata["policy_architecture"] = {
                "type": "shared actor/critic MLP", "hidden_layers": [model.hidden_size, model.hidden_size],
                "activation": "tanh", "observation_dim": model.observation_dim,
                "action_count": model.action_count, "policy": "categorical",
                "coordinate_spec": model.coordinate_spec,
            }
            _json(self.directory / "metadata.json", self.metadata)
            checkpoint = "policy_final.pt"
            save_model(model, self.directory / checkpoint, steps=collected_steps)
        if validation and validation.get("best_policy"):
            original = Path(validation["best_policy"]).resolve()
            destination = self.directory / "policy_best.pt"
            if original != destination.resolve():
                shutil.copyfile(original, destination)
        summary = {
            "status": status, "origin": self.metadata["origin"],
            "scenario": self.metadata["scenario"], "fresh_policy": self.metadata["fresh_policy"],
            "elapsed_seconds": time.perf_counter() - self.started,
            "training_rows": len(self.training), "evaluation_rows": len(self.evaluations),
            "completed_update_transitions": completed_steps,
            "collected_transitions": collected_steps,
            "last_training": self.training[-1] if self.training else None,
            "last_evaluation": self.evaluations[-1] if self.evaluations else None,
            "policy_final": checkpoint, "validation": validation, "error": error,
            "policy_may_include_partial_update": status in ("stopped", "interrupted", "error"),
            "graphs": [],
        }
        # Save the measurements before plotting so errors never discard the run.
        _json(self.directory / "summary.json", summary)
        try:
            summary["graphs"] = self._plot()
        except Exception as plot_error:
            summary["plot_error"] = f"{type(plot_error).__name__}: {plot_error}"
        _json(self.directory / "summary.json", summary)
        self.finished, self.summary = True, summary
        return summary

    def _plot(self):
        from gpu_robot_platform.visualization.learning_curves import render_learning_curves

        return render_learning_curves(self.directory)
