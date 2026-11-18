"""Create a dated local snapshot of results and recorded parameters. No training."""

import csv
import hashlib
import json
import math
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gpu_robot_platform.config.codec import config_from_dict


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)


def number(row, key):
    value = row.get(key)
    return None if value in (None, "") else float(value)


def checkpoint_info(path):
    if not path.exists():
        return {"recorded": False}
    try:
        import torch
        value = torch.load(path, map_location="cpu", weights_only=True)
        return {"recorded": True, **{key: value.get(key) for key in (
            "format_version", "observation_dim", "action_count", "hidden_size",
            "observation_layout", "coordinate_spec", "steps",
        )}}
    except Exception as error:
        return {"recorded": False, "read_error": str(error)}


def record_run(directory):
    metadata, summary = read_json(directory / "metadata.json"), read_json(directory / "summary.json")
    config = metadata["configuration"]
    training, evaluations = read_csv(directory / "training.csv"), read_csv(directory / "evaluation.csv")
    candidate_rows = [r for r in evaluations if r.get("success_rate") not in (None, "")]
    best = max(candidate_rows, key=lambda r: (number(r, "success_rate"), number(r, "average_reward"),
                                             -number(r, "average_episode_length")), default={})
    last = candidate_rows[-1] if candidate_rows else {}
    target = config.get("evaluation", {}).get("success_threshold")
    repeated = config.get("evaluation", {}).get("sustained_evaluations")
    streak = longest = 0
    for row in candidate_rows:
        if number(row, "steps") == 0:
            continue
        streak = streak + 1 if target is not None and number(row, "success_rate") >= target else 0
        longest = max(longest, streak)
    try:
        valid_config = config_from_dict(config)
        config_check, config_error = True, None
    except ValueError as error:
        valid_config, config_check, config_error = None, False, str(error)
    checks = {
        "configuration_valid": config_check,
        "configuration_error": config_error,
        "training_row_count_matches_summary": len(training) == summary.get("training_rows"),
        "evaluation_row_count_matches_summary": len(evaluations) == summary.get("evaluation_rows"),
        "training_steps_monotonic": all(number(a, "steps") <= number(b, "steps") for a, b in zip(training, training[1:])),
        "evaluation_steps_monotonic": all(number(a, "steps") <= number(b, "steps") for a, b in zip(evaluations, evaluations[1:])),
        "recorded_metrics_finite": all(math.isfinite(float(r[k])) for r in training + evaluations
                                       for k in ("steps", "elapsed_seconds", "average_reward", "success_rate",
                                                 "average_episode_length", "collision_rate", "truncation_rate")
                                       if r.get(k) not in (None, "")),
        "evaluation_rates_sum_to_one": all(math.isclose(sum(number(r, k) for k in
                                                        ("success_rate", "collision_rate", "truncation_rate")),
                                                       1.0, abs_tol=1e-6) for r in candidate_rows) if candidate_rows else None,
        "evaluation_success_counts_match_rates": all(math.isclose(
            number(r, "successful_episodes") / number(r, "episodes"), number(r, "success_rate"),
            abs_tol=1e-6) for r in candidate_rows) if candidate_rows else None,
        "evaluation_data_available": bool(candidate_rows),
    }
    policies = {p.name: checkpoint_info(p) for p in directory.glob("*.pt")}
    readable_policies = [p for p in policies.values() if p.get("recorded")]
    checks["all_saved_checkpoints_readable"] = all(p.get("recorded") for p in policies.values()) if policies else None
    if valid_config is not None:
        checks["checkpoint_dimensions_match_configuration"] = all(
            p.get("observation_dim") == valid_config.environment.observations.dimension
            and p.get("action_count") == 9 for p in readable_policies
        ) if readable_policies else None
        checks["checkpoint_layouts_match_configuration"] = all(
            p.get("observation_layout") == valid_config.environment.observations.layout_id
            or (p.get("observation_layout") is None and valid_config.environment.observations.layout_id == "navigation-static-v1")
            for p in readable_policies
        ) if readable_policies else None
        checks["checkpoint_coordinate_frames_match_configuration"] = all(
            p.get("coordinate_spec") == metadata.get("policy_architecture", {}).get("coordinate_spec")
            for p in readable_policies
        ) if readable_policies else None
        if valid_config.environment.route:
            count = len(valid_config.environment.route.destinations)
            route_rows = [r for r in training + evaluations if r.get("average_destinations_reached") not in (None, "")]
            checks["route_counts_fractions_and_success_consistent"] = bool(route_rows) and all(
                0 <= number(r, "average_destinations_reached") <= count
                and math.isclose(number(r, "average_destinations_reached") / count,
                                 number(r, "destination_completion_rate"), abs_tol=1e-6)
                and math.isclose(number(r, "route_success_rate"), number(r, "success_rate"), abs_tol=1e-6)
                for r in route_rows)
        if valid_config.environment.team:
            routes = valid_config.environment.team.routes
            team_rows = [r for r in training + evaluations if r.get("average_destinations_reached") not in (None, "")]
            checks["team_counts_rates_consistent"] = bool(team_rows) and all(
                math.isclose(number(r, "team_success_rate"), number(r, "success_rate"), abs_tol=1e-6)
                and math.isclose(number(r, "average_destinations_reached") / sum(len(route.destinations) for route in routes),
                                 number(r, "destination_completion_rate"), abs_tol=1e-6)
                and all(0 <= number(r, f"robot_{i+1}_completion_rate") <= 1 for i in range(2))
                and math.isclose(sum(number(r, f"robot_{i+1}_average_destinations_reached") for i in range(2)),
                                 number(r, "average_destinations_reached"), abs_tol=1e-6)
                for r in team_rows)
            checks["world_and_active_robot_transition_counts_consistent"] = all(
                0 <= number(r, "robot_transitions") <= 2 * number(r, "world_transitions")
                for r in training + evaluations)
    kind = "integration-test" if config.get("name") == "worker-integration-test" else "training-experiment"
    row = {
        "run_id": directory.name, "kind": kind, "origin": metadata.get("origin"),
        "status": summary.get("status"), "scenario": metadata.get("scenario"),
        "seed": config.get("seed"), "fresh_policy": metadata.get("fresh_policy"),
        "num_envs": config.get("num_envs"), "robots_per_world": metadata.get("robots_per_world", 1), "rollout_length": config.get("ppo", {}).get("rollout_horizon"),
        "learning_rate": config.get("ppo", {}).get("learning_rate"),
        "minibatch_size": config.get("ppo", {}).get("minibatch_size"),
        "ppo_epochs": config.get("ppo", {}).get("epochs"),
        "transitions": training[-1].get("steps") if training else 0,
        "training_rows": len(training), "evaluation_rows": len(evaluations),
        "best_evaluation_success": number(best, "success_rate"),
        "last_evaluation_success": number(last, "success_rate"),
        "last_evaluation_reward": number(last, "average_reward"),
        "last_evaluation_episode_length": number(last, "average_episode_length"),
        "last_evaluation_collision_rate": number(last, "collision_rate"),
        "last_evaluation_timeout_rate": number(last, "truncation_rate"),
        "last_evaluation_team_success": number(last, "team_success_rate"),
        "last_evaluation_robot_1_completion": number(last, "robot_1_completion_rate"),
        "last_evaluation_robot_2_completion": number(last, "robot_2_completion_rate"),
        "last_evaluation_robot_robot_collisions": number(last, "robot_robot_collisions"),
        "last_evaluation_obstacle_boundary_collisions": number(last, "obstacle_boundary_collisions"),
        "destination_count": len(config["environment"]["route"]["destinations"]) if config["environment"].get("route") else None,
        "last_evaluation_destinations_reached": number(last, "average_destinations_reached"),
        "last_evaluation_destination_fraction": number(last, "destination_completion_rate"),
        "success_target": target,
        "target_met_in_recorded_evaluations": number(best, "success_rate") >= target if best and target is not None else None,
        "sustained_target_met": longest >= repeated if repeated is not None else None,
        "path": str(directory.relative_to(ROOT)),
    }
    return row, {
        "result": row, "configuration": config, "observation_layout": metadata.get("observation_layout"),
        "recorded_hardware_software": {key: metadata.get(key) for key in
                                     ("gpu", "execution_device", "python", "platform", "pytorch", "cuda_runtime", "cpu_threads")},
        "metric_definitions": metadata.get("metric_definitions"),
        "checkpoint_metadata": policies, "checks": checks,
        "unrecorded_at_execution": ["source revision/hash", "GPU utilization history", "GPU memory peak",
                                    "GPU temperature/power history", "held-out map or phase generalization"],
        "evaluation_caution": "Repeated reset pairs and repeated seed-0 runs are not independent training seeds.",
    }


def main():
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    destination = ROOT / "experiments" / ("results_snapshot_" + timestamp)
    destination.mkdir(exist_ok=False)
    records, parameters, benchmarks, sources = [], {}, [], {}
    for run in sorted((ROOT / "experiments").iterdir()):
        if not run.is_dir() or not (run / "metadata.json").exists():
            continue
        metadata = read_json(run / "metadata.json")
        if (run / "training.csv").exists():
            row, details = record_run(run)
            records.append(row)
            parameters[run.name] = details
            category = "test_runs" if row["kind"] == "integration-test" else "research_runs"
        else:
            category = "benchmarks"
            if (run / "summary.csv").exists():
                benchmarks.extend({"run_id": run.name, "scope": metadata.get("scope"),
                                   "cpu_threads": metadata.get("cpu_threads"), **r}
                                  for r in read_csv(run / "summary.csv"))
        for file in run.iterdir():
            if file.is_file():
                sources[f"{category}/{run.name}/{file.name}"] = file
    for file in (ROOT / "models").glob("*"):
        if file.is_file():
            sources["saved_models/" + file.name] = file
    for file in (ROOT / "models").glob("*.validation.json"):
        parameters["models/" + file.name] = {"historical_standalone_validation": read_json(file),
                                            "checkpoint_metadata": checkpoint_info(file.with_name(file.name.removesuffix(".validation.json")))}
    # Snapshot NOW, explicitly not presented as the historical source at training time.
    for folder, pattern in (("src", "*.py"), ("tests", "*.py"), ("config", "*.json"),
                            ("docs", "*.md"), ("scripts", "*.py")):
        for file in (ROOT / folder).rglob(pattern):
            sources["current_project_snapshot/" + file.relative_to(ROOT).as_posix()] = file
    for name in ("README.md", "pyproject.toml", "launch_gui.py", "train_ppo.py", "benchmark_env.py"):
        sources["current_project_snapshot/" + name] = ROOT / name
    for file in (ROOT / "logs").glob("stage1_dynamic_cuda_*.jsonl"):
        sources["research_logs/" + file.name] = file
    for file in (ROOT / "logs").glob("stage[23]_*"):
        if file.is_file():
            sources[("stage3_evidence/" if file.name.startswith("stage3_") else "stage2_evidence/") + file.name] = file
    for file in (ROOT / "logs").glob("playback_*"):
        if file.is_file():
            sources["learning_playback_evidence/" + file.name] = file
    for file in (ROOT / "logs").glob("varied_*"):
        if file.is_file():
            sources["varied_layout_evidence/" + file.name] = file
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5)
    info = {
        "captured_utc": datetime.now(timezone.utc).isoformat(), "root": str(ROOT),
        "current_git_revision": completed.stdout.strip() if completed.returncode == 0 else None,
        "source_provenance": "current_project_snapshot captures current uncommitted files, NOT necessarily the exact code used by older runs",
        "no_review_gate": True, "no_new_training_campaign": True,
        "latest_pre_snapshot_test_result": (read_json(ROOT / "logs" / "playback_test_result.json")
                                            if (ROOT / "logs" / "playback_test_result.json").is_file() else
                                            read_json(ROOT / "logs" / "varied_test_result.json")
                                            if (ROOT / "logs" / "varied_test_result.json").is_file() else
                                            read_json(ROOT / "logs" / "stage3_test_result.json")
                                            if (ROOT / "logs" / "stage3_test_result.json").is_file() else
                                            read_json(ROOT / "logs" / "latest_test_result.json")
                                            if (ROOT / "logs" / "latest_test_result.json").is_file() else None),
        "training_experiments": sum(r["kind"] == "training-experiment" for r in records),
        "test_runs": sum(r["kind"] == "integration-test" for r in records),
        "benchmark_rows": len(benchmarks), "archive": "results.zip",
    }
    write_csv(destination / "results_index.csv", records)
    write_csv(destination / "benchmark_index.csv", benchmarks)
    write_json(destination / "parameters_and_checks.json", parameters)
    write_json(destination / "snapshot_info.json", info)
    (destination / "PARAMETERS.md").write_text(
        "# Saved results and parameters\n\n"
        "No faculty-review gate or new training campaign is required by this snapshot.\n"
        "Targets remain recorded honestly; below-target results are retained.\n\n"
        "- results_index.csv: training and clearly labeled test runs, with best/last evaluation separately.\n"
        "- benchmark_index.csv: separate historical environment-only measurements and CPU thread count.\n"
        "- parameters_and_checks.json: complete configurations, checkpoint dimensions, recorded hardware/software and consistency checks.\n"
        "- results.zip: original data, graphs, policy files, historical model results, logs and a current source/configuration snapshot.\n"
        "- manifest.json: SHA-256 hashes and original paths for every archived entry.\n\n"
        "## Parameters retained\n\n"
        "Environment count; seed; fresh/reused policy; world and obstacle geometry; obstacle speeds, directions and bounds; "
        "robot radius, speed and timestep; target radius; episode limit; reward coefficients; observation layout and padding; "
        "PPO rollout length, learning rate, epochs, minibatch, gamma, GAE lambda, clipping, entropy, value coefficient and gradient limit; "
        "evaluation count, interval, seed, balanced-reset flag, success target and sustained-checkpoint requirement; "
        "device and recorded software versions; policy dimensions; cumulative/interval training and deterministic evaluation metrics.\n\n"
        "## Checks recorded\n\n"
        "Configuration validity, CSV row counts, monotonic transition counts, finite metrics, evaluation outcome fractions, "
        "success count/rate agreement, checkpoint dimensions, target attainment and sustained attainment. "
        "These are saved-data consistency checks, not proof of convergence or held-out generalization.\n\n"
        "GPU utilization, temperature/power history and run-time source hashes were not captured in older runs. "
        "They remain explicitly unrecorded. Multiple seed-0 runs are not independent-seed evidence. "
        "The static pilot's approximately 6.57x uses a selected single-thread CPU baseline and is not dynamic PPO speedup.\n",
        encoding="utf-8",
    )
    for file in destination.iterdir():
        sources["index/" + file.name] = file
    manifest = []
    temporary = destination / "results.zip.tmp"
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, file in sorted(sources.items()):
            data = file.read_bytes()
            manifest.append({"entry": name, "original_path": str(file.relative_to(ROOT)),
                             "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            archive.writestr(name, data)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    temporary.replace(destination / "results.zip")
    write_json(destination / "manifest.json", manifest)
    with zipfile.ZipFile(destination / "results.zip") as archive:
        assert archive.testzip() is None
        for entry in manifest:
            assert hashlib.sha256(archive.read(entry["entry"])).hexdigest() == entry["sha256"]
            assert hashlib.sha256((ROOT / entry["original_path"]).read_bytes()).hexdigest() == entry["sha256"], "A source file changed during capture"
    digest = hashlib.sha256((destination / "results.zip").read_bytes()).hexdigest()
    (destination / "archive.sha256").write_text(digest + "  results.zip\n", encoding="utf-8")
    print(json.dumps({"saved": str(destination), **info, "archived_entries": len(manifest), "integrity": "verified"}, indent=2))


if __name__ == "__main__":
    main()
