"""Real training/evaluation records, self-contained policies and plot exports."""

import csv
import json
from dataclasses import replace

import pytest
import torch

from gpu_robot_platform.application.presentation_config import presentation_config
from gpu_robot_platform.environments.cpu_env import CPUEnvironment
from gpu_robot_platform.rl.checkpoint import load_model, save_model, check_model_compatibility
from gpu_robot_platform.rl.network import ActorCritic
from gpu_robot_platform.rl.trainer import PPOTrainer
from gpu_robot_platform.rl.validation import train_with_validation
from gpu_robot_platform.storage.run_results import RunResults


@pytest.mark.parametrize("scenario", ["dynamic", "route"])
def test_real_cpu_records_graphs_and_saved_policy_are_consistent(tmp_path, scenario):
    config = presentation_config(16, scenario=scenario, randomized=False, rollout_length=2, updates=2)
    config = replace(config, environment=replace(config.environment, max_episode_steps=2),
                     evaluation=replace(config.evaluation, episodes=16))
    train = CPUEnvironment(config.environment, 16)
    evaluation = CPUEnvironment(config.environment, 16)
    try:
        trainer = PPOTrainer(train, config.ppo)
        results = RunResults(tmp_path, config, trainer.device, origin="correctness-test", fresh_policy=True)
        validation = train_with_validation(
            trainer, evaluation, updates=2, eval_interval=1,
            best_path=results.directory / "policy_best.pt", results=results,
            emit=lambda record: None,
        )
        summary = results.finish("finished", trainer.model, validation=validation)
        assert "plot_error" not in summary
        assert summary["graphs"] == ["learning_curves.png", "learning_curves.svg"]
        with (results.directory / "training.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        with (results.directory / "evaluation.csv").open(newline="") as stream:
            evaluations = list(csv.DictReader(stream))
        assert [int(r["steps"]) for r in rows] == [32, 64]
        assert [int(r["update"]) for r in evaluations] == [0, 1, 2]
        assert all(float(r["average_episode_length"]) == 2 for r in evaluations)
        assert all(float(r["success_rate"]) == 0 for r in evaluations)
        assert all(float(r["collision_rate"]) + float(r["truncation_rate"]) == 1 for r in evaluations)
        total_length = 0.0
        total_episodes = 0
        for row in rows:
            assert int(row["interval_episodes"]) == 16
            # Sampled training can collide before the two-step time limit.
            assert 1 <= float(row["average_episode_length"]) <= 2
            total_episodes += int(row["interval_episodes"])
            total_length += float(row["interval_average_episode_length"]) * int(row["interval_episodes"])
            assert float(row["average_episode_length"]) == pytest.approx(total_length / total_episodes)
        metadata = json.loads((results.directory / "metadata.json").read_text())
        assert metadata["observation_layout"] == config.environment.observations.layout_id
        assert metadata["fresh_policy"] and metadata["execution_device"] == "cpu"
        assert metadata["configuration"]["environment"]["map"]["dynamic_obstacles"]
        saved = load_model(results.directory / "policy_final.pt", "cpu")
        check_model_compatibility(saved, config.environment.observations.dimension,
                                  config.environment.observations.layout_id)
        if scenario == "route":
            assert results.directory.name.startswith("stage2_")
            assert metadata["task_id"] == "ordered-route-v1"
            assert metadata["route"]["count"] == 3
            assert metadata["policy_architecture"]["observation_dim"] == 114
            for row in rows + evaluations:
                assert float(row["route_success_rate"]) == float(row["success_rate"])
                count = float(row["average_destinations_reached"])
                assert 0 <= count < 3
                assert float(row["destination_completion_rate"]) == pytest.approx(count / 3)
            for row in rows:
                assert float(row["interval_destination_completion_rate"]) == pytest.approx(
                    float(row["interval_average_destinations_reached"]) / 3)
            svg = (results.directory / "learning_curves.svg").read_text()
            assert "Destinations reached (count)" in svg and "Complete-route success" in svg
        for a, b in zip(trainer.model.parameters(), saved.parameters()):
            torch.testing.assert_close(a, b)
        assert (results.directory / "learning_curves.png").read_bytes().startswith(b"\x89PNG")
        assert "<svg" in (results.directory / "learning_curves.svg").read_text()
        assert json.loads((results.directory / "summary.json").read_text())["status"] == "finished"
        second = RunResults(tmp_path, config, trainer.device, origin="test", fresh_policy=False)
        assert second.directory != results.directory
    finally:
        train.close()
        evaluation.close()


def test_stopped_run_keeps_completed_records_and_missing_averages(tmp_path):
    config = presentation_config(1, scenario="dynamic", randomized=False, rollout_length=2, updates=1)
    env = CPUEnvironment(config.environment, 1)
    try:
        trainer = PPOTrainer(env, config.ppo)
        results = RunResults(tmp_path, config, trainer.device, origin="correctness-test", fresh_policy=True)
        report = trainer.update()
        assert report["episodes"] == 0
        results.record({"event": "training", **report})
        summary = results.finish("stopped", trainer.model)
        assert summary["policy_may_include_partial_update"]
        assert summary["evaluation_rows"] == 0
        assert summary["last_evaluation"] is None
        assert "plot_error" not in summary
        with (results.directory / "training.csv").open(newline="") as stream:
            row = next(csv.DictReader(stream))
        assert row["average_reward"] == row["interval_average_reward"] == ""
        with pytest.raises(RuntimeError, match="finished"):
            results.record(report)
        with pytest.raises(FileExistsError):
            RunResults(tmp_path, config, trainer.device, origin="test", fresh_policy=True,
                       output=results.directory)
    finally:
        env.close()


def test_checkpoint_layout_rejection_and_legacy_static_support(tmp_path):
    legacy = ActorCritic(68)
    save_model(legacy, tmp_path / "legacy.pt")
    loaded = load_model(tmp_path / "legacy.pt", "cpu")
    check_model_compatibility(loaded, 68, "navigation-static-v1")
    with pytest.raises(ValueError, match="dimensions"):
        check_model_compatibility(loaded, 100, "navigation-motion-v2")
    # Even equal dimensions must not silently reinterpret an untagged old policy.
    unknown_layout = ActorCritic(100)
    with pytest.raises(ValueError, match="legacy"):
        check_model_compatibility(unknown_layout, 100, "navigation-motion-v2")
    unknown_layout.observation_layout = "another-layout"
    with pytest.raises(ValueError, match="layout"):
        check_model_compatibility(unknown_layout, 100, "navigation-motion-v2")
