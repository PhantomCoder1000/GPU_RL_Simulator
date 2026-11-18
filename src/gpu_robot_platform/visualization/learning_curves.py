"""Render saved measurements, including sparse or incomplete runs, without training."""

import csv
import json
import math
from pathlib import Path

METRICS = (("average_reward", "Episode reward"),
           ("success_rate", "Success (%)"),
           ("average_episode_length", "Episode length (steps)"))


def _read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    keys = {"steps", "elapsed_seconds"}
    keys.update(metric for metric, _ in METRICS)
    keys.update("interval_" + metric for metric, _ in METRICS)
    keys.update(("average_destinations_reached", "interval_average_destinations_reached"))
    team_keys = ("robot_1_completion_rate", "robot_2_completion_rate", "robot_robot_collision_rate", "obstacle_boundary_collision_rate", "truncation_rate")
    keys.update(team_keys)
    keys.update("interval_" + key for key in team_keys)
    for row in rows:
        for key in keys:
            raw = row.get(key)
            value = None if raw in (None, "") else float(raw)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Non-finite measurement in {path.name}: {key}")
            row[key] = value
    return rows


def build_learning_figure(metadata, training, evaluations, *, status="unknown"):
    """Missing values remain gaps; a single real measurement remains visible."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    route = metadata.get("configuration", {}).get("environment", {}).get("route")
    team = metadata.get("configuration", {}).get("environment", {}).get("team")
    metrics = list(METRICS)
    if route:
        metrics[1] = ("success_rate", "Complete-route success (%)")
        metrics.append(("average_destinations_reached", "Destinations reached (count)"))
    if team:
        metrics[1] = ("success_rate", "Team success (%)")
        metrics.extend((("average_destinations_reached", "Team destinations reached"),
                        ("robot_1_completion_rate", "Robot 1 route completion (%)"),
                        ("robot_2_completion_rate", "Robot 2 route completion (%)"),
                        ("robot_robot_collision_rate", "Robot-robot collision (%)"),
                        ("obstacle_boundary_collision_rate", "Obstacle/boundary collision (%)"),
                        ("truncation_rate", "Shared timeouts (%)")))
    figure = Figure(figsize=(13, 3 * len(metrics)), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(metrics), 2)
    series = (
        (training, "", "Training cumulative", "#17618c", "o"),
        (training, "interval_", "Training interval", "#6d9fac", "x"),
        (evaluations, "", "Deterministic evaluation", "#d8751e", "s"),
    )
    for row_index, (metric, title) in enumerate(metrics):
        for column, axis_name in enumerate(("steps", "elapsed_seconds")):
            axis = axes[row_index, column]
            scale = 100 if metric.endswith("_rate") else 1
            counts = []
            for data, prefix, label, color, marker in series:
                key = prefix + metric
                valid = [r for r in data if r.get(axis_name) is not None and r.get(key) is not None]
                counts.append(len(valid))
                if not valid:
                    continue  # Do not put nonexistent measurements in the legend.
                if len(valid) == 1:
                    x = [valid[0][axis_name]]
                    y = [valid[0][key] * scale]
                else:
                    # Preserve explicit gaps instead of joining across missing records.
                    x = [r[axis_name] if r.get(axis_name) is not None else float("nan") for r in data]
                    y = [r[key] * scale if r.get(key) is not None else float("nan") for r in data]
                label += f" ({len(valid)} " + ("point)" if len(valid) == 1 else "points)")
                axis.plot(x, y, label=label, color=color,
                          linestyle="-" if len(valid) > 1 else "None",
                          marker=marker, markersize=6 if len(valid) == 1 else 3,
                          linewidth=1.4, zorder=3)
            notes = []
            if counts[0] == 0:
                notes.append("No training updates recorded." if not training
                             else "Training: no completed-episode averages recorded.")
            elif counts[0] == 1:
                notes.append("Training: one measurement; no trend yet.")
            if counts[2] == 0:
                notes.append("No deterministic evaluation recorded.")
            elif counts[2] == 1:
                baseline_only = all(r.get("steps") in (0, None) for r in evaluations)
                notes.append("Baseline evaluation only." if baseline_only
                             else "Evaluation: one measurement; no trend yet.")
            if notes:
                if any(counts):
                    axis.set_title("\n".join(notes), fontsize=8.5, color="#4c5861", pad=6)
                else:
                    axis.text(.5, .5, "\n".join(notes), transform=axis.transAxes,
                              ha="center", va="center", fontsize=8.5, color="#4c5861")
            axis.set_xlabel(("World transitions" if team else "Environment transitions") if column == 0 else "Elapsed time (seconds)")
            axis.set_ylabel(title)
            axis.grid(alpha=.25)
            axis.margins(x=.08, y=.15)
            if row_index == 0 and any(counts):
                axis.legend(fontsize=7.5, loc="best")
            if metric.endswith("_rate"):
                axis.set_ylim(-2, 102)
            if metric == "average_destinations_reached":
                axis.set_ylim(-.05, (sum(len(r["destinations"]) for r in team["routes"]) if team else len(route["destinations"])) + .1)
    name = metadata.get("configuration", {}).get("name", "")
    test_run = name == "worker-integration-test" or metadata.get("origin") == "correctness-test"
    heading = ("INTEGRATION TEST - not a learning experiment\n" if test_run else "")
    heading += metadata.get("scenario", "Navigation run") + "\n"
    heading += f"Status: {status}. Training and deterministic evaluation are separate measurements."
    figure.suptitle(heading, fontsize=12)
    return figure


def render_learning_curves(directory):
    """Rebuild derived figures from CSV without changing data, policies or summaries."""
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    figure = build_learning_figure(metadata, _read_rows(directory / "training.csv"),
                                  _read_rows(directory / "evaluation.csv"),
                                  status=summary.get("status", "unknown"))
    try:
        for extension in ("png", "svg"):
            figure.savefig(directory / ("learning_curves." + extension), dpi=150)
    finally:
        figure.clear()
    return ["learning_curves.png", "learning_curves.svg"]
