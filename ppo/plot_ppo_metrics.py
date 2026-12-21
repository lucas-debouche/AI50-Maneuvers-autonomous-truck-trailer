
"""Generate PPO training plots using the shared AI50 metrics system."""

import argparse
import json
from pathlib import Path

import pandas as pd

from gym_truck_backerupper.metrics.model.training_run_episode_metrics import (
    TrainingRunEpisodeMetrics,
)
from gym_truck_backerupper.metrics.model.training_run_metrics import (
    TrainingRunMetrics,
)
from gym_truck_backerupper.metrics.plot_runs import plot_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    metrics_path = run_dir / "metrics.csv"
    params_path = run_dir / "params.json"
    plots_dir = run_dir / "plots"

    if not metrics_path.is_file():
        parser.error(f"Missing metrics.csv: {metrics_path}")

    df = pd.read_csv(metrics_path)

    required = TrainingRunEpisodeMetrics.get_episode_headers()
    missing = [field for field in required if field not in df.columns]
    if missing:
        parser.error(f"Missing metrics columns: {missing}")

    episodes = []
    for _, row in df.iterrows():
        episodes.append(
            TrainingRunEpisodeMetrics(
                ep_id=int(row["episode_id"]),
                reward=float(row["reward"]),
                loss=float(row["loss"]),
                success=str(row["success"]).lower() in ("true", "1"),
                stop_reason=str(row["stop_reason"]),
                precision=float(row["precision"]),
                stability=float(row["stability"]),
                steps_nb=int(row["steps_nb"]),
                total_steps=int(row["total_steps"]),
            )
        )

    params = (
        json.loads(params_path.read_text(encoding="utf-8"))
        if params_path.is_file()
        else {}
    )

    training_run = TrainingRunMetrics(
        run_name=run_dir.name,
        training_episodes=episodes,
        run_params=params,
    )

    plot_all(training_run, show=False, save_path=plots_dir)

    print(f"Loaded {len(episodes)} episodes")
    print(f"Plots saved to: {plots_dir}")
    print("Note: PPO episode loss is NaN; loss.png has no valid data.")


if __name__ == "__main__":
    main()
