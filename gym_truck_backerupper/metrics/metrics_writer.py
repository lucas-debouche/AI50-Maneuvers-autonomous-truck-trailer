import csv, json
from dataclasses import asdict
from pathlib import Path

from gym_truck_backerupper.metrics.model.training_run_episode_metrics import TrainingRunEpisodeMetrics


_FIELDNAMES = (
    "episode_id",
    "reward",
    "loss",
    "success",
    "stop_reason",
    "precision",
    "stability",
)


def save_episode_metrics(
    path: Path,
    *,
    episode_id: int,
    reward: float,
    loss: float,
    success: bool,
    stop_reason: str,
    precision: float,
    stability: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.is_file() and path.stat().st_size > 0

    _validate_csv_header(path, list(_FIELDNAMES), file_exists)

    row = {
        "episode_id": episode_id,
        "reward": reward,
        "loss": loss,
        "success": success,
        "stop_reason": stop_reason,
        "precision": precision,
        "stability": stability,
    }

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=_FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)



def save_training_episode_metrics(path: Path, episode: TrainingRunEpisodeMetrics, save_steps: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    episode_fieldnames = TrainingRunEpisodeMetrics.get_episode_headers()
    file_exists = path.is_file() and path.stat().st_size > 0
    _validate_csv_header(path, episode_fieldnames, file_exists)

    steps_path = path.parent / "steps_metrics.csv"
    step_fieldnames = TrainingRunEpisodeMetrics.get_steps_headers()
    save_steps_now = save_steps and bool(episode.steps_metrics)
    steps_file_exists = (
        save_steps_now and steps_path.is_file() and steps_path.stat().st_size > 0
    )
    if save_steps_now:
        _validate_csv_header(steps_path, step_fieldnames, steps_file_exists)

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=episode_fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(episode.to_dict())

    if save_steps_now:
        with steps_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=step_fieldnames)
            if not steps_file_exists:
                writer.writeheader()
            writer.writerows(asdict(step) for step in episode.steps_metrics)



# Save the parameters of a training run to a JSON file.
def save_training_run_params(path: Path, params: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        json.dump(params, file, indent=4)


def _validate_csv_header(path: Path, fieldnames: list[str], file_exists: bool) -> None:
    if not file_exists:
        return

    with path.open("r", newline="", encoding="utf-8") as file:
        existing_fieldnames = next(csv.reader(file), [])

    if existing_fieldnames != fieldnames:
        raise ValueError(
            f"Unexpected metrics CSV header in {path}: "
            f"{existing_fieldnames}"
        )