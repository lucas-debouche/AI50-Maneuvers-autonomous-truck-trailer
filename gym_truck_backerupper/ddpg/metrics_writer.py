import csv
from pathlib import Path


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

    if file_exists:
        with path.open("r", newline="", encoding="utf-8") as file:
            existing_fieldnames = next(csv.reader(file), [])

        if existing_fieldnames != list(_FIELDNAMES):
            raise ValueError(
                f"Unexpected metrics CSV header in {path}: "
                f"{existing_fieldnames}"
            )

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
