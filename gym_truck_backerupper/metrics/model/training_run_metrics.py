from typing import Optional

from gym_truck_backerupper.metrics.model.training_run_episode_metrics import TrainingRunEpisodeMetrics

# A class to represent the metrics for a single training run
class TrainingRunMetrics:
    def __init__(self, run_name: str, training_episodes: list[TrainingRunEpisodeMetrics],
                 run_params: Optional[dict] = None):
        self.run_name = run_name
        self.run_params = run_params if run_params is not None else {}
        self.training_episodes = training_episodes