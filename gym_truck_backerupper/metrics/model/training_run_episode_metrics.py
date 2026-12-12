from dataclasses import fields
from typing import Optional

from gym_truck_backerupper.metrics.model.episode_step import TrainingEpisodeStepMetrics


# A class to represent the overall metrics for a single training episode
# step_metrics is a list of steps, each of it representing the metrics for a single step in the episode
class TrainingRunEpisodeMetrics:
    def __init__(self, ep_id: int, reward: float, loss: float, success: bool, stop_reason: str, precision: float,
                 stability: float, steps_nb: int, total_steps: int,
                 steps_metrics: Optional[list[TrainingEpisodeStepMetrics]] = None):
        self.ep_id = ep_id
        self.reward = reward
        self.loss = loss
        self.success = success
        self.stop_reason = stop_reason
        self.precision = precision
        self.stability = stability
        self.steps_nb = steps_nb
        self.total_steps = total_steps
        self.steps_metrics = [] if steps_metrics is None else steps_metrics

    @staticmethod
    def get_episode_headers():
        return ["episode_id", "reward", "loss", "success", "stop_reason", "precision", "stability", "steps_nb", "total_steps"]

    @staticmethod
    def get_steps_headers():
        return [field.name for field in fields(TrainingEpisodeStepMetrics)]

    def to_dict(self):
        return {
            "episode_id": self.ep_id,
            "reward": self.reward,
            "loss": self.loss,
            "success": self.success,
            "stop_reason": self.stop_reason,
            "precision": self.precision,
            "stability": self.stability,
            "steps_nb": self.steps_nb,
            "total_steps": self.total_steps
        }