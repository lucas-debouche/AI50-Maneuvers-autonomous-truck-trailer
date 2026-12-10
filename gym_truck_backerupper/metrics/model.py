# A class to represent the overall metrics for a single training episode
# step_metrics is a list of steps, each of it representing the metrics for a single step in the episode
class TrainingRunEpisodeMetrics:
    def __init__(self, ep_id: int, reward: float, loss: float, success: bool, stop_reason: str, precision: float,
                 stability: float, steps_nb: int = None, steps_metrics: list = None):
        self.ep_id = ep_id
        self.reward = reward
        self.loss = loss
        self.success = success
        self.stop_reason = stop_reason
        self.precision = precision
        self.stability = stability
        self.steps_nb = None if steps_nb is None else steps_nb
        self.steps_metrics = [] if steps_metrics is None else steps_metrics


# A class to represent the metrics for a single training run
class TrainingRunMetrics:
    def __init__(self, run_name: str, training_episodes: list[TrainingRunEpisodeMetrics], run_params: dict = None):
        self.run_name = run_name
        self.run_params = run_params if run_params is not None else {}
        self.training_episodes = training_episodes