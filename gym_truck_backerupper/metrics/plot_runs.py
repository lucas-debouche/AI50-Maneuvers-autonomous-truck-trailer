# This is a script to plot the results of the training runs
# It visualizes the training and evaluation metrics for each run, allowing for easy comparison of performance across different configurations.

from collections import Counter
from gym_truck_backerupper.metrics.model.training_run_metrics import TrainingRunMetrics
from pathlib import Path

import matplotlib.pyplot as plt


def _episode_value(episode, *names):
    if isinstance(episode, dict):
        for name in names:
            if name in episode:
                return episode[name]
        return None

    for name in names:
        if hasattr(episode, name):
            return getattr(episode, name)
    return None


def _ordered_episodes(training_run: TrainingRunMetrics):
    """Return episode metrics ordered by their episode identifier."""
    def episode_id(episode):
        return _episode_value(episode, "ep_id", "episode_id") or 0

    return sorted(training_run.training_episodes, key=episode_id)


def _plot_metric(training_run: TrainingRunMetrics, metric_name: str,
                 ylabel: str, title: str, alternate_names=(), show=True, save_path=None):
    episodes = _ordered_episodes(training_run)
    episode_ids = [_episode_value(ep, "ep_id", "episode_id") for ep in episodes]
    values = [_episode_value(ep, metric_name, *alternate_names) for ep in episodes]

    figure, axis = plt.subplots()
    axis.plot(episode_ids, values, marker="o")
    axis.set_xlabel("Episode")
    axis.set_ylabel(ylabel)
    axis.set_title(f"{training_run.run_name} - {title}")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    _finish_plot(figure, show, save_path, f"{metric_name}.png")


def _finish_plot(figure, show, save_path, filename):
    try:
        if save_path is not None:
            output_directory = Path(save_path)
            output_directory.mkdir(parents=True, exist_ok=True)
            figure.savefig(output_directory / filename)
        if show:
            plt.show()
    finally:
        plt.close(figure)


def plot_reward(training_run: TrainingRunMetrics, show=True, save_path=None):
    """Plot the reward evolution over the training episodes."""
    _plot_metric(training_run, "reward", "Reward", "Reward", show=show, save_path=save_path)


def plot_loss(training_run: TrainingRunMetrics, show=True, save_path=None):
    """Plot the loss evolution over the training episodes."""
    _plot_metric(training_run, "loss", "Loss", "Loss", show=show, save_path=save_path)


def plot_success_rate(training_run: TrainingRunMetrics, show=True, save_path=None):
    """Plot the cumulative success rate over the training episodes."""
    episodes = _ordered_episodes(training_run)
    episode_ids = [_episode_value(ep, "ep_id", "episode_id") for ep in episodes]
    successes = [
        bool(_episode_value(ep, "success", "was_success"))
        for ep in episodes
    ]
    success_rates = [
        sum(successes[:index + 1]) / (index + 1)
        for index in range(len(successes))
    ]

    figure, axis = plt.subplots()
    axis.plot(episode_ids, success_rates, marker="o")
    axis.set_xlabel("Episode")
    axis.set_ylabel("Cumulative success rate")
    axis.set_ylim(0, 1)
    axis.set_title(f"{training_run.run_name} - Success Rate")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    _finish_plot(figure, show, save_path, "success_rate.png")


def plot_stop_reasons(training_run: TrainingRunMetrics, show=True, save_path=None):
    """Plot the distribution of stop reasons."""
    reasons = [
        str(_episode_value(ep, "stop_reason") or "unknown")
        for ep in _ordered_episodes(training_run)
    ]
    counts = Counter(reasons)

    figure, axis = plt.subplots()
    if counts:
        axis.pie(
            counts.values(),
            labels=counts.keys(),
            autopct="%1.1f%%",
            startangle=90,
        )
    else:
        axis.text(0.5, 0.5, "No stop reasons", ha="center", va="center")
        axis.axis("off")
    axis.set_title(f"{training_run.run_name} - Stop Reasons")
    axis.axis("equal")
    figure.tight_layout()
    _finish_plot(figure, show, save_path, "stop_reasons.png")


def plot_precision(training_run: TrainingRunMetrics, show=True, save_path=None):
    """Plot the precision evolution over the training episodes."""
    _plot_metric(training_run, "precision", "Precision", "Precision", show=show, save_path=save_path)


def plot_stability(training_run: TrainingRunMetrics, show=True, save_path=None):
    """Plot the stability evolution over the training episodes."""
    _plot_metric(training_run, "stability", "Stability", "Stability", show=show, save_path=save_path)



def plot_all(training_run: TrainingRunMetrics, show=True, save_path=None):
    plot_reward(training_run, show, save_path)
    plot_loss(training_run, show, save_path)
    plot_success_rate(training_run, show, save_path)
    plot_stop_reasons(training_run, show, save_path)
    plot_precision(training_run, show, save_path)
    plot_stability(training_run, show, save_path)
