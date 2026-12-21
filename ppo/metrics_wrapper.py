
"""Collect shared AI50 training metrics for PPO episodes."""

from pathlib import Path

import gymnasium as gym
import numpy as np

from gym_truck_backerupper.mdp.truck_mdp import ObsConfig
from gym_truck_backerupper.metrics.model.training_run_episode_metrics import (
    TrainingRunEpisodeMetrics,
)
from gym_truck_backerupper.metrics.metrics_writer import (
    save_training_episode_metrics,
)


class PPOMetricsWrapper(gym.Wrapper):
    def __init__(self, env, metrics_path):
        super().__init__(env)
        self.metrics_path = Path(metrics_path)
        self.lat_scale = ObsConfig().lat_scale
        self.total_steps = 0
        self.episode_id = 0
        self._reset_episode()

    def _reset_episode(self):
        self.episode_reward = 0.0
        self.episode_steps = 0
        self.lat_errs = []
        self.steering_values = []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._reset_episode()
        self.steering_values.append(float(obs[4]))
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        self.total_steps += 1
        self.episode_steps += 1
        self.episode_reward += float(reward)

        # Same definitions as DDPG.
        self.lat_errs.append(abs(float(obs[2])) * self.lat_scale)
        self.steering_values.append(float(obs[4]))

        if terminated or truncated:
            self.episode_id += 1

            precision = float(np.mean(self.lat_errs))
            stability = float(
                np.mean(np.abs(np.diff(self.steering_values)))
            )

            episode = TrainingRunEpisodeMetrics(
                ep_id=self.episode_id,
                reward=self.episode_reward,
                loss=float("nan"),
                success=bool(info.get("success", False)),
                stop_reason=str(info.get("stop_reason") or "unknown"),
                precision=precision,
                stability=stability,
                steps_nb=self.episode_steps,
                total_steps=self.total_steps,
                steps_metrics=None,
            )

            save_training_episode_metrics(
                self.metrics_path,
                episode=episode,
                save_steps=False,
            )

        return obs, reward, terminated, truncated, info
