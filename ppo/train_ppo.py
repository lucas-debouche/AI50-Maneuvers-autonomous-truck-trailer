
"""Train PPO agents for autonomous truck-trailer maneuvering.

Uses the shared MDP and training metrics system.
"""

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import gym_truck_backerupper  # Register Gymnasium environment

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from gym_truck_backerupper.mdp.wrap_env import (
    GymBackerUpperBackend,
    TruckMDPEnv,
)
from gym_truck_backerupper.metrics import (
    TrainingEpisodeMetrics,
    TrainingEpisodeStepMetrics,
)
from gym_truck_backerupper.metrics.method_directory import (
    TrainingMethodMetricsDirectory,
)


COURSES = {
    "straight": ((28.0, 0.0, 180.0), (-28.0, 0.0, 180.0)),
    "turn": ((28.0, -18.0, 180.0), (-8.0, 22.0, 90.0)),
    "scurve": ((30.0, -16.0, 180.0), (-30.0, 16.0, 180.0)),
    "random": None,
}

OBS_NAMES = [
    "tractor_heading_err",
    "trailer_heading_err",
    "trailer_lat_err",
    "hitch",
    "steering",
    "velocity",
    "preview_x1",
    "preview_y1",
    "preview_x2",
    "preview_y2",
    "preview_x3",
    "preview_y3",
    "goal_x",
    "goal_y",
    "goal_heading",
]

METRIC_FIELDS = [
    "episode_id",
    "reward",
    "loss",
    "success",
    "stop_reason",
    "precision",
    "stability",
]


def make_env(course, velocity, seed=None):
    """Create the shared MDP environment for PPO."""
    raw_env = gym.make("TruckBackerUpper-v0")

    backend = GymBackerUpperBackend(
        raw_env,
        velocity=velocity,
        course=COURSES[course],
    )

    env = Monitor(TruckMDPEnv(backend))

    if seed is not None:
        env.action_space.seed(seed)

    return env


def save_metrics(path, record):
    """Append episode metrics to a PPO-specific CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists() and path.stat().st_size > 0

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=METRIC_FIELDS)

        if not file_exists:
            writer.writeheader()

        writer.writerow(record)


def get_stop_reason(info, truncated):
    """Return a readable episode termination reason."""
    if info.get("stop_reason"):
        return str(info["stop_reason"])

    if info.get("success", False):
        return "success"

    if truncated:
        return "times_up"

    return "unknown"


def calculate_precision(observations):
    """Mean absolute trailer lateral error in meters."""
    if not observations:
        return float("nan")

    return float(np.mean(observations))


def calculate_stability(steering_values):
    """Mean absolute change in normalized steering."""
    if len(steering_values) < 2:
        return 0.0

    return float(np.mean(np.abs(np.diff(steering_values))))


def evaluate(model, env, n_episodes, metrics_path, start_id):
    """Evaluate the deterministic policy on the selected course."""
    rewards = []
    successes = []

    for episode_index in range(n_episodes):
        obs, _ = env.reset()

        reward_sum = 0.0
        lateral_errors = []
        steering_values = [float(obs[4])]

        terminated = False
        truncated = False
        info = {}

        while not (terminated or truncated):
            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            obs, reward, terminated, truncated, info = env.step(action)

            reward_sum += float(reward)
            lateral_errors.append(abs(float(obs[2])) * 5.0)
            steering_values.append(float(obs[4]))

        success = bool(info.get("success", False))

        rewards.append(reward_sum)
        successes.append(success)

        save_metrics(
            metrics_path,
            {
                "episode_id": start_id + episode_index,
                "reward": reward_sum,
                "loss": float("nan"),
                "success": success,
                "stop_reason": get_stop_reason(info, truncated),
                "precision": calculate_precision(lateral_errors),
                "stability": calculate_stability(steering_values),
            },
        )

    return float(np.mean(rewards)), float(np.mean(successes))


class PPOTrackingCallback(BaseCallback):
    """Record training metrics and evaluate PPO periodically."""

    def __init__(
        self,
        eval_env,
        run_dir,
        eval_freq,
        n_eval,
        course,
        velocity,
        verbose=0,
    ):
        super().__init__(verbose)

        self.eval_env = eval_env
        self.run_dir = run_dir
        self.eval_freq = eval_freq
        self.n_eval = n_eval

        self.course = course
        self.direction = "backward" if velocity < 0 else "forward"

        self.train_path = run_dir / "train_metrics.csv"
        self.eval_path = run_dir / "eval_metrics.csv"

        # Shared project metrics: episode and transition records.
        self.common_metrics = TrainingMethodMetricsDirectory(
            "ppo",
            run_dir / "metrics",
        )

        self.best_success_rate = -1.0
        self.best_reward = float("-inf")

        self.train_episode_id = 0
        self.eval_episode_id = 0

        self.ep_reward = 0.0
        self.lateral_errors = []
        self.steering_values = []

    def _save_step_metrics(
        self,
        previous_obs,
        next_obs,
        action,
        reward,
        info,
        done,
    ):
        """Save one transition using the shared metrics interface."""
        previous_obs = np.asarray(previous_obs, dtype=float).reshape(-1)
        next_obs = np.asarray(next_obs, dtype=float).reshape(-1)

        if len(previous_obs) != 15 or len(next_obs) != 15:
            raise ValueError("Expected 15-dimensional MDP observations")

        truncated = bool(info.get("TimeLimit.truncated", False))
        terminated = bool(done and not truncated)

        step_values = {}

        for index, name in enumerate(OBS_NAMES):
            step_values[f"obs_{name}"] = float(previous_obs[index])
            step_values[f"next_obs_{name}"] = float(next_obs[index])

        episode_id = self.train_episode_id + 1

        record = TrainingEpisodeStepMetrics(
            episode_id=episode_id,
            course=self.course,
            direction=self.direction,
            action_steer=float(action),
            reward=float(reward),
            terminated=terminated,
            truncated=truncated,
            success=bool(info.get("success", False)),
            **step_values,
        )

        self.common_metrics.episodes_directory.get_element(
            episode_id
        ).add_row(record)

    def _save_episode_metrics(self, info, truncated):
        """Save a completed training episode."""
        self.train_episode_id += 1

        precision = calculate_precision(self.lateral_errors)
        stability = calculate_stability(self.steering_values)
        success = bool(info.get("success", False))

        # PPO optimization loss is measured per update, not per episode.
        # NaN explicitly indicates that no episode-level loss is defined.
        loss = float("nan")

        save_metrics(
            self.train_path,
            {
                "episode_id": self.train_episode_id,
                "reward": self.ep_reward,
                "loss": loss,
                "success": success,
                "stop_reason": get_stop_reason(info, truncated),
                "precision": precision,
                "stability": stability,
            },
        )

        self.common_metrics.episodes_file.add_record(
            TrainingEpisodeMetrics(
                episode_id=self.train_episode_id,
                reward=float(self.ep_reward),
                loss=loss,
                was_success=success,
                precision=precision,
                stability=stability,
            )
        )

        self.ep_reward = 0.0
        self.lateral_errors = []
        self.steering_values = []

    def _evaluate_and_checkpoint(self):
        """Evaluate the policy and save the best checkpoint."""
        mean_reward, success_rate = evaluate(
            self.model,
            self.eval_env,
            self.n_eval,
            self.eval_path,
            self.eval_episode_id + 1,
        )

        self.eval_episode_id += self.n_eval

        print(
            f"\n[EVAL] steps={self.num_timesteps} "
            f"reward={mean_reward:.2f} "
            f"success_rate={success_rate:.0%}"
        )

        self.model.save(str(self.run_dir / "last"))

        # Success rate is the primary checkpoint criterion.
        # Mean reward breaks ties.
        is_better = (
            success_rate > self.best_success_rate
            or (
                success_rate == self.best_success_rate
                and mean_reward > self.best_reward
            )
        )

        if is_better:
            self.best_success_rate = success_rate
            self.best_reward = mean_reward

            self.model.save(str(self.run_dir / "best"))

            print(
                f"[BEST] steps={self.num_timesteps} "
                f"success_rate={success_rate:.0%} "
                f"reward={mean_reward:.2f}"
            )

    def _on_step(self):
        """Process one PPO training transition."""
        infos = self.locals["infos"]
        dones = self.locals["dones"]
        rewards = self.locals["rewards"]
        new_obs = self.locals["new_obs"]

        info = infos[0]
        done = bool(dones[0])

        # SB3 automatically resets finished environments.
        # Use the terminal observation for completed episodes.
        next_obs = (
            info.get("terminal_observation", new_obs[0])
            if done else new_obs[0]
        )

        # Observation used to compute the current PPO action.
        # Available in the SB3 rollout callback locals.
        obs_tensor = self.locals["obs_tensor"]
        previous_obs = (
            obs_tensor.detach().cpu().numpy()[0]
        )

        raw_action = np.asarray(
            self.locals["actions"][0],
            dtype=float,
        )

        action = float(
            np.clip(
                raw_action,
                self.model.action_space.low,
                self.model.action_space.high,
            ).reshape(-1)[0]
        )

        self._save_step_metrics(
            previous_obs=previous_obs,
            next_obs=next_obs,
            action=action,
            reward=float(rewards[0]),
            info=info,
            done=done,
        )

        self.ep_reward += float(rewards[0])
        self.lateral_errors.append(abs(float(next_obs[2])) * 5.0)
        self.steering_values.append(float(next_obs[4]))

        if done:
            truncated = bool(info.get("TimeLimit.truncated", False))
            self._save_episode_metrics(info, truncated)

        if self.num_timesteps % self.eval_freq == 0:
            self._evaluate_and_checkpoint()

        return True


def main():
    parser = argparse.ArgumentParser(
        description="Train PPO on autonomous truck-trailer maneuvers."
    )

    parser.add_argument("--course", choices=COURSES, default="straight")
    parser.add_argument("--velocity", type=float, default=-2.012)
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--n-eval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-std-init", type=float, default=-2.0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--run-name", default="ppo_straight_reverse")

    args = parser.parse_args()

    if args.timesteps <= 0 or args.eval_every <= 0 or args.n_eval <= 0:
        parser.error("timesteps, eval-every and n-eval must be positive")

    if args.learning_rate <= 0 or args.n_steps < 64:
        parser.error("learning-rate must be positive and n-steps >= 64")

    if args.velocity == 0:
        parser.error("velocity must be nonzero")

    # PPO uses a fixed batch size of 64 in this configuration.
    if args.n_steps % 64 != 0:
        parser.error("n-steps must be divisible by 64")

    run_dir = Path(__file__).resolve().parent / "runs" / args.run_name

    if run_dir.exists():
        parser.error(f"Run directory already exists: {run_dir}")

    run_dir.mkdir(parents=True)

    env = make_env(args.course, args.velocity, args.seed)
    eval_env = make_env(args.course, args.velocity, args.seed + 1)

    try:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=64,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            policy_kwargs={"log_std_init": args.log_std_init},
            device="cpu",
            verbose=1,
            seed=args.seed,
        )

        callback = PPOTrackingCallback(
            eval_env=eval_env,
            run_dir=run_dir,
            eval_freq=args.eval_every,
            n_eval=args.n_eval,
            course=args.course,
            velocity=args.velocity,
        )

        try:
            model.learn(
                total_timesteps=args.timesteps,
                callback=callback,
                log_interval=10,
            )
        finally:
            model.save(str(run_dir / "last"))

        print(f"\nTraining completed. Results: {run_dir}")

    finally:
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
