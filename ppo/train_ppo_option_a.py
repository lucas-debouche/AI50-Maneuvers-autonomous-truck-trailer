"""AI50 ? PPO Option A generalized trainer.

Train PPO from scratch on straight, turn, or S-curve,
in forward or backward motion.

Uses the shared TruckMDPEnv and its default reward.

Run from the repository root:
    python -m ppo.train_ppo_option_a --course turn --velocity -2.012
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import gymnasium as gym
import gym_truck_backerupper  # noqa: F401, registers simulator
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from gym_truck_backerupper.mdp.wrap_env import GymBackerUpperBackend, TruckMDPEnv
from gym_truck_backerupper.train.imitation_learning.course_utils import COURSES as SHARED_COURSES
from ppo.metrics_wrapper import PPOMetricsWrapper
from stable_baselines3.common.logger import configure


COURSES = {
    "straight": tuple(SHARED_COURSES[0][1:3]),
    "turn": tuple(SHARED_COURSES[1][1:3]),
    "scurve": tuple(SHARED_COURSES[2][1:3]),
    "circle": tuple(SHARED_COURSES[3][1:3]),
    "random": None,
}

def make_env(course_name, velocity, monitor_file=None, metrics_path=None):
    raw = gym.make("TruckBackerUpper-v0")
    backend = GymBackerUpperBackend(
        raw,
        velocity=velocity,
        course=COURSES[course_name],
    )
    env = TruckMDPEnv(backend)

    if metrics_path is not None:
        env = PPOMetricsWrapper(env, metrics_path)

    if monitor_file is not None:
        env = Monitor(
            env,
            filename=str(monitor_file),
            info_keywords=("success", "stop_reason"),
        )

    return env


class TrackAndEvaluate(BaseCallback):
    def __init__(self, eval_env, run_dir, eval_every):
        super().__init__(verbose=0)
        self.eval_env = eval_env
        self.run_dir = run_dir
        self.eval_every = eval_every
        self.n_episodes = 0
        self.n_success = 0
        self.reasons = Counter()
        self.best_score = (-1.0, float("-inf"))
        self.rows_path = run_dir / "eval_history.csv"
        self.success_streak = 0
        self.early_stop_patience = 4
        self.stopped_early = False

    def _on_training_start(self):
        with self.rows_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["timesteps", "success", "reward", "steps", "reason", "path_progress_m", "goal_distance_m"])

    def _on_step(self):
        for done, info in zip(self.locals.get("dones", []), self.locals.get("infos", [])):
            if done:
                self.n_episodes += 1
                ok = bool(info.get("success", False))
                self.n_success += int(ok)
                self.reasons[str(info.get("stop_reason") or "unknown")] += 1
        if self.num_timesteps % self.eval_every == 0:
            obs, _ = self.eval_env.reset(seed=42)
            total_reward = 0.0
            nsteps = 0
            ended = False
            info = {}
            while nsteps < 3000:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.eval_env.step(action)
                total_reward += float(reward)
                nsteps += 1
                if terminated or truncated:
                    ended = True
                    break
            if not ended:
                raise RuntimeError("Evaluation exceeded 3000 steps without termination")
            sim = self.eval_env.unwrapped.mdp.backend.sim
            progress = float("nan")
            goal_distance = float("nan")
            if sim is not None:
                idx = int(sim.last_index)
                progress = float(sim.track_vector[idx, 4])
                goal_distance = float(np.hypot(sim.x2[sim.sim_i - 1] - sim.qg[0], sim.y2[sim.sim_i - 1] - sim.qg[1]))
            success = bool(info.get("success", False))
            reason = str(info.get("stop_reason") or "unknown")
            with self.rows_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([self.num_timesteps, int(success), total_reward, nsteps, reason, progress, goal_distance])
            print(f"\n[EVAL] steps={self.num_timesteps} success={success} reward={total_reward:.2f} "
                  f"episode_steps={nsteps} reason={reason} progress={progress:.2f}m "
                  f"train_success={self.n_success}/{self.n_episodes}", flush=True)
            score = (float(success), total_reward)
            if score > self.best_score:
                self.best_score = score
                self.model.save(str(self.run_dir / "best.zip"))
                print(f"[BEST] saved checkpoint at {self.num_timesteps} steps", flush=True)
            # Early stopping based on consecutive successful evaluations
            if success:
                self.success_streak += 1
            else:
                self.success_streak = 0

            print(
                f"[EARLY STOP] Successful evaluations: "
                f"{self.success_streak}/{self.early_stop_patience}",
                flush=True,
            )

            if self.success_streak >= self.early_stop_patience:
                self.stopped_early = True
                print(
                    f"[EARLY STOP] PPO reached the success criterion "
                    f"at {self.num_timesteps} timesteps.",
                    flush=True,
                )
                return False
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--course", choices=COURSES, default="turn")
    parser.add_argument("--velocity", type=float, default=-2.012)
    parser.add_argument("--timesteps", type=int, default=120_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--early-stop-patience", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--run-name", default="ppo_turn_backward_option_a_120k")
    args = parser.parse_args()
    if args.timesteps <= 0 or args.eval_every <= 0:
        parser.error("--timesteps and --eval-every must be positive")
    if args.early_stop_patience <= 0:
        parser.error("--early-stop-patience must be positive")
    run_dir = Path("ppo") / "runs" / args.run_name
    if run_dir.exists():
        parser.error(f"Run directory already exists (no overwrite): {run_dir}")
    run_dir.mkdir(parents=True)
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be positive and finite")
    if args.n_steps <= 1:
        parser.error("--n-steps must be greater than 1")
    if args.batch_size <= 0 or args.batch_size > args.n_steps:
        parser.error("--batch-size must be between 1 and n-steps")
    params = {
        "algorithm": "PPO only (from scratch)", "course": args.course, "course_poses": COURSES[args.course],
        "velocity": args.velocity, "seed": args.seed, "timesteps": args.timesteps,
        "eval_every": args.eval_every,
        "eval_seeds": (
            list(range(1000, 1020))
            if args.course == "random"
            else [42]
        ),
        #"learning_rate": 1e-4, "n_steps": 2048, "batch_size": 256,
        "learning_rate": args.learning_rate,
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "n_epochs": 10, "gamma": 0.99, "gae_lambda": 0.95,
        "clip_range": 0.2, "log_std_init": -1.0,
        "net_arch": {"pi": [256, 256], "vf": [256, 256]}, "activation": "ReLU",
        "reward": "TruckMDPEnv default (unchanged)",
        "note": (
            "Random: 20 reproducible validation trajectories per checkpoint."
            if args.course == "random"
            else "Fixed course: one deterministic evaluation task."
        ),
        "early_stop_patience": (
            3 if args.course == "random"
            else args.early_stop_patience
        ),
        "success_threshold": (
            0.90 if args.course == "random" else 1.0
        ),
        "eval_episodes": (
            20 if args.course == "random" else 1
        ),
    }
    (run_dir / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    train_env = make_env(args.course, args.velocity, monitor_file=run_dir / "train", metrics_path=run_dir / "metrics.csv",)
    eval_env = make_env(args.course, args.velocity)
    try:
        model = PPO(
            "MlpPolicy", train_env, device="cpu", verbose=1, seed=args.seed,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]),
                               activation_fn=torch.nn.ReLU, log_std_init=-1.0),
            learning_rate=args.learning_rate, n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=10,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        )

        # Save PPO training metrics automatically
        sb3_logger = configure(str(run_dir), ["stdout", "csv"])
        model.set_logger(sb3_logger)

        if args.course == "random":
            callback = RandomTrackAndEvaluate(
                eval_env, run_dir, args.eval_every
            )
        else:
            callback = TrackAndEvaluate(
                eval_env, run_dir, args.eval_every
            )

        callback.early_stop_patience = (
            3 if args.course == "random"
            else args.early_stop_patience
        )

        model.learn(total_timesteps=args.timesteps, callback=callback, log_interval=1)

        print(
            f"Stopped early: {callback.stopped_early} | "
            f"Total timesteps: {model.num_timesteps}"
        )
        model.save(str(run_dir / "last.zip"))
        print(f"\nTraining finished. Train successes: {callback.n_success}/{callback.n_episodes}; "
              f"stop reasons: {dict(callback.reasons)}")
        print(f"Results: {run_dir.resolve()}")
    finally:
        train_env.close()
        eval_env.close()


class RandomTrackAndEvaluate(TrackAndEvaluate):
    """Evaluate PPO on 20 reproducible random trajectories."""

    def __init__(self, eval_env, run_dir, eval_every):
        super().__init__(eval_env, run_dir, eval_every)

        self.eval_seeds = list(range(1000, 1020))
        self.success_threshold = 0.90
        self.details_path = run_dir / "random_eval_details.csv"

    def _on_training_start(self):
        with self.rows_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "timesteps", "success_rate", "mean_reward",
                "successful_episodes", "eval_episodes"
            ])

        with self.details_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "timesteps", "seed", "success",
                "reward", "steps", "reason"
            ])

    def _on_step(self):
        # Record training statistics.
        for done, info in zip(
            self.locals.get("dones", []),
            self.locals.get("infos", [])
        ):
            if done:
                self.n_episodes += 1
                success = bool(info.get("success", False))
                self.n_success += int(success)

                reason = str(info.get("stop_reason") or "unknown")
                self.reasons[reason] += 1

        if self.num_timesteps % self.eval_every != 0:
            return True

        rewards = []
        successes = []
        details = []

        for seed in self.eval_seeds:
            obs, _ = self.eval_env.reset(seed=seed)
            total_reward = 0.0
            info = {}
            ended = False

            for step in range(1, 3001):
                action, _ = self.model.predict(
                    obs, deterministic=True
                )

                obs, reward, terminated, truncated, info = (
                    self.eval_env.step(action)
                )

                total_reward += float(reward)

                if terminated or truncated:
                    ended = True
                    break

            if not ended:
                raise RuntimeError(
                    f"Random evaluation exceeded 3000 steps "
                    f"for seed {seed}"
                )

            success = bool(info.get("success", False))
            reason = str(info.get("stop_reason") or "unknown")

            successes.append(int(success))
            rewards.append(total_reward)
            details.append([
                self.num_timesteps, seed, int(success),
                total_reward, step, reason
            ])

        with self.details_path.open(
            "a", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerows(details)

        success_rate = float(np.mean(successes))
        mean_reward = float(np.mean(rewards))

        with self.rows_path.open(
            "a", newline="", encoding="utf-8"
        ) as f:
            csv.writer(f).writerow([
                self.num_timesteps,
                success_rate,
                mean_reward,
                sum(successes),
                len(successes)
            ])

        print(
            f"\n[RANDOM EVAL] steps={self.num_timesteps} "
            f"success={sum(successes)}/{len(successes)} "
            f"rate={success_rate:.0%} "
            f"mean_reward={mean_reward:.2f}",
            flush=True
        )

        score = (success_rate, mean_reward)

        if score > self.best_score:
            self.best_score = score
            self.model.save(str(self.run_dir / "best.zip"))
            print("[BEST] Random checkpoint saved", flush=True)

        if success_rate >= self.success_threshold:
            self.success_streak += 1
        else:
            self.success_streak = 0

        print(
            f"[EARLY STOP] Successful evaluations: "
            f"{self.success_streak}/{self.early_stop_patience}",
            flush=True
        )

        if self.success_streak >= self.early_stop_patience:
            self.stopped_early = True
            return False

        return True


if __name__ == "__main__":
    main()
