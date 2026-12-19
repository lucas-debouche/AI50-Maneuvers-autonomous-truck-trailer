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

COURSES = {
    "straight": ((28.0, 0.0, 180.0), (-28.0, 0.0, 180.0)),
    "turn": ((28.0, -18.0, 180.0), (-8.0, 22.0, 90.0)),
    "scurve": ((30.0, -16.0, 180.0), (-30.0, 16.0, 180.0)),
}


def make_env(course_name, velocity, monitor_file=None):
    raw = gym.make("TruckBackerUpper-v0")
    backend = GymBackerUpperBackend(raw, velocity=velocity, course=COURSES[course_name])
    env = TruckMDPEnv(backend)  # Original shared MDP reward
    if monitor_file is not None:
        env = Monitor(env, filename=str(monitor_file), info_keywords=("success", "stop_reason"))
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
            sim = self.eval_env.unwrapped.backend.sim if hasattr(self.eval_env.unwrapped, "backend") else None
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
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--course", choices=COURSES, default="turn")
    parser.add_argument("--velocity", type=float, default=-2.012)
    parser.add_argument("--timesteps", type=int, default=120_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--run-name", default="ppo_turn_backward_option_a_120k")
    args = parser.parse_args()
    if args.timesteps <= 0 or args.eval_every <= 0:
        parser.error("--timesteps and --eval-every must be positive")
    run_dir = Path("ppo") / "runs" / args.run_name
    if run_dir.exists():
        parser.error(f"Run directory already exists (no overwrite): {run_dir}")
    run_dir.mkdir(parents=True)
    params = {
        "algorithm": "PPO only (from scratch)", "course": args.course, "course_poses": COURSES[args.course],
        "velocity": args.velocity, "seed": args.seed, "timesteps": args.timesteps,
        "eval_every": args.eval_every, "eval_seed": 42,
        "learning_rate": 1e-4, "n_steps": 2048, "batch_size": 256,
        "n_epochs": 10, "gamma": 0.99, "gae_lambda": 0.95,
        "clip_range": 0.2, "log_std_init": -1.0,
        "net_arch": {"pi": [256, 256], "vf": [256, 256]}, "activation": "ReLU",
        "reward": "TruckMDPEnv default (unchanged)",
        "note": "Evaluation: one fixed deterministic task, NOT a robustness estimate.",
    }
    (run_dir / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    train_env = make_env(args.course, args.velocity, monitor_file=run_dir / "train")
    eval_env = make_env(args.course, args.velocity)
    try:
        model = PPO(
            "MlpPolicy", train_env, device="cpu", verbose=1, seed=args.seed,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]),
                               activation_fn=torch.nn.ReLU, log_std_init=-1.0),
            learning_rate=1e-4, n_steps=2048, batch_size=256, n_epochs=10,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        )
        callback = TrackAndEvaluate(eval_env, run_dir, args.eval_every)
        model.learn(total_timesteps=args.timesteps, callback=callback, log_interval=10)
        model.save(str(run_dir / "last.zip"))
        print(f"\nTraining finished. Train successes: {callback.n_success}/{callback.n_episodes}; "
              f"stop reasons: {dict(callback.reasons)}")
        print(f"Results: {run_dir.resolve()}")
    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
