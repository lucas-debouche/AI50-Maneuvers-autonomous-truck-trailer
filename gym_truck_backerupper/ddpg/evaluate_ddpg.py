"""Evaluate a trained DDPG agent on seeded random truck-trailer scenarios."""

import argparse
import csv
from pathlib import Path

import numpy as np

import gym_truck_backerupper  # noqa: F401

from ddpg.ddpg import DDPGAgent
from ddpg.train_ddpg import LAT_SCALE, make_env


FIELDS = [
    "episode_id",
    "seed",
    "direction",
    "reward",
    "steps",
    "success",
    "stop_reason",
    "precision",
    "stability",
]


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a DDPG checkpoint deterministically on random courses."
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--velocity", required=True, type=float)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=2500)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    if not np.isfinite(args.velocity) or args.velocity == 0:
        parser.error("--velocity must be finite and nonzero")
    if args.episodes <= 0 or args.max_steps <= 0:
        parser.error("--episodes and --max-steps must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    env = make_env("random", args.velocity)
    agent = DDPGAgent(
        env.observation_space.shape[0],
        env.action_space.shape[0],
        device="cpu",
    )
    agent.load(str(args.model))

    records = []
    try:
        for episode_id in range(1, args.episodes + 1):
            seed = args.seed + episode_id - 1
            obs, _ = env.reset(seed=seed)
            total_reward = 0.0
            lateral_errors = []
            steering_values = [float(obs[4])]
            terminated = False
            truncated = False
            info = {}

            for steps in range(1, args.max_steps + 1):
                action = agent.act(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                lateral_errors.append(abs(float(obs[2])) * LAT_SCALE)
                steering_values.append(float(obs[4]))
                if terminated or truncated:
                    break

            finished = bool(terminated or truncated)
            success = finished and bool(info.get("success", False))
            if not finished:
                stop_reason = "evaluation_step_limit"
            elif info.get("stop_reason"):
                stop_reason = str(info["stop_reason"])
            elif success:
                stop_reason = "success"
            elif truncated:
                stop_reason = "times_up"
            else:
                stop_reason = "unknown"

            records.append({
                "episode_id": episode_id,
                "seed": seed,
                "direction": "backward" if args.velocity < 0 else "forward",
                "reward": total_reward,
                "steps": steps,
                "success": success,
                "stop_reason": stop_reason,
                "precision": float(np.mean(lateral_errors)),
                "stability": float(np.mean(np.abs(np.diff(steering_values)))),
            })
            print(
                f"Episode {episode_id:3d} | seed={seed} | "
                f"success={success} | reward={total_reward:.2f} | steps={steps}"
            )
    finally:
        env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)

    success_rate = float(np.mean([row["success"] for row in records]))
    print(f"\nSuccess rate: {success_rate:.1%} ({sum(row['success'] for row in records)}/{len(records)})")
    print(f"Mean reward: {np.mean([row['reward'] for row in records]):.2f}")
    print(f"Mean lateral error: {np.mean([row['precision'] for row in records]):.3f} m")
    print(f"Mean steering variation: {np.mean([row['stability'] for row in records]):.4f}")
    print(f"CSV saved to: {args.output}")


if __name__ == "__main__":
    main()
