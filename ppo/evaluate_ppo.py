
"""Evaluate a trained PPO agent on autonomous truck-trailer maneuvers.

Reports success, trajectory tracking and final docking diagnostics.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np
import gym_truck_backerupper  # Register Gymnasium environment

from stable_baselines3 import PPO

from gym_truck_backerupper.mdp.wrap_env import (
    GymBackerUpperBackend,
    TruckMDPEnv,
)

from gym_truck_backerupper.train.imitation_learning.course_utils import (
    COURSES as SHARED_COURSES,
)

'''
COURSES = {
    "straight": ((28.0, 0.0, 180.0), (-28.0, 0.0, 180.0)),
    "turn": ((28.0, -18.0, 180.0), (-8.0, 22.0, 90.0)),
    "scurve": ((30.0, -16.0, 180.0), (-30.0, 16.0, 180.0)),
    "random": None,
}
'''

COURSES = {
    "straight": tuple(SHARED_COURSES[0][1:3]),
    "turn": tuple(SHARED_COURSES[1][1:3]),
    "scurve": tuple(SHARED_COURSES[2][1:3]),
    "circle": tuple(SHARED_COURSES[3][1:3]),
    "random": None,
}

LAT_SCALE = 5.0
OBS_DIM = 15

METRIC_FIELDS = [
    "episode_id",
    "course",
    "direction",
    "reward",
    "steps",
    "success",
    "stop_reason",
    "precision",
    "stability",
    "dock_dist",
    "distance_to_goal",
    "heading_error_deg",
    "goal_distance_tolerance",
    "goal_heading_tolerance_deg",
    "min_dist_goal",
    "jackknife",
    "out_of_bounds",
    "dist_too_large",
    "angle_too_large",
    "path_progress",
    "terminated",
    "truncated",
]


def make_env(course, velocity):
    """Create the shared truck-trailer MDP environment."""
    raw_env = gym.make("TruckBackerUpper-v0")

    backend = GymBackerUpperBackend(
        raw_env,
        velocity=velocity,
        course=COURSES[course],
    )

    return TruckMDPEnv(backend), backend


def calculate_precision(lateral_errors):
    """Return mean absolute trailer lateral error in meters."""
    if not lateral_errors:
        return float("nan")

    return float(np.mean(lateral_errors))


def calculate_stability(steering_values):
    """Return mean absolute change in normalized steering."""
    if len(steering_values) < 2:
        return 0.0

    return float(np.mean(np.abs(np.diff(steering_values))))


def final_diagnostics(sim):
    """Extract final docking measurements from the simulator."""
    index = sim.sim_i - 1
    corners = sim._vehicle_corners(index)

    # Distance used by the simulator's success criterion.
    distance_to_goal = min(
        sim.path_planner.distance(sim.qg[:2], [cx, cy])
        for cx, cy in corners
    )

    heading_error = sim.path_planner.safe_minus(
        sim.qg[2],
        sim.psi_2[index],
    )

    return {
        "dock_dist": float(sim.dock_dist),
        "distance_to_goal": float(distance_to_goal),
        "heading_error_deg": float(
            np.degrees(abs(heading_error))
        ),
        "goal_distance_tolerance": float(sim.goal_dist_tol),
        "goal_heading_tolerance_deg": float(
            np.degrees(sim.goal_heading_tol)
        ),
        "min_dist_goal": float(sim.min_d),
        "jackknife": bool(sim.jackknife),
        "out_of_bounds": bool(sim.out_of_bounds),
        "dist_too_large": bool(sim.dist_too_large),
        "angle_too_large": bool(sim.angle_too_large),
        "path_progress": (
            f"{sim.last_index}/{len(sim.track_vector)}"
        ),
    }


def evaluate_episode(env, backend, model, episode_id, args):
    """Run one deterministic evaluation episode."""
    obs, info = env.reset(seed=args.seed + episode_id - 1)

    total_reward = 0.0
    lateral_errors = []
    steering_values = [float(obs[4])]

    terminated = False
    truncated = False
    steps = 0

    for steps in range(1, args.max_steps + 1):
        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += float(reward)
        lateral_errors.append(abs(float(obs[2])) * LAT_SCALE)
        steering_values.append(float(obs[4]))

        if terminated or truncated:
            break

    episode_finished = bool(terminated or truncated)
    success = episode_finished and bool(info.get("success", False))

    if not episode_finished:
        stop_reason = "evaluation_step_limit"
    elif info.get("stop_reason"):
        stop_reason = str(info["stop_reason"])
    elif success:
        stop_reason = "success"
    elif truncated:
        stop_reason = "times_up"
    else:
        stop_reason = "unknown"

    diagnostics = final_diagnostics(backend.sim)

    return {
        "episode_id": episode_id,
        "course": args.course,
        "direction": (
            "backward" if args.velocity < 0 else "forward"
        ),
        "reward": total_reward,
        "steps": steps,
        "success": success,
        "stop_reason": stop_reason,
        "precision": calculate_precision(lateral_errors),
        "stability": calculate_stability(steering_values),
        **diagnostics,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }


def save_results(path, records):
    """Save evaluation metrics without overwriting existing results."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=METRIC_FIELDS,
        )
        writer.writeheader()
        writer.writerows(records)


def print_summary(results, args, output_path):
    """Display aggregate evaluation metrics."""
    success_rate = float(np.mean([
        result["success"] for result in results
    ]))

    mean_reward = float(np.mean([
        result["reward"] for result in results
    ]))

    mean_precision = float(np.mean([
        result["precision"] for result in results
    ]))

    mean_stability = float(np.mean([
        result["stability"] for result in results
    ]))

    reasons = Counter(
        result["stop_reason"] for result in results
    )

    print("\n--- PPO Evaluation Summary ---")
    print(f"Course: {args.course}")
    print(f"Velocity: {args.velocity}")
    print(f"Episodes: {len(results)}")
    print(f"Success rate: {success_rate:.1%}")
    print(f"Mean reward: {mean_reward:.2f}")
    print(f"Mean lateral error: {mean_precision:.3f} m")
    print(f"Mean steering variation: {mean_stability:.4f}")
    print(f"Stop reasons: {dict(reasons)}")
    print(f"CSV saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained PPO truck-trailer agent."
    )

    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--course", choices=COURSES, default="straight")
    parser.add_argument("--velocity", type=float, default=-2.012)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=2500)
    parser.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()

    if args.episodes <= 0 or args.max_steps <= 0:
        parser.error("episodes and max-steps must be positive")

    if not np.isfinite(args.velocity) or args.velocity == 0:
        parser.error("velocity must be finite and nonzero")

    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")

    output_path = args.output or (
        args.model.parent / f"{args.model.stem}_evaluation_details.csv"
    )

    if output_path.exists():
        parser.error(
            f"Output already exists: {output_path}. "
            "Choose a different --output path."
        )

    print(f"\nLoading PPO model: {args.model}")
    model = PPO.load(str(args.model), device="cpu")

    if model.observation_space.shape != (OBS_DIM,):
        parser.error(
            f"Expected observation shape ({OBS_DIM},), "
            f"got {model.observation_space.shape}"
        )

    env, backend = make_env(args.course, args.velocity)

    results = []

    try:
        for episode_id in range(1, args.episodes + 1):
            result = evaluate_episode(
                env,
                backend,
                model,
                episode_id,
                args,
            )
            results.append(result)

            print(
                f"Episode {episode_id:3d} | "
                f"Success={result['success']} | "
                f"Reward={result['reward']:.2f} | "
                f"Steps={result['steps']} | "
                f"Reason={result['stop_reason']}"
            )

            print(
                f"   Dock distance={result['dock_dist']:.3f} m | "
                f"Goal distance={result['distance_to_goal']:.3f} m | "
                f"Heading error={result['heading_error_deg']:.2f} deg"
            )

    finally:
        env.close()

    save_results(output_path, results)
    print_summary(results, args, output_path)


if __name__ == "__main__":
    main()
