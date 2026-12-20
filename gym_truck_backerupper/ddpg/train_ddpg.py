"""Train DDPG on the TruckMDPEnv (15-dim state, steering in [-1, 1]).

Run from the repo root:
    python -m train.train_ddpg --course straight --velocity -2.012 --episodes 500
"""
import argparse
import os
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import gym_truck_backerupper  # noqa: F401  (registers TruckBackerUpper-v0)
from mdp.wrap_env import GymBackerUpperBackend, TruckMDPEnv
from mdp.truck_mdp import ObsConfig
from metrics.model.training_run_episode_metrics import TrainingRunEpisodeMetrics
from metrics.model.training_run_metrics import TrainingRunMetrics
from metrics.metrics_writer import save_training_episode_metrics, save_training_run_params
from train.imitation_learning.course_utils import COURSES

from .ddpg import DDPGAgent
from .replay_buffer import ReplayBuffer


LAT_SCALE = ObsConfig().lat_scale


def _get_course(course_name):
    if course_name == "straight":
        return COURSES[0][1:3]
    elif course_name == "turn":
        return COURSES[1][1:3]
    elif course_name == "scurve":
        return COURSES[2][1:3]
    elif course_name == "circle":
        return COURSES[3][1:3]
    elif course_name == "random":
        return None
    else:
        raise ValueError(f"Unknown course name: {course_name}")



def make_env(course_name, velocity) -> TruckMDPEnv:
    raw = gym.make("TruckBackerUpper-v0")
    course = _get_course(course_name)
    backend = GymBackerUpperBackend(raw, velocity=velocity, course=course)
    return TruckMDPEnv(backend)




def run_episode(env: TruckMDPEnv, agent: DDPGAgent, buffer: ReplayBuffer, sigma, total_steps, warmup, batch_size, first_seed=None, train=True):
    qs =[]
    obs, _ = env.reset(seed=first_seed)
    ep_reward, losses, lat_errs, steer, terminated, truncated = 0.0, [], [], [obs[4]], False, False
    info, done = {}, False
    
    while not done:
        if train and total_steps < warmup:
            action = env.action_space.sample()          # pure exploration at the start
        else:
            action = agent.act(obs, noise_sigma=sigma if train else 0.0)
        obs2, r, terminated, truncated, info = env.step(action)
        if train:
            buffer.add(obs, action, r, obs2, terminated)
            if total_steps >= warmup and len(buffer) >= batch_size:
                lc,la = agent.update(buffer.sample(batch_size))
                losses.append(lc)
                qs.append(la)
            total_steps += 1
        ep_reward += r
        lat_errs.append(abs(obs2[2]) * LAT_SCALE)
        steer.append(obs2[4])
        obs, done = obs2, bool(terminated or truncated)
    precision = float(np.mean(lat_errs))                     # mean |lateral error| in metres
    stability = float(np.mean(np.abs(np.diff(steer))))       # mean steering variation (zig-zag)
    stop_reason = str(info.get("stop_reason") or "")
    if not stop_reason:
        if info.get("success"):
            stop_reason = "success"
        elif truncated:
            stop_reason = "times_up"
        else:
            stop_reason = "unknown"
    
    return ep_reward, (float(np.mean(losses)) if losses else float("nan")), \
        bool(info.get("success", False)), stop_reason, precision, stability, total_steps, float(np.mean(qs)) if qs else float("nan")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--course", default="straight")
    p.add_argument("--velocity", type=float, default=-2.012, help="<0 reverse, >0 forward")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--warmup", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--sigma-start", type=float, default=0.3)
    p.add_argument("--sigma-end", type=float, default=0.05)
    p.add_argument("--sigma-decay-steps", type=int, default=100_000)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument(
        "--n-eval",
        type=int,
        default=20,
        help="evaluation episodes per checkpoint (default: 20)",
    )
    p.add_argument(
        "--success-threshold",
        type=float,
        default=0.9,
        help="success rate required at an evaluation checkpoint to count toward early stopping",
    )
    p.add_argument(
        "--early-stop-patience",
        type=int,
        default=3,
        help="consecutive evaluation checkpoints meeting the success threshold before stopping (0 disables)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default="ddpg_straight_reverse")
    p.add_argument("--init-actor", default=None, help="BC actor weights (.pt) for Imitation init")
    p.add_argument("--demos", default=None, help="npz with s,a,r,s2,done (see README)")
    args = p.parse_args()
    if args.n_eval <= 0:
        p.error("--n-eval must be a positive integer")
    if args.eval_every <= 0:
        p.error("--eval-every must be a positive integer")
    if not 0.0 < args.success_threshold <= 1.0:
        p.error("--success-threshold must be greater than 0 and at most 1")
    if args.early_stop_patience < 0:
        p.error("--early-stop-patience must be non-negative")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env, eval_env = make_env(args.course, args.velocity), make_env(args.course, args.velocity)
    env.action_space.seed(args.seed); #eval_env.action_space.seed(args.seed)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]

    agent = DDPGAgent(obs_dim, act_dim)
    buffer = ReplayBuffer(obs_dim, act_dim)
    if args.init_actor:
        agent.load_actor(args.init_actor)
    if args.demos:
        d = np.load(args.demos)
        buffer.add_demonstrations(d["s"], d["a"], d["r"], d["s2"], d["done"])
        print(f"{buffer.n_demo} demonstration transitions loaded")

    out_dir = os.path.join("runs", args.run_name); 
    os.makedirs(out_dir, exist_ok=True)
    metrics_path = Path(out_dir) / "metrics.csv"
    params_path = Path(out_dir) / "params.json"

    save_training_run_params(params_path, args.__dict__)

    training_run = TrainingRunMetrics(
        run_name=args.run_name,
        training_episodes=[]
    )

    total_steps = 0
    best_eval_success, best_eval_reward = -1.0, float("-inf")
    successful_evals = 0
    for ep in range(1, args.episodes + 1):
        frac = min(1.0, total_steps / args.sigma_decay_steps)
        sigma = args.sigma_start + frac * (args.sigma_end - args.sigma_start)

        R, loss, ok, stop_reason, prec, stab, new_total_steps, qs = run_episode(env, agent, buffer, sigma, total_steps,
                                                           args.warmup, args.batch_size,
                                                           first_seed=args.seed if ep == 1 else None)

        steps_nb = new_total_steps - total_steps
        total_steps = new_total_steps

        episode_metrics = TrainingRunEpisodeMetrics(
            ep_id=ep,
            reward=R,
            loss=loss,
            success=ok,
            stop_reason=stop_reason,
            precision=prec,
            stability=stab,
            steps_nb=steps_nb,
            total_steps=total_steps,
            steps_metrics=None
        )

        training_run.training_episodes.append(
            episode_metrics
        )

        save_training_episode_metrics(
            metrics_path,
            episode=episode_metrics,
            save_steps=False
        )
        print(f"ep {ep:4d} | steps {total_steps:7d} | R {R:9.1f} | loss {loss:8.3f} | "
              f"success {ok} | stop reason: {stop_reason} | |e_lat| {prec:5.2f} m | sigma {sigma:.2f}")

        if ep % args.eval_every == 0:
            evals = [
                run_episode(eval_env, agent, buffer, 0.0, 0, 0, 0, train=False)
                for _ in range(args.n_eval)
            ]
            mean_r = float(np.mean([e[0] for e in evals]))
            sr = float(np.mean([e[2] for e in evals]))
            successes = sum(e[2] for e in evals)
            print(f"   >>> eval success rate: {successes}/{args.n_eval} ({sr:.0%})")
            agent.save(os.path.join(out_dir, "last.pt"))
            if (sr, mean_r) > (best_eval_success, best_eval_reward):
                best_eval_success, best_eval_reward = sr, mean_r
                agent.save(os.path.join(out_dir, "best.pt"))
            if args.early_stop_patience:
                if sr >= args.success_threshold:
                    successful_evals += 1
                else:
                    successful_evals = 0
                print(
                    f"      early-stop condition: {successful_evals}/"
                    f"{args.early_stop_patience} consecutive evaluations "
                    f"at >= {args.success_threshold:.0%}"
                )
                if successful_evals >= args.early_stop_patience:
                    print(
                        f"   >>> stopping early: success rate stayed at or above "
                        f"{args.success_threshold:.0%} for "
                        f"{args.early_stop_patience} evaluations"
                    )
                    break
    env.close(); eval_env.close()


if __name__ == "__main__":
    main()
