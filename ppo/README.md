# PPO — Autonomous Truck-Trailer Maneuvering

## Overview

This module implements **Proximal Policy Optimization (PPO)** using Stable-Baselines3 for autonomous truck-trailer maneuvering.

PPO uses the project's shared MDP through `GymBackerUpperBackend` and `TruckMDPEnv`, including the common observation space, continuous steering actions, reward function and termination conditions.

The implementation supports:

- Straight, Turn and S-Curve trajectories.
- Forward and backward driving.
- PPO training from scratch.
- Periodic deterministic evaluation.
- Best and last checkpoint saving.
- Evaluation metrics and experiment tracking.

## 1. Installation

Run the following commands from the repository root with the project's Python environment activated:

```powershell
pip install -r ppo/requirements.txt
```

The PPO experiments were performed using **Stable-Baselines3 2.9.2**. The project's simulator and shared MDP must also be installed and importable.

## 2. PPO configurations

Two configurations were investigated.

| Parameter | Initial PPO (Baseline) | PPO Option A |
|---|---|---|
| Neural network | 64 × 64 | 256 × 256 |
| Activation | Tanh | ReLU |
| Learning rate | 3e-4 | 1e-4 |
| Rollout length (`n_steps`) | 512 | 2048 |
| Batch size | 64 | 256 |
| Optimization epochs | 4 | 10 |
| Initial log standard deviation | −2.0 | −1.0 |

Option A also uses `gamma=0.99`, `gae_lambda=0.95` and `clip_range=0.2`.

The original configuration succeeded on the Straight Forward and Straight Backward scenarios.

Option A was then developed to improve performance on curved trajectories. It succeeded on all four curved scenarios tested.

Multiple hyperparameters were changed simultaneously, so their individual contributions have not been isolated experimentally.

## 3. Training

All commands are executed from the repository root.

### Initial PPO configuration

Example: Straight Backward.

```powershell
python ppo/train_ppo.py --course straight --velocity -2.012 --timesteps 200000 --eval-every 10000 --n-eval 10 --seed 42 --log-std-init -2.0 --learning-rate 0.0003 --n-steps 512 --run-name ppo_straight_backward_reproduction
```

### PPO Option A — Recommended for curved maneuvers

Example: Turn Backward.

```powershell
python -m ppo.train_ppo_option_a --course turn --velocity -2.012 --timesteps 120000 --eval-every 10000 --seed 3 --run-name ppo_turn_backward_reproduction
```

To train other trajectories, use:

- `--course straight`, `turn`, or `scurve`.
- `--velocity 2.012` for forward motion.
- `--velocity -2.012` for backward motion.

Always select a new `--run-name` to preserve existing training outputs.

Each Option A training run starts from a newly initialized PPO policy. No DDPG demonstrations or imitation learning are used.

## 4. Evaluation

Example: Evaluate the trained Turn Backward checkpoint.

```powershell
python ppo/evaluate_ppo.py --model ppo/runs/ppo_turn_backward_option_a_120k/best.zip --course turn --velocity -2.012 --episodes 3 --output ppo/runs/ppo_turn_backward_option_a_120k/best_diagnostics.csv
```

The evaluator reports:

- Success rate.
- Cumulative reward.
- Mean lateral tracking error.
- Mean steering variation.
- Final distance to the goal.
- Docking distance.
- Final heading error.
- Termination reason.

Repeated deterministic evaluations on an unchanged scenario are not independent robustness tests.

## 5. Results

PPO successfully completed all six fixed evaluation scenarios.

| Maneuver | Velocity (m/s) | Reward | Mean lateral error (m) |
|---|---:|---:|---:|
| Straight Forward | +2.012 | +124.32 | 0.025 |
| Straight Backward | −2.012 | +122.67 | 0.390 |
| Turn Forward | +2.012 | +107.02 | 0.609 |
| Turn Backward | −2.012 | +94.54 | 1.029 |
| S-Curve Forward | +2.012 | +90.50 | 1.095 |
| S-Curve Backward | −2.012 | +71.44 | 1.290 |

The straight courses were solved using the initial PPO configuration. The four curved courses were solved using Option A.

These results demonstrate successful fixed-scenario maneuvers, not generalization to arbitrary initial states.

For the complete experimental history, failed experiments, hyperparameter changes and detailed metrics, see **[RESULTATS_PPO.md](RESULTATS_PPO.md)**.

## 6. Training outputs

The Option A trainer saves outputs under:

```text
ppo/runs/<run_name>/
    best.zip
    last.zip
    params.json
    eval_history.csv
    train.monitor.csv
```

Additional diagnostic CSV files can be generated with `evaluate_ppo.py`.

The baseline trainer uses its own training and metrics output structure.

Trained checkpoint weights are preserved separately when not included in the repository.

## 7. Remaining validation

The following tasks are recommended before a final algorithm comparison:

1. Test robustness under varied initial conditions.
2. Validate evaluation consistency across PPO and DDPG.
3. Compare success rate, reward, trajectory precision and steering stability.
4. Investigate potential improvements to S-Curve Backward, particularly final orientation accuracy.

## 8. Main files

| File | Purpose |
|---|---|
| `train_ppo.py` | Initial PPO training configuration |
| `train_ppo_option_a.py` | Generalized Option A trainer |
| `evaluate_ppo.py` | Checkpoint evaluation |
| `RESULTATS_PPO.md` | Complete experimental results |
| `requirements.txt` | PPO dependencies |

**AI50 — Deep Reinforcement Learning for Autonomous Truck-Trailer Maneuvering**