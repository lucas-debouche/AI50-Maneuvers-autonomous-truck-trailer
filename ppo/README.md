
# PPO — Autonomous Truck-Trailer Maneuvering

This module implements Proximal Policy Optimization (PPO) for autonomous truck-trailer maneuvering using the project's shared Markov Decision Process (MDP).

## Features

- PPO training with Stable-Baselines3.
- Forward and reverse maneuvers.
- Straight, turn, S-curve and random courses.
- Configurable learning rate, rollout length and exploration.
- Periodic deterministic evaluation.
- Automatic best-model checkpoint selection based on success rate, then mean reward.
- Integration with the project's common training metrics system.
- Episode-level and step-level metrics.

## Training

Run from the repository root:

```powershell
python ppo/train_ppo.py --course straight --velocity -2.012 --timesteps 200000 --eval-every 10000 --n-eval 10 --seed 42 --log-std-init -2.0 --learning-rate 0.0003 --n-steps 512 --run-name ppo_straight_backward
```

A negative velocity corresponds to reverse motion.

Available courses:

- `straight`
- `turn`
- `scurve`
- `random`

## Evaluation

Evaluate a saved checkpoint:

```powershell
python ppo/evaluate_ppo.py --model ppo/runs/ppo_straight_backward/best.zip --course straight --velocity -2.012 --episodes 10 --seed 100
```

The evaluator reports:

- Success rate.
- Mean cumulative reward.
- Mean lateral tracking error.
- Docking distance and distance to the goal.
- Final heading error.
- Termination reason.

## Training outputs

Each training run produces:

```text
ppo/runs/<run_name>/
├── best.zip
├── last.zip
├── train_metrics.csv
├── eval_metrics.csv
└── metrics/
    ├── episodes_results.csv
    └── episodes/
        ├── 1.csv
        ├── 2.csv
        └── ...
```

The common metrics files use semicolon-separated CSV format.

`episodes_results.csv` contains episode-level reward, loss, success, precision and stability.

Each file under `episodes/` contains the observations, action, reward, next observations and termination flags for individual transitions.

**Note:** Episode-level PPO loss is currently recorded as `NaN`. PPO optimization losses are computed per rollout update rather than per episode.

## Checkpoints

- `best.zip`: the checkpoint with the highest deterministic evaluation success rate, using mean reward as a tie-breaker.
- `last.zip`: the last trained checkpoint.

## Current validation

PPO has been validated on the fixed straight-backward course with a velocity of `-2.012`.

A reference experiment using 200,000 timesteps, a learning rate of `3e-4` and `n_steps=512` produced a checkpoint at approximately 140,000 timesteps that succeeded on the fixed deterministic evaluation scenario.

Generalization to perturbed initial conditions and other courses remains to be validated.
