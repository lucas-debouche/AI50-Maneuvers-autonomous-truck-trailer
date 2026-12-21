# AI50 — PPO: experimental results and final reproducible setup

**Project:** Autonomous truck–trailer maneuvers (UTBM AI50)

**Method:** Proximal Policy Optimization (PPO), Stable-Baselines3

**Environment:** `TruckBackerUpper-v0` through the shared `GymBackerUpperBackend` and `TruckMDPEnv`

**Updated:** 19 December 2026

**Scope:** fixed-course, deterministic evaluation. **These results do not establish robustness to different initial conditions.**

## 1. Executive summary

PPO trained **from scratch using reinforcement learning only** achieved at least one successful deterministic evaluation on **all six** prescribed combinations of trajectory (`straight`, `turn`, `scurve`) and direction (forward / backward). No DDPG demonstrations, behavioral cloning, DAgger, or curriculum were used to train the final PPO models.

The initial small-network PPO configuration worked on both straight courses but failed on curved courses within the tested budgets. A second configuration, named **Option A**, learned all four curved courses. Because multiple hyperparameters changed simultaneously, we **cannot attribute the improvement to any one parameter**.

## 2. Shared MDP and task definition

The training scripts instantiate the same shared MDP wrapper:

```python
from gym_truck_backerupper.mdp.wrap_env import GymBackerUpperBackend, TruckMDPEnv

raw = gym.make("TruckBackerUpper-v0")
backend = GymBackerUpperBackend(raw, velocity=velocity, course=COURSES[course_name])
env = TruckMDPEnv(backend)
```

- **Observation space:** 15 values provided by `TruckMDPEnv`.
- **Action space:** normalized steering action corresponding to approximately ±45° physical steering.
- **Speed:** +2.012 m/s for forward, −2.012 m/s for backward.
- **Reward, dynamics, and termination:** defaults of the shared MDP / simulator; no custom reward in final Option A scripts.
- **Courses:**
  - `straight`: `(28, 0, 180°) → (−28, 0, 180°)`
  - `turn`: `(28, −18, 180°) → (−8, 22, 90°)`
  - `scurve`: `(30, −16, 180°) → (−30, 16, 180°)`

This confirms the import and construction path used by PPO. For a strict PPO–DDPG comparison, verify that both runs used the **same MDP commit/version**, reward settings, trajectories, and evaluation code.

## 3. PPO configurations

| Hyperparameter | Initial PPO | Option A (curved maneuvers) |
|---|---|---|
| Actor/Critic networks | 64 × 64 | 256 × 256 |
| Hidden activation | Tanh | ReLU |
| Learning rate | `3e-4` | `1e-4` |
| `n_steps` | 512 | 2048 |
| Batch size | 64 | 256 |
| `n_epochs` | 4 | 10 |
| Initial `log_std` | −2.0 | −1.0 |
| Reward | Shared MDP default | Shared MDP default |
| Training initialization | From scratch | From scratch |

**Option A experiment settings:** `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, training seed `3`, 120,000 requested timesteps, and a fixed deterministic evaluation using seed `42` every 10,000 timesteps. The baseline and Option A results were obtained with different settings and budgets: this is not a one-parameter-at-a-time comparison.

## 4. Final successful maneuvers (fixed deterministic evaluation)

| Maneuver | PPO configuration | Reward | Steps | Mean lateral error | Goal distance | Final heading error | Dock distance | Result |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Straight Forward | Initial PPO | +124.32 | 249 | 0.025 m | 1.454 m | 0.44° | — | Success |
| Straight Backward | Initial PPO | +122.67 | 335 | 0.390 m | 0.562 m | 7.76° | — | Success |
| Turn Forward | Option A | +107.02 | 368 | 0.609 m | 0.019 m | 6.75° | 0.018 m | Success |
| Turn Backward | Option A | +94.54 | 460 | 1.029 m | 0.594 m | 8.47° | 0.007 m | Success |
| S-Curve Forward | Option A | +90.50 | 409 | 1.095 m | 0.781 m | 2.59° | 0.112 m | Success |
| S-Curve Backward | Option A | +71.44 | 547 | 1.290 m | 0.473 m | 19.11° | 0.041 m | Success |

**Interpretation:** Six of six scenario/checkpoint combinations had successful deterministic rollouts. Three repeated deterministic runs of an unchanged scenario yield the same result and **must not** be interpreted as three independent robustness tests. The S-Curve Backward final heading error (19.11°) is close to the simulator's 20° success threshold.

### Trained PPO checkpoints

| Maneuver | Best model path |
|---|---|
| Straight Forward | `ppo/runs/ppo_straight_forward_smoke_5k/best.zip` |
| Straight Backward | `ppo/runs/ppo_v2_straight_backward_200k/best.zip` |
| Turn Forward | `ppo/runs/ppo_turn_forward_option_a_120k/best.zip` |
| Turn Backward | `ppo/runs/ppo_turn_backward_option_a_120k/best.zip` |
| S-Curve Forward | `ppo/runs/ppo_scurve_forward_option_a_120k/best.zip` |
| S-Curve Backward | `ppo/runs/ppo_scurve_backward_option_a_120k/best.zip` |

**Model checkpoints:** The best checkpoint for each maneuver is saved under `ppo/runs/` and can be evaluated using `evaluate_ppo.py`. Pretrained checkpoints are provided separately from the source code.

## 5. Option A training history

| Maneuver | Requested steps | First successful deterministic evaluation | Best saved checkpoint (step, reward) | Successful training episodes |
|---|---:|---:|---:|---:|
| Turn Backward | 120,000 | 110k | 110k, reward +94.54 | 49 / 426 (11.5%) |
| S-Curve Forward | 120,000 | 100k | 120k, reward +90.50 | 64 / 706 (9.1%) |
| Turn Forward | 120,000 | 70k | 120k, reward +107.02 | 69 / 450 (15.3%) |
| S-Curve Backward | 120,000 | 120k | 120k, reward +71.44 | 15 / 779 (1.9%) |

**How to read these results:**
- **Turn Forward:** The 70k evaluation succeeded, the 80k and 90k evaluations failed, and the 100k–120k evaluations succeeded. Continued training can change a previously successful policy; saving intermediate best checkpoints is therefore important.
- **S-Curve Backward:** The fixed evaluation succeeded at 120k. Its 110k evaluation reached the dock area but ended with `dock_miss`. It is a confirmed success on the fixed scenario, although robustness remains untested.
- **Training success counts** include all episodes from early training through the end, while the policy is changing. They are **not** the final checkpoint’s success probability.

## 6. Earlier trials and failed approaches

| Trial | Outcome and lesson |
|---|---|
| Initial PPO — Straight Forward (~5k) | Successful on fixed scenario. |
| Initial PPO — Straight Backward (200k) | Successful; best checkpoint from the run. |
| Initial PPO — Turn Backward (200k) | No successful training episodes (0 / 1069); fixed deterministic evaluation failed. |
| PPO Turn Backward with alternate reward shaping (50k trials) | Not successful in tested budgets. These are exploratory reward variants, **not** the final shared-reward configuration. |
| PPO Turn Backward with increased exploration (50k) | Not successful; altering initial exploration alone did not solve the course in this trial. |
| Initial PPO — Turn Forward (50k) | Failed fixed evaluation. |
| Turn Forward at a lower forward speed (50k) | Failed fixed evaluation. |
| Initial PPO — S-Curve Forward (~5k) | Failed fixed evaluation; very limited training budget. |
| Proposed geometric curriculum | Validated intermediate start points at 10%, 20%, 30% of Turn Backward reference, but **did not use curriculum to train final models**. |
| PPO-network initialization with DDPG demonstrations (BC, then DAgger) | Separate supervised/imitation experiments; a DAgger model succeeded. **Not PPO-only RL and excluded from final PPO success claims.** |

Failed results are meaningful within their budgets and settings; they do not prove the initial PPO architecture is intrinsically unable to learn these tasks.

## 7. Reproducibility

**General training script (final location):** `ppo/train_ppo_option_a.py` (shared MDP, Option A parameters, starts from scratch). Example:

```powershell
python -m ppo.train_ppo_option_a --course turn --velocity 2.012 --timesteps 120000 --eval-every 10000 --seed 3 --run-name ppo_turn_forward_reproduction
```

To reproduce other Option A experiments, select the desired course (`turn` or `scurve`) and driving direction using `--course` and `--velocity`.

The straight maneuvers were trained using the initial PPO configuration, while the four curved maneuvers were trained using Option A.

**Evaluation example:**

```powershell
python ppo/evaluate_ppo.py --model ppo/runs/ppo_turn_forward_option_a_120k/best.zip --course turn --velocity 2.012 --episodes 3 --output ppo/runs/ppo_turn_forward_option_a_120k/best_diagnostics.csv
```

Verify the versions of Python, Gym/Gymnasium, Stable-Baselines3, and the MDP commit for full reproducibility.

## 8. Future evaluation and improvements

1. Evaluate robustness using varied feasible initial poses, heading perturbations, noise, and/or multiple independent training seeds; report success rates with a clear test protocol.
2. Compare PPO and DDPG fairly on the same MDP revision, task and seed sets, episode limits, and metrics (success, reward, goal position and orientation, mean lateral error, steering smoothness, sample efficiency).
3. Assess whether S-Curve Backward needs fine-tuning: 1.290 m mean lateral error and a final orientation of 19.11° leave limited margin.

## 9. PPO deliverables

- `ppo/train_ppo.py`: original baseline trainer (straight-course results and baseline reproduction).
- `ppo/train_ppo_option_a.py`: generalized Option A trainer for the final curved-course configuration.
- `ppo/evaluate_ppo.py`: deterministic evaluation and metric export.
- `ppo/README.md`: installation, training, and evaluation instructions.
- `ppo/requirements.txt`: PPO dependencies.
- `ppo/RESULTATS_PPO.md`: experimental summary and measured results (this file).
- Six `best.zip` checkpoints: trained PPO policies used for the final maneuver evaluations.