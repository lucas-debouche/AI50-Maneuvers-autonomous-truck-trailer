# AI50 — PPO experimental history and final results

**Project:** Autonomous truck–trailer maneuvers (UTBM AI50)  
**Algorithm:** Proximal Policy Optimization (PPO), Stable-Baselines3  
**Environment:** `TruckBackerUpper-v0` through the shared `GymBackerUpperBackend` and `TruckMDPEnv`  
**Updated:** 22 December 2026  
**Scope:** historical development trials **and** ten final PPO training runs. The later PPO/DDPG comparison is outside this document.

## 1. Executive summary

The **final** PPO experiments consist of **ten independently initialized agents**: `straight`, `turn`, `scurve`, `circle` in both forward and reverse, plus `random` in both directions. All final models used the same PPO architecture and hyperparameters. They were trained **from scratch**, without DDPG weights, imitation learning, DAgger, demonstrations or curriculum initialization.

- The eight fixed tasks met the stopping criterion on their **individual, unchanged deterministic configurations**.
- Random forward trained for **100,000 timesteps**, and random backward for **110,000 timesteps**, before early stopping.
- For checkpoint selection, each random model was evaluated on **20 repeatable validation seeds (`1000–1019`)** per check.
- The selected `best.zip` policies were later evaluated **without further training** on **100 held-out seeds (`2000–2099`)**: **93% forward** and **89% backward**.

These independent random tests provide evidence of generalization to the tested scenarios, but not a guarantee for all possible trajectories or operating conditions. Each final training configuration used only **one training seed**, so variability across independent retrainings was not quantified.

## 2. Shared MDP and architecture

The current trainer constructs its environment through the same shared MDP used by the rest of the project:

```python
import gymnasium as gym
from gym_truck_backerupper.mdp.wrap_env import GymBackerUpperBackend, TruckMDPEnv

raw = gym.make("TruckBackerUpper-v0")
backend = GymBackerUpperBackend(raw, velocity=velocity, course=COURSES[course_name])
env = TruckMDPEnv(backend)
```

- **Observation:** 15 continuous features (tracking errors, vehicle configuration, preview points, goal-relative information).
- **Action:** one normalized steering command in `[-1, 1]`, representing approximately ±45° physical steering.
- **Velocity:** `+2.012 m/s` forward; `-2.012 m/s` backward, constant per episode.
- **Reward, termination and dynamics:** project shared MDP/simulator settings; no PPO-specific terminal reward in the final trainer.
- **Courses:** four predefined configurations taken from shared `course_utils.COURSES`, plus `random=None`, which lets the simulator generate courses on reset.

For historical experiments, courses and/or reward definitions may have differed; do not merge historical performance values into a direct numerical comparison with the ten final runs.

## 3. Final PPO training setup (used for all ten final models)

| Hyperparameter | Value |
|---|---:|
| Algorithm | PPO (`MlpPolicy`, Stable-Baselines3) |
| Policy / value networks | `[256,256]` / `[256,256]` |
| Hidden activation | `ReLU` |
| Learning rate | `0.0003` |
| `n_steps` | `1024` |
| Batch size | `128` |
| `n_epochs` | `10` |
| `gamma` | `0.99` |
| `gae_lambda` | `0.95` |
| PPO `clip_range` | `0.20` |
| `log_std_init` | `-1` |
| Parallel environments | `1` |
| Initialization | From scratch |

Unlike **script defaults from older experiments**, these are the parameters actually passed to the final runs. The current `ppo/train_ppo.py` defaults for learning rate, `n_steps`, and batch size were aligned with these values *after* training; the models themselves were not modified.

### Fixed-course evaluation

- A single deterministic rollout on the unchanged course, **every 5,000 timesteps**.
- Stop after **4 consecutive successful evaluations**.
- Best checkpoint selected by success first, then reward (ties).
- These evaluations are **not independent repeats** and must not be reported as robust success rates.

### Random-course evaluation

- **20 deterministic evaluation episodes** on seeds `1000–1019` **at every checkpoint** (same validation set each time).
- Eval interval **10,000 timesteps**.
- Early stop: **≥18/20 successes (90%) for 3 consecutive checkpoints**.
- Best checkpoint selected by validation success rate first, then average reward.
- The validation set is used to select checkpoints; an additional held-out set was used for the final test.

## 4. Final eight predefined-course runs

**Stopping timesteps**, as reported when each final run finished:

| Course | Forward stopping steps | Reverse stopping steps |
|---|---:|---:|
| `straight` | 60,000 | 50,000 |
| `turn` | 50,000 | 80,000 |
| `scurve` | 85,000 | 95,000 |
| `circle` (roundabout-like) | 90,000 | 145,000 |

| Maneuver | Final run directory | Recommended checkpoint |
|---|---|---|
| Straight Forward | `ppo_straight_fwd_hyperparam_test_s0` | `last.zip` |
| Straight Backward | `ppo_straight_bwd_optimized_s1` | `last.zip` |
| Turn Forward | `ppo_turn_fwd_optimized_s2` | `last.zip` |
| Turn Backward | `ppo_turn_bwd_optimized_s3` | `last.zip` |
| S-Curve Forward | `ppo_scurve_fwd_optimized_s4` | `best.zip` |
| S-Curve Backward | `ppo_scurve_bwd_optimized_s5` | `best.zip` (same checkpoint as last) |
| Circle Forward | `ppo_circle_fwd_optimized_s6` | `best.zip` |
| Circle Backward | `ppo_circle_bwd_optimized_s7` | `best.zip` |

The **best checkpoint can occur before the stopping timestep**, since PPO learning is not strictly monotonic. For example, S-Curve Forward's selected `best.zip` is from around **60,000** steps, Circle Forward's from around **55,000**, and Circle Backward's from around **105,000** steps. The fixed-course success criterion was achieved for all eight, but only on the original deterministic task in each case.

### Recorded final fixed-course diagnostic examples

These are **checkpoint-specific deterministic measurements**, not population means over randomized initial states:

| Maneuver | Evaluated checkpoint | Reward | Mean lateral error | Final heading error |
|---|---|---:|---:|---:|
| Straight Forward | Last | 120.45 | 0.162 m | 3.81° |
| Straight Backward | Last | 123.24 | 0.334 m | 4.62° |
| Turn Forward | Last | 101.55 | 0.662 m | 9.11° |
| Turn Backward | Last | 110.47 | 0.650 m | 7.23° |
| S-Curve Forward | Best | 99.67 | 0.868 m | 3.22° |
| S-Curve Backward | Best/Last | 102.80 | 0.850 m | 1.65° |
| Circle Forward | Best | 102.81 | 0.815 m | 2.36° |
| Circle Backward | Best | 96.80 | 0.753 m | 12.31° |

These diagnostic numbers originate from the earlier final-run evaluation summaries. They should be checked against the preserved run CSVs before publication as precise statistical measurements. The table above should **not** be compared directly to the historical six-case results in section 7.

## 5. Two final random-course runs

| Property | Random Forward | Random Backward |
|---|---:|---:|
| Run directory | `ppo_random_fwd_optimized_s8` | `ppo_random_bwd_optimized_s9` |
| Training seed | `8` | `9` |
| Direction / speed | Forward, `+2.012 m/s` | Reverse, `-2.012 m/s` |
| Early stopping timestep | `100,000` | `110,000` |
| Training successes (entire run) | `108/309` | `58/401` |
| Last validation success rate | `20/20` | `20/20` |
| Selected checkpoint | `best.zip` | `best.zip` |
| Selected `best.zip` timestep | `100,000` | `90,000` |

For forward, validation rates were **18/20 at 80k, 19/20 at 90k, 20/20 at 100k**, satisfying the three-check criterion. For backward, success was **20/20 at 90k, 100k and 110k**; the `best.zip` checkpoint at 90k achieved higher mean validation reward than the final checkpoint.

The training success fraction includes the early exploration period and episodes of different difficulty. It is **not** the final model success probability.

### Observed training failure reasons

| Reason | Random Forward | Random Backward |
|---|---:|---:|
| `dist_too_large` | 181 | 199 |
| `angle_too_large` | 11 | 96 |
| `jackknife` | 0 | 27 |
| `dock_miss` | 6 | 21 |
| `out_of_bounds` | 3 | 0 |
| `success` | 108 | 58 |
| **Total** | **309** | **401** |

## 6. Independent 100-seed random generalization test

**Protocol:** Load each run's selected `best.zip` with Stable-Baselines3, instantiate `make_env("random", velocity)`, and reset for **each** seed in `range(2000,2100)`. Execute `model.predict(obs, deterministic=True)` repeatedly until episode termination (safety limit 3,000 simulation steps), recording success, reward, episode steps and stop reason. **No learning occurs in this procedure.**

These seeds differ from the 20 validation seeds used for checkpoint selection. The same seed indices were used for both driving directions, although each direction has a different trained model and velocity.

| Metric | Forward `best.zip` | Backward `best.zip` |
|---|---:|---:|
| Test episodes | 100 | 100 |
| Successful dockings | **93** | **89** |
| Success rate | **93%** | **89%** |
| Mean episode reward | 62.91 | 74.71 |
| Mean episode steps | 717.2 | 801.5 |
| Failed episodes | 7 | 11 |

**Holdout failure reasons:**

| Failure reason | Forward | Backward |
|---|---:|---:|
| `angle_too_large` | 4 | 6 |
| `dock_miss` | 3 | 5 |
| All other failure types | 0 | 0 |

The held-out results come from the **CSV test outputs**, not from metadata embedded in `best.zip`. The three local outputs are:

```text
ppo/holdout_evaluation/
    random_forward_100_seeds.csv
    random_backward_100_seeds.csv
    summary.csv
```

**Reproducibility caveat:** the independent holdout was executed as an inline Python script (pasted into PowerShell); it is **not yet versioned as a dedicated script in `ppo/`**. The CSVs and model checkpoints may not be present on GitHub if excluded by `.gitignore`. Sharing both the test script and weights is recommended for external reproduction.

**Interpretation:** Forward achieved a 93% success rate and backward 89% on this *particular* independent test sample. The four-percentage-point difference does not by itself establish statistically significant superiority. These values should not be extrapolated to all possible maneuvers.

## 7. Historical development trials — not the final ten-run configuration

This section preserves previous development evidence. **Do not treat the trials below as the ten final experiments or as results obtained by the current `train_ppo.py`.** Some used different parameters, reward trials, environment revisions and/or training budgets.

### Historical configuration comparison

| Parameter | Early baseline (historical) | Initial Option A (historical) | Final ten-run configuration |
|---|---:|---:|---:|
| Actor / critic hidden layers | 64 × 64 | 256 × 256 | **256 × 256** |
| Activation | Tanh | ReLU | **ReLU** |
| Learning rate | 3e-4 | 1e-4 | **3e-4** |
| `n_steps` | 512 | 2048 | **1024** |
| Batch size | 64 | 256 | **128** |
| Optimization epochs | 4 | 10 | **10** |
| `log_std_init` | -2 | -1 | **-1** |

The earlier trials were not controlled one-factor ablations. The effect of any single hyperparameter cannot be isolated from those comparisons.

### Previously documented six successful fixed-case results

The following measurements come from **earlier checkpoints**, before the eight final fixed runs listed in section 4. They remain part of the development history but are **not the report's final PPO evaluation table**.

| Historical maneuver | Reward | Mean lateral error | Result |
|---|---:|---:|---|
| Straight Forward | +124.32 | 0.025 m | Success on fixed scenario |
| Straight Backward | +122.67 | 0.390 m | Success on fixed scenario |
| Turn Forward | +107.02 | 0.609 m | Success on fixed scenario |
| Turn Backward | +94.54 | 1.029 m | Success on fixed scenario |
| S-Curve Forward | +90.50 | 1.095 m | Success on fixed scenario |
| S-Curve Backward | +71.44 | 1.290 m | Success on fixed scenario |

### Other documented earlier attempts

| Historical trial | Observation / lesson |
|---|---|
| Early baseline Straight Forward and Backward | Both fixed tasks succeeded. |
| Baseline Turn Backward at 200k | Zero successful training episodes (0/1069), and the fixed deterministic evaluation failed. |
| Alternate PPO-specific reward shaping on Turn Backward | Failed within the tested 50k budgets; not used in final experiments. |
| Increased exploration on Turn Backward | Did not solve the course within that 50k trial. |
| Baseline Turn Forward at 50k | Failed fixed evaluation. |
| Turn Forward at reduced speed | Failed within 50k trial. |
| Baseline S-Curve Forward at very short budget | Fixed evaluation failed. |
| Geometric curriculum proposal | Intermediate points were explored, but **no curriculum training was used** for the final PPO models. |
| Behavioral cloning / DAgger experiments | Separate from final PPO-only learning; **not used to initialize the final PPO models**. |

Failed historical trials do not prove that the earlier architecture is fundamentally unable to solve these tasks; they document outcomes under particular conditions.

## 8. Metrics, plots and checkpoints

Current per-run outputs (when recorded) include:

- `metrics.csv`: one record per training episode with reward, success, `stop_reason`, precision, stability, episode steps and cumulative timesteps.
- `eval_history.csv`: per-checkpoint evaluation results (fixed-course and random-course CSVs have **different schemas**).
- `random_eval_details.csv`: one evaluation row per seed and checkpoint, **random mode only**.
- `progress.csv`: Stable-Baselines3 optimization metrics (e.g. train loss, value loss, approximate KL).
- `best.zip`, `last.zip`: saved PPO models.
- `params.json`: experiment settings; verify these for exact command-line arguments and training budget.

The episode-level `loss` field in `metrics.csv` was unpopulated (`NaN`) for the historical final runs; this is not zero loss. Use `progress.csv` when plotting PPO optimization losses from later logger-enabled runs.

Plotting utilities are `ppo/plot_ppo_metrics.py` (shared episode metrics) and `ppo/plot_ppo_timesteps.py` (time-based trends). Random mode requires correct `success_rate` / `mean_reward` interpretation, not the fixed-mode `success` / `reward` labels.

## 9. Reproducing and maintaining the project

The supported current trainer is:

```powershell
python -m ppo.train_ppo --help
```

Example configuration for a **new** random forward run:

```powershell
python -m ppo.train_ppo `
    --course random `
    --velocity 2.012 `
    --timesteps 1000000 `
    --eval-every 10000 `
    --early-stop-patience 3 `
    --learning-rate 0.0003 `
    --n-steps 1024 `
    --batch-size 128 `
    --seed 8 `
    --run-name ppo_random_fwd_reproduction_new
```

This example starts **new training** and is **not needed to verify the existing results**. The current trainer is the consolidated form of the former `train_ppo_option_a.py`; the older baseline `train_ppo.py` was removed/replaced. Use new run names to protect existing outputs.

For reproducible historical results, retain the original commit/checkpoints/metrics; changing the current script's defaults does not retroactively alter earlier experiments.

## 10. Limits and future work

- One seed per final training configuration: no statistical estimate of independent training-run variation.
- Fixed courses tested on a single unchanged deterministic reference configuration, not many varied starts.
- Random held-out sample of 100 test scenarios per direction; additional seeds or environmental disturbances could reveal different performance.
- Fixed forward/reverse speed, only one steering action; no variable-speed control.
- PPO/DDPG numerical comparison should be done **later**, with the same MDP and simulator revision, scenario distribution, evaluation policy, seed protocol, horizon and metrics.
- For GitHub reproducibility, add a tracked `evaluate_random_holdout.py` and provide checkpoints/CSV test data through an appropriate distribution mechanism.

**No new PPO training is required to document the ten completed final runs.**
