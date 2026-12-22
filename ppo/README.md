# PPO — Autonomous Truck–Trailer Maneuvering

This directory contains the **Proximal Policy Optimization (PPO)** implementation for the AI50 project. PPO is trained from scratch with Stable-Baselines3 on the project's shared `TruckMDPEnv`. It uses the shared MDP observations, reward and episode termination rules; it does not rely on imitation-learning demonstrations or DDPG weights.

## 1. Supported scenarios

| Course argument | Description | Driving directions |
|---|---|---|
| `straight` | Straight reference path | Forward / reverse |
| `turn` | Curved turn | Forward / reverse |
| `scurve` | S-shaped path | Forward / reverse |
| `circle` | Roundabout-like path | Forward / reverse |
| `random` | New simulator-generated start/goal configuration on reset | Forward / reverse |

Forward velocity is `+2.012 m/s`; reverse velocity is `-2.012 m/s`. Speed is fixed within an episode. One policy is trained **per course and direction**; these are not one universal policy.

### Architecture

- **Observation:** 15-dimensional vector from the shared MDP.
- **Action:** one continuous normalized steering command in `[-1, 1]`, converted by the environment to approximately `[-45°, +45°]`.
- **Actor:** two hidden layers of 256 neurons, ReLU; Gaussian steering policy, `log_std_init=-1`.
- **Critic:** two hidden layers of 256 neurons, ReLU; state-value estimate.
- **Training:** stochastic policy actions; **evaluation:** deterministic actions.

## 2. Setup

Run commands **from the repository root** with the correct Python environment activated. Install the project simulator/shared MDP and PPO dependencies:

```powershell
pip install -r ppo/requirements.txt
python -m ppo.train_ppo --help
```

The earlier project documentation reported **Stable-Baselines3 2.9.2** for its experiments. For exact reproducibility, also record the installed Python, PyTorch, Gymnasium and simulator/MDP versions and the Git commit used.

## 3. Main training script

The **only current training entry point** is:

```powershell
python -m ppo.train_ppo
```

This launches an actual training run using the script defaults. To inspect arguments **without training**, use `python -m ppo.train_ppo --help`.

### Final PPO hyperparameters

All **ten final runs** used the following parameters (the earlier prototype trials used other configurations):

| Parameter | Final value |
|---|---:|
| Learning rate | `0.0003` |
| Rollout length (`n_steps`) | `1024` |
| Mini-batch size | `128` |
| Optimization epochs (`n_epochs`) | `10` |
| Discount factor (`gamma`) | `0.99` |
| GAE (`gae_lambda`) | `0.95` |
| Clipping range (`clip_range`) | `0.2` |
| Actor / critic hidden layers | `[256, 256]` / `[256, 256]` |
| Hidden activation | `ReLU` |
| Initial log standard deviation | `-1` |
| Training environments | `1` |

The script's learning-rate, `n_steps` and batch-size defaults were updated to these final values. **These defaults do not change the checkpoints already trained.** Other defaults (course, speed, training budget, evaluation interval and run name) remain independent choices; specify them explicitly for a particular experiment.

### Example: new fixed-course run

```powershell
python -m ppo.train_ppo `
    --course turn `
    --velocity -2.012 `
    --timesteps 120000 `
    --eval-every 5000 `
    --early-stop-patience 4 `
    --learning-rate 0.0003 `
    --n-steps 1024 `
    --batch-size 128 `
    --seed 3 `
    --run-name ppo_turn_bwd_reproduction_new
```

### Example: new random-course run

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

**Do not run these commands unless you intend to start new training.** All ten final experiments are complete. Always use a new `--run-name`; the trainer rejects pre-existing run directories to avoid overwriting them.

## 4. Evaluation and checkpoint selection

**Fixed courses (`straight`, `turn`, `scurve`, `circle`):**

- Deterministic evaluation of the same reference scenario, with reset seed `42`, every **5,000 timesteps in the final experiments**.
- Early stop after **4 consecutive successful checkpoint evaluations**.
- This establishes success on the fixed task, **not robustness to variable initial states**.

**Random courses:**

- Deterministic evaluation on **20 fixed, reproducible simulator seeds (`1000–1019`)** per checkpoint.
- Repeated every **10,000 timesteps**.
- Early stop after **3 consecutive evaluations with at least 18/20 successes (90%)**.
- Using the *same* validation seeds makes checkpoint trends comparable; those seeds were also used to **select** the best checkpoint, so validation results are not an independent final test.

In both modes:

- `best.zip` is chosen by evaluation success (rate for random, success/failure for fixed), with reward as tie-breaker.
- `last.zip` is the checkpoint at the end of training.
- For random runs, these can differ: use the **selected `best.zip`** for the reported final test.

### Independent held-out evaluation (already completed)

After training, the **random** `best.zip` models were evaluated *without updating weights* on **100 other simulator seeds (`2000–2099`)**, using the same seeds for forward and backward:

| Model | Held-out successes | Success rate | Mean reward | Mean episode steps |
|---|---:|---:|---:|---:|
| `ppo_random_fwd_optimized_s8/best.zip` | 93 / 100 | **93%** | 62.91 | 717.2 |
| `ppo_random_bwd_optimized_s9/best.zip` | 89 / 100 | **89%** | 74.71 | 801.5 |

These figures come from the **separate post-training evaluation**, **not** from checkpoint files themselves. The evaluation was run as a Python script pasted into PowerShell; **there is not yet a tracked `ppo/evaluate_random_holdout.py` file**. The resulting CSVs, when retained locally, are under `ppo/holdout_evaluation/` (for example `summary.csv`). To make the test fully repeatable from GitHub, a dedicated checked-in evaluation script and accessible model weights would still be needed. Do not select or tune a new model based on the held-out results.

## 5. Final experiments and results

### Eight predefined trajectories

The table shows **training timesteps at the stopping criterion**, not necessarily the timestep of `best.zip`.

| Course | Forward stopping timesteps | Reverse stopping timesteps |
|---|---:|---:|
| Straight | 60,000 | 50,000 |
| Turn | 50,000 | 80,000 |
| S-Curve | 85,000 | 95,000 |
| Circle / roundabout | 90,000 | 145,000 |

All eight attained the fixed deterministic stopping criterion. This does **not** mean eight independent success-rate estimates of 100%.

### Random training

| Run name | Direction | Training timesteps | Training successes | Validation stopping condition |
|---|---|---:|---:|---|
| `ppo_random_fwd_optimized_s8` | Forward | 100,000 | 108 / 309 | ≥90% for 3 consecutive 20-seed checks |
| `ppo_random_bwd_optimized_s9` | Reverse | 110,000 | 58 / 401 | ≥90% for 3 consecutive 20-seed checks |

The cumulative training success fraction includes early exploration and **must not** be interpreted as the saved checkpoint's success probability. The backward `best.zip` was saved at **90,000** timesteps; the run continued to **110,000**. See [RESULTATS_PPO.md](RESULTATS_PPO.md) for all ten final run names, limitations and the historical trials.

## 6. Run outputs and plots

Each trainer run writes to `ppo/runs/<run_name>/`, typically:

```text
ppo/runs/<run_name>/
    best.zip                    # best validation checkpoint
    last.zip                    # final checkpoint
    params.json                 # recorded settings
    metrics.csv                 # common episode-level metrics
    eval_history.csv            # fixed or random evaluation summary
    train.monitor.csv           # Gymnasium/SB3 monitor log
    progress.csv                # SB3 optimization diagnostics
    random_eval_details.csv     # random courses only: individual seed results
```

`metrics.csv` includes episode reward, success, failure reason, lateral-error precision, steering stability, episode steps and accumulated training timesteps. The episode-level `loss` field may be `NaN`; **actual PPO optimization losses are logged separately in `progress.csv`**.

Plotting scripts:

```powershell
python -m ppo.plot_ppo_metrics --run-dir ppo/runs/ppo_random_fwd_optimized_s8
```

```powershell
python -m ppo.plot_ppo_timesteps --runs-root ppo/runs --runs ppo_random_fwd_optimized_s8 --window 20
```

The plotters have different output conventions; `plot_ppo_timesteps.py` was originally designed around fixed-course evaluations, so **confirm the labels and column support before using its evaluation panels for random runs**. Do not interpret an empty `loss.png` from episode metrics as evidence of zero training loss.

`evaluate_ppo.py` can be used for additional model diagnostics; inspect its `--help` for the supported options. Repeating deterministic tests on the same fixed scenario is **not** an independent robustness test.

Checkpoints and run data might be excluded from Git by `.gitignore`; preserving them locally does not make them available to other GitHub users.

## 7. Repository files

| File | Purpose |
|---|---|
| `train_ppo.py` | **Current** PPO trainer, fixed and random courses |
| `metrics_wrapper.py` | Save episode-level shared metrics |
| `evaluate_ppo.py` | Evaluate a saved checkpoint and export diagnostics |
| `plot_ppo_metrics.py` | Plot metrics using the shared project format |
| `plot_ppo_timesteps.py` | Plot episode metrics against training timesteps |
| `requirements.txt` | PPO dependencies |
| `RESULTATS_PPO.md` | Historical experiments and final results |
| `.gitignore` | Rules for generated output and models |

**The older `train_ppo_option_a.py` has been consolidated into `train_ppo.py`.** There is no separate baseline trainer in the current repository.

## 8. Limitations and next work

- One training seed was used per final scenario; run-to-run training variance was **not** measured.
- Fixed-course evaluation measured success on the unchanged reference configuration only.
- Random holdout used 100 feasible generated scenarios per direction; it is an estimate, not a guarantee of success for every pose or speed.
- Speed is fixed; robustness to disturbances and dynamic effects has not been established.
- The later **PPO vs DDPG** comparison must use identical environment/MDP versions, scenarios, evaluation seeds, stopping rules and metrics.

**The ten final PPO training runs and the two 100-seed random holdout evaluations are already complete.**
