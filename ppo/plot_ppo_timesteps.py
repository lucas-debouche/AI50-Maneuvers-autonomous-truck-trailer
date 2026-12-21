"""Generate timestep-based PPO diagnostic plots from existing runs (no retraining).

Usage:
    python -m ppo.plot_ppo_timesteps --runs-root ppo/runs
    python -m ppo.plot_ppo_timesteps --runs-root ppo/runs --window 20
    python -m ppo.plot_ppo_timesteps --runs-root ppo/runs --runs ppo_circle_bwd_optimized_s7
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd




def save(fig, target: Path) -> None:
    fig.tight_layout()
    fig.savefig(target, dpi=160, bbox_inches='tight')
    plt.close(fig)


def make_line(x, y, title, ylabel, path, *, smooth=None, ylim=None):
    fig, ax = plt.subplots(figsize=(9, 4.7))
    x = pd.to_numeric(x, errors='coerce')
    y = pd.to_numeric(y, errors='coerce')
    good = x.notna() & y.notna()
    x, y = x[good], y[good]
    if len(x):
        ax.plot(x, y, lw=1.1, alpha=0.36 if smooth is not None else 0.9, label='Per episode')
        if smooth is not None:
            avg = y.rolling(smooth, min_periods=1).mean()
            ax.plot(x, avg, lw=2.2, label=f'Rolling mean ({smooth} episodes)')
            ax.legend(loc='best')
    else:
        ax.text(0.5, 0.5, 'No valid data', transform=ax.transAxes,
                ha='center', va='center')
    ax.set(title=title, xlabel='Total environment timesteps', ylabel=ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.25)
    save(fig, path)


def plot_run(run_dir: Path, window: int) -> dict:
    path = run_dir / 'metrics.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}')
    df = pd.read_csv(path)
    required = {'total_steps', 'reward', 'success', 'precision', 'stability', 'stop_reason'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'{path} missing columns: {sorted(missing)}')
    df['total_steps'] = pd.to_numeric(df['total_steps'], errors='coerce')
    df = df.dropna(subset=['total_steps']).sort_values('total_steps').reset_index(drop=True)
    if df.empty:
        raise ValueError(f'No valid timestep values in {path}')
    out = run_dir / 'plots_timesteps'
    out.mkdir(exist_ok=True)
    x = df['total_steps']
    ok = df['success'].astype(str).str.strip().str.lower().isin(('true','1','yes','1.0')).astype(int)

    fig, ax = plt.subplots(figsize=(9, 4.7))
    cumulative = ok.expanding().mean() * 100
    rolling = ok.rolling(window, min_periods=1).mean() * 100
    ax.plot(x, cumulative, label='Cumulative training success', lw=1.7)
    ax.plot(x, rolling, label=f'Rolling training success ({window} episodes)', lw=2.3)
    ax.set(xlabel='Total environment timesteps', ylabel='Training success rate (%)',
           title=f'{run_dir.name} - Training success vs timesteps', ylim=(0, 105))
    ax.legend(loc='best')
    ax.grid(alpha=0.25)
    save(fig, out / '01_training_success_vs_timesteps.png')

    for name, col, ylabel in [
        ('02_reward_vs_timesteps.png', 'reward', 'Episode reward'),
        ('03_precision_vs_timesteps.png', 'precision', 'Mean lateral error (m)'),
        ('04_stability_vs_timesteps.png', 'stability', 'Mean steering variation'),
    ]:
        make_line(x, df[col], f'{run_dir.name} - {col.capitalize()} vs timesteps',
                  ylabel, out/name, smooth=window)

    reasons = df['stop_reason'].fillna('unknown').astype(str).value_counts()
    fig, ax = plt.subplots(figsize=(9, 4.7))
    bars = ax.barh(reasons.index[::-1], reasons.values[::-1])
    ax.bar_label(bars, padding=4)
    ax.set(xlabel='Number of training episodes', title=f'{run_dir.name} - Stop reasons (all episodes)')
    ax.grid(axis='x', alpha=0.2)
    save(fig, out/'05_stop_reasons.png')

    eval_path = run_dir / 'eval_history.csv'
    eval_count = 0
    if eval_path.is_file():
        ev = pd.read_csv(eval_path)
        # Evaluation CSV schema may use "steps" rather than "total_steps".
        tkey = next((c for c in ('steps', 'total_steps', 'timesteps', 'step') if c in ev.columns), None)
        skey = next((c for c in ('success', 'success_rate') if c in ev.columns), None)
        rkey = next((c for c in ('reward', 'mean_reward') if c in ev.columns), None)
        if tkey and skey:
            xt = pd.to_numeric(ev[tkey], errors='coerce')
            raw = ev[skey]
            numeric = pd.to_numeric(raw, errors='coerce')
            succ = numeric.where(numeric.notna(), raw.astype(str).str.lower().isin(['true','yes']).astype(float))
            # Some evaluation success rates can be expressed in percent.
            if succ.max(skipna=True) > 1:
                succ = succ / 100
            good = xt.notna() & succ.notna()
            if good.any():
                eval_count = int(good.sum())
                fig, ax = plt.subplots(figsize=(9, 4.7))
                ax.step(xt[good], succ[good] * 100, where='post', lw=1.8)
                ax.scatter(xt[good], succ[good] * 100, s=22, zorder=3)
                ax.set(xlabel='Total environment timesteps', ylabel='Fixed-course evaluation success (%)',
                       title=f'{run_dir.name} - Deterministic evaluation vs timesteps', ylim=(-5, 105))
                ax.grid(alpha=0.25)
                save(fig, out/'06_fixed_eval_success_vs_timesteps.png')
        if tkey and rkey:
            xt = pd.to_numeric(ev[tkey], errors='coerce')
            rr = pd.to_numeric(ev[rkey], errors='coerce')
            good = xt.notna() & rr.notna()
            if good.any():
                make_line(xt[good], rr[good], f'{run_dir.name} - Fixed evaluation reward',
                          'Deterministic evaluation reward', out/'07_fixed_eval_reward_vs_timesteps.png')
    return {'run':run_dir.name, 'episodes':len(df),
            'last_completed_episode_timestep':int(x.iloc[-1]),
            'training_successes':int(ok.sum()),
            'training_success_rate_pct':round(float(ok.mean()*100),2),
            'evaluation_checkpoints_plotted':eval_count,
            'output_folder':str(out)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-root', type=Path, default=Path('ppo/runs'))
    parser.add_argument('--window',type=int,default=20,help='Rolling window in completed episodes')
    parser.add_argument('--runs', nargs='+', default=None,
                        help='Optional run directory names; by default discover every run containing metrics.csv')
    args=parser.parse_args()
    if args.window < 1:
        parser.error('--window must be >= 1')
    if args.runs is None:
        if not args.runs_root.is_dir():
            parser.error(f'Runs directory does not exist: {args.runs_root}')
        names = sorted(p.name for p in args.runs_root.iterdir()
                       if p.is_dir() and (p / 'metrics.csv').is_file())
    else:
        names = args.runs
    if not names:
        parser.error(f'No runs with metrics.csv found in {args.runs_root}')
    completed = 0
    for name in names:
        run=args.runs_root/name
        try:
            row=plot_run(run,args.window)
            completed += 1
            print(f'[OK] {name}: {row["episodes"]} episodes -> {row["output_folder"]}')
        except Exception as e:
            print(f'[ERROR] {name}: {e}')
    print(f'Finished: {completed}/{len(names)} runs plotted. No summary CSV generated.')
    if completed < len(names):
        raise SystemExit(1)

if __name__=='__main__':
    main()
