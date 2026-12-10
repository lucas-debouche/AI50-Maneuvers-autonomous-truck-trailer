"""Analytical study of TruckMDP reward shaping, parameter interactions, and failure modes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Callable, TypedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from gym_truck_backerupper.mdp.truck_mdp import RewardConfig, Snapshot, TruckMDP


@dataclass(frozen=True)
class TrajectoryStep:
    u_lat: float
    u_trailer: float
    u_tractor: float
    u_hitch: float
    action: float
    terminal: str = "none"


@dataclass(frozen=True)
class BehavioralScenario:
    name: str
    short_name: str
    description: str
    steps: tuple[TrajectoryStep, ...]
    outcome: str


@dataclass(frozen=True)
class ReturnBreakdown:
    total_discounted: float
    total_undiscounted: float
    mean_step_reward: float
    min_step_reward: float
    max_step_reward: float
    step_reward_std: float
    survival: float
    lat: float
    trailer: float
    tractor: float
    hitch: float
    action: float
    terminal: float


@dataclass(frozen=True)
class ProfileDiagnostics:
    name: str
    cfg: RewardConfig
    gamma: float
    u_zero: float
    u_crash_threshold: float
    max_step_penalty: float
    min_step_reward: float
    reward_range: float
    break_even_horizon_moderate: float
    break_even_horizon_high: float
    zero_crossing_horizon_moderate: float
    small_to_large_ratio: float
    gradient_at_small_error: float
    scenario_returns: dict[str, ReturnBreakdown]
    invariants: dict[str, bool]


class InteractionAnalysis(TypedDict):
    param_names: list[str]
    param_ranges: dict[str, tuple[float, float]]
    main_effects: dict[str, np.ndarray]
    interaction_matrices: dict[str, np.ndarray]
    top_pairs: dict[str, list[tuple[str, str, float]]]
    reference_config: RewardConfig
    reference_gamma: float
    reference_profile: str


def build_analytical_scenarios() -> list[BehavioralScenario]:
    scenarios: list[BehavioralScenario] = []

    nominal_steps: list[TrajectoryStep] = []
    t_nom = 120
    for k in range(t_nom):
        decay = float(np.exp(-k / 28.0))
        terminal = "success" if k == t_nom - 1 else "none"
        nominal_steps.append(
            TrajectoryStep(
                u_lat=0.14 * decay + 0.015,
                u_trailer=0.12 * decay + 0.015,
                u_tractor=0.16 * decay + 0.02,
                u_hitch=0.18 * decay + 0.03,
                action=0.22 * decay + 0.03 * float(np.sin(0.15 * k)),
                terminal=terminal,
            )
        )
    scenarios.append(
        BehavioralScenario(
            name="Nominal Success",
            short_name="Nominal",
            description="Smooth convergence to the reference path with low errors and docking success at T=120.",
            steps=tuple(nominal_steps),
            outcome="success",
        )
    )

    imperfect_steps: list[TrajectoryStep] = []
    t_imp = 220
    for k in range(t_imp):
        frac = k / max(t_imp - 1, 1)
        terminal = "success" if k == t_imp - 1 else "none"
        imperfect_steps.append(
            TrajectoryStep(
                u_lat=0.42 - 0.24 * frac,
                u_trailer=0.38 - 0.22 * frac,
                u_tractor=0.45 - 0.20 * frac,
                u_hitch=0.26 - 0.10 * frac,
                action=0.28 * (1.0 - 0.4 * frac),
                terminal=terminal,
            )
        )
    scenarios.append(
        BehavioralScenario(
            name="Imperfect Recovery",
            short_name="Imperfect",
            description="Persistent moderate tracking errors that gradually improve and reach the goal at T=220.",
            steps=tuple(imperfect_steps),
            outcome="success",
        )
    )

    osc_steps: list[TrajectoryStep] = []
    t_osc = 180
    for k in range(t_osc):
        wave = float(abs(np.sin(0.45 * k)))
        terminal = "success" if k == t_osc - 1 else "none"
        osc_steps.append(
            TrajectoryStep(
                u_lat=0.12 + 0.06 * wave,
                u_trailer=0.16 + 0.08 * wave,
                u_tractor=0.30 + 0.15 * wave,
                u_hitch=0.35 + 0.20 * wave,
                action=0.72 * float(np.sin(0.45 * k)),
                terminal=terminal,
            )
        )
    scenarios.append(
        BehavioralScenario(
            name="Aggressive Oscillation",
            short_name="Oscillation",
            description="Tight lateral tracking achieved via rapid high-amplitude steering oscillations and high hitch articulation.",
            steps=tuple(osc_steps),
            outcome="success",
        )
    )

    timeout_steps: list[TrajectoryStep] = []
    t_to = 300
    for k in range(t_to):
        terminal = "timeout" if k == t_to - 1 else "none"
        timeout_steps.append(
            TrajectoryStep(
                u_lat=0.45 + 0.12 * float(np.sin(0.05 * k)),
                u_trailer=0.40 + 0.10 * float(np.cos(0.05 * k)),
                u_tractor=0.42,
                u_hitch=0.12,
                action=0.10,
                terminal=terminal,
            )
        )
    scenarios.append(
        BehavioralScenario(
            name="Conservative Drift to Timeout",
            short_name="Timeout",
            description="Low steering effort and low hitch angle, but persistent tracking drift fails to dock before T=300.",
            steps=tuple(timeout_steps),
            outcome="timeout",
        )
    )

    late_fail_steps: list[TrajectoryStep] = []
    t_lf = 80
    for k in range(t_lf):
        frac = k / max(t_lf - 1, 1)
        terminal = "failure" if k == t_lf - 1 else "none"
        late_fail_steps.append(
            TrajectoryStep(
                u_lat=0.58 + 0.38 * frac,
                u_trailer=0.52 + 0.42 * frac,
                u_tractor=0.60 + 0.30 * frac,
                u_hitch=0.35 + 0.30 * frac,
                action=0.40,
                terminal=terminal,
            )
        )
    scenarios.append(
        BehavioralScenario(
            name="High-Error Survival then Failure",
            short_name="LateFail",
            description="Endures 80 steps of severe tracking error before exceeding track limits.",
            steps=tuple(late_fail_steps),
            outcome="failure",
        )
    )

    early_crash_steps: list[TrajectoryStep] = []
    t_ec = 5
    for k in range(t_ec):
        frac = k / max(t_ec - 1, 1)
        terminal = "failure" if k == t_ec - 1 else "none"
        early_crash_steps.append(
            TrajectoryStep(
                u_lat=0.75 + 0.25 * frac,
                u_trailer=0.72 + 0.28 * frac,
                u_tractor=0.80 + 0.20 * frac,
                u_hitch=0.45 + 0.25 * frac,
                action=0.90,
                terminal=terminal,
            )
        )
    scenarios.append(
        BehavioralScenario(
            name="Early Crash",
            short_name="EarlyCrash",
            description="Deliberate or rapid off-track termination within 5 steps from an initially misaligned state.",
            steps=tuple(early_crash_steps),
            outcome="failure",
        )
    )

    jackknife_steps: list[TrajectoryStep] = []
    t_jk = 25
    for k in range(t_jk):
        frac = k / max(t_jk - 1, 1)
        terminal = "failure" if k == t_jk - 1 else "none"
        jackknife_steps.append(
            TrajectoryStep(
                u_lat=0.15,
                u_trailer=0.18 + 0.20 * frac,
                u_tractor=0.50 + 0.45 * frac,
                u_hitch=0.40 + 0.60 * frac,
                action=0.95,
                terminal=terminal,
            )
        )
    scenarios.append(
        BehavioralScenario(
            name="Jackknife Approach",
            short_name="Jackknife",
            description="Low lateral error while trailer-tractor articulation rapidly escalates to jackknife at T=25.",
            steps=tuple(jackknife_steps),
            outcome="failure",
        )
    )

    return scenarios


def step_terms_from_normalized(
    step: TrajectoryStep, cfg: RewardConfig
) -> dict[str, float]:
    survival = cfg.survival
    lat = -cfg.w_lat * (abs(step.u_lat) ** cfg.exponent)
    trailer = -cfg.w_trailer * (abs(step.u_trailer) ** cfg.exponent)
    tractor = -cfg.w_tractor * (abs(step.u_tractor) ** cfg.exponent)
    hitch = -cfg.w_hitch * (abs(step.u_hitch) ** 2)
    action = -cfg.w_action * (float(step.action) ** 2)
    terminal = 0.0
    if step.terminal == "success":
        terminal = cfg.r_success
    elif step.terminal == "failure":
        terminal = cfg.r_failure
    elif step.terminal == "timeout":
        terminal = cfg.r_timeout
    return {
        "survival": survival,
        "lat": lat,
        "trailer": trailer,
        "tractor": tractor,
        "hitch": hitch,
        "action": action,
        "terminal": terminal,
    }


def evaluate_scenario(
    scenario: BehavioralScenario, cfg: RewardConfig, gamma: float = 0.99
) -> ReturnBreakdown:
    t_len = len(scenario.steps)
    discounts = gamma ** np.arange(t_len, dtype=np.float64)

    term_arrays = {
        "survival": np.zeros(t_len, dtype=np.float64),
        "lat": np.zeros(t_len, dtype=np.float64),
        "trailer": np.zeros(t_len, dtype=np.float64),
        "tractor": np.zeros(t_len, dtype=np.float64),
        "hitch": np.zeros(t_len, dtype=np.float64),
        "action": np.zeros(t_len, dtype=np.float64),
        "terminal": np.zeros(t_len, dtype=np.float64),
    }

    for idx, step in enumerate(scenario.steps):
        terms = step_terms_from_normalized(step, cfg)
        for key, val in terms.items():
            term_arrays[key][idx] = val

    step_rewards = (
        term_arrays["survival"]
        + term_arrays["lat"]
        + term_arrays["trailer"]
        + term_arrays["tractor"]
        + term_arrays["hitch"]
        + term_arrays["action"]
    )
    total_rewards = step_rewards + term_arrays["terminal"]

    return ReturnBreakdown(
        total_discounted=float(np.dot(discounts, total_rewards)),
        total_undiscounted=float(np.sum(total_rewards)),
        mean_step_reward=float(np.mean(step_rewards)),
        min_step_reward=float(np.min(step_rewards)),
        max_step_reward=float(np.max(step_rewards)),
        step_reward_std=float(np.std(step_rewards)),
        survival=float(np.dot(discounts, term_arrays["survival"])),
        lat=float(np.dot(discounts, term_arrays["lat"])),
        trailer=float(np.dot(discounts, term_arrays["trailer"])),
        tractor=float(np.dot(discounts, term_arrays["tractor"])),
        hitch=float(np.dot(discounts, term_arrays["hitch"])),
        action=float(np.dot(discounts, term_arrays["action"])),
        terminal=float(np.dot(discounts, term_arrays["terminal"])),
    )


def verify_consistency_with_truck_mdp(cfg: RewardConfig, gamma: float) -> float:
    mdp = TruckMDP(backend=None, gamma=gamma, reward_cfg=cfg)
    max_diff = 0.0
    test_cases = [
        (0.0, 0.0, 0.0, 0.0, 0.0, "none"),
        (0.35, 0.25, 0.50, 0.30, 0.40, "none"),
        (0.80, 0.60, 0.90, 0.70, -0.85, "failure"),
        (0.05, 0.04, 0.02, 0.05, 0.10, "success"),
        (0.40, 0.40, 0.40, 0.10, 0.05, "timeout"),
    ]
    for u_tractor, u_trailer, u_lat, u_hitch, act, term in test_cases:
        step = TrajectoryStep(
            u_lat=u_lat,
            u_trailer=u_trailer,
            u_tractor=u_tractor,
            u_hitch=u_hitch,
            action=act,
            terminal=term,
        )
        terms = step_terms_from_normalized(step, cfg)
        analytical_r = sum(terms.values())

        snap = Snapshot(
            obs=np.array(
                [
                    u_tractor * cfg.head_scale,
                    u_trailer * cfg.head_scale,
                    u_lat * cfg.lat_scale,
                ],
                dtype=np.float32,
            ),
            terminated=term in ("success", "failure"),
            truncated=term == "timeout",
            jackknife=term == "failure",
            success=term == "success",
            extras={"hitch_angle": u_hitch * cfg.hitch_scale},
        )
        mdp_r = mdp.reward(snap, np.array([act], dtype=np.float32))
        max_diff = max(max_diff, abs(analytical_r - mdp_r))
    return max_diff


def uniform_step_reward(
    u: float | np.ndarray,
    cfg: RewardConfig,
    action_ratio: float = 0.5,
    hitch_ratio: float = 0.5,
) -> float | np.ndarray:
    u_arr = np.abs(u)
    w_track = cfg.w_lat + cfg.w_trailer + cfg.w_tractor
    hitch_term = cfg.w_hitch * ((hitch_ratio * u_arr) ** 2)
    action_term = cfg.w_action * ((action_ratio * u_arr) ** 2)
    return cfg.survival - w_track * (u_arr ** cfg.exponent) - hitch_term - action_term


def solve_uniform_error_threshold(
    cfg: RewardConfig, target_step_reward: float, action_ratio: float = 0.5, hitch_ratio: float = 0.5
) -> float:
    f0 = float(uniform_step_reward(0.0, cfg, action_ratio, hitch_ratio)) - target_step_reward
    f1 = float(uniform_step_reward(1.0, cfg, action_ratio, hitch_ratio)) - target_step_reward
    if f0 <= 0.0:
        return 0.0
    if f1 >= 0.0:
        return np.inf
    return float(
        brentq(
            lambda x: float(uniform_step_reward(x, cfg, action_ratio, hitch_ratio)) - target_step_reward,
            0.0,
            1.0,
        )
    )


def compute_horizon_for_target(
    cfg: RewardConfig, gamma: float, u_level: float, target_return: float
) -> float:
    r_bar = float(uniform_step_reward(u_level, cfg))

    def margin_at_horizon(k_steps: float) -> float:
        if abs(1.0 - gamma) < 1e-12:
            cum_step = k_steps * r_bar
        else:
            cum_step = r_bar * (1.0 - gamma ** k_steps) / (1.0 - gamma)
        return cum_step + (gamma ** max(k_steps - 1.0, 0.0)) * cfg.r_success - target_return

    if margin_at_horizon(1.0) <= 0.0:
        return 0.0
    if margin_at_horizon(5000.0) > 0.0:
        return np.inf
    return float(brentq(margin_at_horizon, 1.0, 5000.0))


def compute_break_even_horizon(
    cfg: RewardConfig, gamma: float, u_moderate: float = 0.35
) -> float:
    return compute_horizon_for_target(cfg, gamma, u_moderate, cfg.r_failure)


def analyze_profile(
    name: str,
    cfg: RewardConfig,
    gamma: float,
    scenarios: list[BehavioralScenario],
) -> ProfileDiagnostics:
    crash_line = (1.0 - gamma) * cfg.r_failure
    u_zero = solve_uniform_error_threshold(cfg, 0.0)
    u_crash = solve_uniform_error_threshold(cfg, crash_line)
    min_step = float(uniform_step_reward(1.0, cfg, action_ratio=1.0, hitch_ratio=1.0))
    max_step = cfg.survival
    max_penalty = max_step - min_step
    reward_range = max(cfg.r_success, max_step) - min(cfg.r_failure, cfg.r_timeout, min_step)
    break_even_k_mod = compute_break_even_horizon(cfg, gamma, u_moderate=0.35)
    break_even_k_high = compute_break_even_horizon(cfg, gamma, u_moderate=0.75)
    zero_crossing_mod = compute_horizon_for_target(cfg, gamma, 0.35, 0.0)

    w_track = cfg.w_lat + cfg.w_trailer + cfg.w_tractor
    p_small = w_track * (0.1 ** cfg.exponent)
    p_large = w_track * (0.8 ** cfg.exponent)
    small_to_large = p_small / p_large if p_large > 0 else 0.0
    grad_small = w_track * cfg.exponent * (0.05 ** (cfg.exponent - 1.0))

    scenario_returns = {
        sc.name: evaluate_scenario(sc, cfg, gamma=gamma)
        for sc in scenarios
    }

    r_nom = scenario_returns["Nominal Success"].total_discounted
    r_imp = scenario_returns["Imperfect Recovery"].total_discounted
    r_osc = scenario_returns["Aggressive Oscillation"].total_discounted
    r_to = scenario_returns["Conservative Drift to Timeout"].total_discounted
    r_lf = scenario_returns["High-Error Survival then Failure"].total_discounted
    r_ec = scenario_returns["Early Crash"].total_discounted
    r_jk = scenario_returns["Jackknife Approach"].total_discounted

    invariants = {
        "Imperfect Success > Early Crash": r_imp > r_ec,
        "Timeout Survival > Early Crash": r_to > r_ec,
        "Late Failure > Early Crash": r_lf > r_ec,
        "Nominal Success > Imperfect Recovery": r_nom > r_imp,
        "Nominal Success > Aggressive Oscillation": r_nom > r_osc,
        "Imperfect Recovery > Jackknife": r_imp > r_jk,
        "Bounded Gradient at Small Error (< 2.0)": grad_small < 2.0,
        "Positive Reward Region Exists (u_zero >= 0.25)": u_zero >= 0.25,
    }

    return ProfileDiagnostics(
        name=name,
        cfg=cfg,
        gamma=gamma,
        u_zero=u_zero,
        u_crash_threshold=u_crash,
        max_step_penalty=max_penalty,
        min_step_reward=min_step,
        reward_range=reward_range,
        break_even_horizon_moderate=break_even_k_mod,
        break_even_horizon_high=break_even_k_high,
        zero_crossing_horizon_moderate=zero_crossing_mod,
        small_to_large_ratio=small_to_large,
        gradient_at_small_error=grad_small,
        scenario_returns=scenario_returns,
        invariants=invariants,
    )


def build_candidate_profiles() -> dict[str, tuple[RewardConfig, float]]:
    default_cfg = RewardConfig()
    return {
        f"Default (p={default_cfg.exponent})": (default_cfg, 0.99),
        f"Higher Survival ({default_cfg.survival+0.25})": (replace(default_cfg, survival=default_cfg.survival+0.25), 0.99),
        f"Linear Error (p=1.5)": (replace(default_cfg, exponent=1.5, survival=0.05), 0.99),
        "Quadratic Error (p=2.0)": (replace(default_cfg, exponent=2.0, survival=0.05), 0.99),
        "Lesser actor errors": (replace(default_cfg, w_lat=0.15, w_trailer=0.15, w_tractor=0.05), 0.99),
    }


def compute_pairwise_interaction_analysis(
    scenarios: list[BehavioralScenario],
    baseline_cfg: RewardConfig | None = None,
    baseline_gamma: float = 0.99,
    reference_profile: str = "",
) -> InteractionAnalysis:
    sc_map = {sc.name: sc for sc in scenarios}
    param_ranges: dict[str, tuple[float, float]] = {
        "survival": (0.01, 0.25),
        "w_lat": (0.15, 0.80),
        "w_trailer": (0.15, 0.80),
        "w_tractor": (0.02, 0.30),
        "exponent": (0.40, 1.50),
        "w_hitch": (0.05, 0.50),
        "w_action": (0.01, 0.20),
        "r_success": (40.0, 160.0),
        "r_failure": (-160.0, -40.0),
        "r_timeout": (-160.0, -40.0),
        "gamma": (0.95, 0.995),
    }
    param_names = list(param_ranges.keys())
    baseline_cfg = baseline_cfg or RewardConfig()
    baseline = {
        config_field.name: getattr(baseline_cfg, config_field.name)
        for config_field in fields(RewardConfig)
    }
    baseline["gamma"] = baseline_gamma

    def eval_point(overrides: dict[str, float]) -> dict[str, float]:
        vals = dict(baseline)
        vals.update(overrides)
        gamma_val = vals.pop("gamma")
        cfg = RewardConfig(**vals)
        r_nom = evaluate_scenario(sc_map["Nominal Success"], cfg, gamma=gamma_val).total_discounted
        r_imp = evaluate_scenario(sc_map["Imperfect Recovery"], cfg, gamma=gamma_val).total_discounted
        r_osc = evaluate_scenario(sc_map["Aggressive Oscillation"], cfg, gamma=gamma_val).total_discounted
        r_ec = evaluate_scenario(sc_map["Early Crash"], cfg, gamma=gamma_val).total_discounted
        r_lf = evaluate_scenario(sc_map["High-Error Survival then Failure"], cfg, gamma=gamma_val).total_discounted
        u_crash = solve_uniform_error_threshold(cfg, (1.0 - gamma_val) * cfg.r_failure)
        u_crash_finite = 1.2 if np.isinf(u_crash) else u_crash
        return {
            "crash_margin": r_imp - r_ec,
            "late_vs_early_fail": r_lf - r_ec,
            "smoothness_margin": r_nom - r_osc,
            "u_crash": u_crash_finite,
        }

    metric_names = ["crash_margin", "late_vs_early_fail", "smoothness_margin", "u_crash"]
    main_effects: dict[str, np.ndarray] = {m: np.zeros(len(param_names)) for m in metric_names}
    interaction_matrices: dict[str, np.ndarray] = {
        m: np.zeros((len(param_names), len(param_names))) for m in metric_names
    }

    for i, pi in enumerate(param_names):
        low_i, high_i = param_ranges[pi]
        res_low = eval_point({pi: low_i})
        res_high = eval_point({pi: high_i})
        for m in metric_names:
            main_effects[m][i] = res_high[m] - res_low[m]

    for i, pi in enumerate(param_names):
        for j in range(i + 1, len(param_names)):
            pj = param_names[j]
            low_i, high_i = param_ranges[pi]
            low_j, high_j = param_ranges[pj]
            f_mm = eval_point({pi: low_i, pj: low_j})
            f_pm = eval_point({pi: high_i, pj: low_j})
            f_mp = eval_point({pi: low_i, pj: high_j})
            f_pp = eval_point({pi: high_i, pj: high_j})
            for m in metric_names:
                interaction = abs(f_pp[m] - f_pm[m] - f_mp[m] + f_mm[m])
                interaction_matrices[m][i, j] = interaction
                interaction_matrices[m][j, i] = interaction

    top_pairs: dict[str, list[tuple[str, str, float]]] = {}
    for m in metric_names:
        pairs: list[tuple[str, str, float]] = []
        mat = interaction_matrices[m]
        for i in range(len(param_names)):
            for j in range(i + 1, len(param_names)):
                pairs.append((param_names[i], param_names[j], float(mat[i, j])))
        pairs.sort(key=lambda item: item[2], reverse=True)
        top_pairs[m] = pairs[:8]

    return {
        "param_names": param_names,
        "param_ranges": param_ranges,
        "main_effects": main_effects,
        "interaction_matrices": interaction_matrices,
        "top_pairs": top_pairs,
        "reference_config": baseline_cfg,
        "reference_gamma": baseline_gamma,
        "reference_profile": reference_profile,
    }


def plot_step_anatomy_and_exponent(
    output_path: Path, default_cfg: RewardConfig, gamma: float
) -> None:
    u = np.linspace(1e-4, 1.0, 400)
    exponents = [0.4, 0.7, 1.0, 2.0]
    colors = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]
    crash_line = (1.0 - gamma) * default_cfg.r_failure

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    ax = axes[0]
    for exp_val, col in zip(exponents, colors):
        cfg = replace(default_cfg, exponent=exp_val)
        r_vals = uniform_step_reward(u, cfg)
        ax.plot(u, r_vals, label=f"exponent = {exp_val}", color=col, linewidth=2.2)
    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.2, label="r_step = 0 (break-even survival)")
    ax.axhline(
        crash_line,
        color="#8b0000",
        linestyle=":",
        linewidth=1.8,
        label=f"(1 - gamma)*r_failure = {crash_line:.2f} (early-crash line)",
    )
    ax.axhspan(crash_line - 0.5, crash_line, color="#d62728", alpha=0.08)
    ax.set_title("Per-Step Reward vs. Uniform Normalized Error")
    ax.set_xlabel("Uniform Normalized Error Fraction u")
    ax.set_ylabel("Per-Step Reward r_step")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-1.45, 0.15)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower left")

    ax2 = axes[1]
    w_track = default_cfg.w_lat + default_cfg.w_trailer + default_cfg.w_tractor
    for exp_val, col in zip(exponents, colors):
        grad = w_track * exp_val * (u ** (exp_val - 1.0))
        ax2.plot(u, grad, label=f"exponent = {exp_val}", color=col, linewidth=2.2)
    ax2.set_title("Tracking Penalty Sensitivity |d(penalty)/du|")
    ax2.set_xlabel("Uniform Normalized Error Fraction u")
    ax2.set_ylabel("Gradient Magnitude (log scale)")
    ax2.set_yscale("log")
    ax2.set_xlim(0.0, 1.0)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=9)

    fig.suptitle("Anatomy of TruckMDP Per-Step Reward and Concave Exponent Effect", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_scenario_returns_and_decomposition(
    output_path: Path,
    diagnostics: dict[str, ProfileDiagnostics],
    scenarios: list[BehavioralScenario],
) -> None:
    reference_name, reference_diag = next(iter(diagnostics.items()))
    sc_names = [scenario.name for scenario in scenarios]
    short_names = [scenario.short_name for scenario in scenarios]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    y = np.arange(len(sc_names))
    term_keys = ["survival", "lat", "trailer", "tractor", "hitch", "action", "terminal"]
    term_colors = {
        "survival": "#2ca02c",
        "lat": "#1f77b4",
        "trailer": "#ff7f0e",
        "tractor": "#9467bd",
        "hitch": "#8c564b",
        "action": "#e377c2",
        "terminal": "#7f7f7f",
    }

    pos_left = np.zeros(len(sc_names))
    neg_left = np.zeros(len(sc_names))
    for key in term_keys:
        vals = np.array([getattr(reference_diag.scenario_returns[name], key) for name in sc_names])
        pos_vals = np.maximum(vals, 0.0)
        neg_vals = np.minimum(vals, 0.0)
        if np.any(pos_vals > 0):
            ax.barh(y, pos_vals, left=pos_left, color=term_colors[key], label=key, height=0.58)
            pos_left += pos_vals
        if np.any(neg_vals < 0):
            lbl = key if not np.any(pos_vals > 0) else None
            ax.barh(y, neg_vals, left=neg_left, color=term_colors[key], label=lbl, height=0.58)
            neg_left += neg_vals

    totals = [reference_diag.scenario_returns[name].total_discounted for name in sc_names]
    ax.scatter(totals, y, color="black", zorder=5, s=40, label="Net Return G")
    for idx, tot in enumerate(totals):
        offset = 3.5 if tot >= 0 else -3.5
        ha = "left" if tot >= 0 else "right"
        ax.text(tot + offset, idx, f"{tot:.1f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")

    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(short_names)
    ax.invert_yaxis()
    ax.set_xlim(-126, 46)
    ax.set_xlabel(f"Discounted Contribution to Return G (gamma = {reference_diag.gamma:g})")
    ax.set_title(f"Reference RewardConfig ({reference_name}): Term Attribution")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left", ncol=2, framealpha=0.92)

    ax2 = axes[1]
    profile_names = list(diagnostics.keys())
    x = np.arange(len(sc_names))
    width = 0.15
    for idx, pname in enumerate(profile_names):
        diag = diagnostics[pname]
        vals = [diag.scenario_returns[s].total_discounted for s in sc_names]
        ax2.bar(x + (idx - (len(profile_names) - 1) / 2.0) * width, vals, width=width, label=pname)

    ax2.axhline(0.0, color="black", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=22, ha="right")
    ax2.set_ylabel("Discounted Return G")
    ax2.set_title("Discounted Return Across Candidate Reward Profiles")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=8, loc="upper right")

    fig.suptitle("Behavioral Archetype Return Decomposition and Profile Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_pairwise_interaction_surfaces(
    output_path: Path,
    reference_cfg: RewardConfig,
    scenarios: list[BehavioralScenario],
    gamma: float = 0.99,
) -> None:
    sc_map = {sc.name: sc for sc in scenarios}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))

    exp_grid = np.linspace(0.3, 2.0, 36)
    w_grid = np.linspace(0.2, 2.0, 36)
    z1 = np.zeros((len(w_grid), len(exp_grid)))
    for i, w_tot in enumerate(w_grid):
        for j, exp_v in enumerate(exp_grid):
            cfg = replace(
                reference_cfg,
                w_lat=0.45 * w_tot,
                w_trailer=0.45 * w_tot,
                w_tractor=0.10 * w_tot,
                exponent=float(exp_v),
            )
            thr = solve_uniform_error_threshold(cfg, (1.0 - gamma) * cfg.r_failure)
            z1[i, j] = 1.05 if np.isinf(thr) else thr

    ax = axes[0, 0]
    im1 = ax.contourf(exp_grid, w_grid, z1, levels=16, cmap="RdYlGn")
    ax.scatter([reference_cfg.exponent], [reference_cfg.w_lat + reference_cfg.w_trailer + reference_cfg.w_tractor], color="black", s=60, marker="X", label="Reference")
    fig.colorbar(im1, ax=ax, label="Critical error u* (1.05 = safe)")
    ax.set_title("exponent x Total Tracking Weight -> Crash Threshold u*")
    ax.set_xlabel("exponent")
    ax.set_ylabel("w_lat + w_trailer + w_tractor")
    ax.legend(loc="upper right")

    gamma_grid = np.linspace(0.92, 0.995, 36)
    rfail_grid = np.linspace(-180.0, -20.0, 36)
    z2 = np.zeros((len(rfail_grid), len(gamma_grid)))
    for i, rf in enumerate(rfail_grid):
        for j, gm in enumerate(gamma_grid):
            cfg = replace(reference_cfg, r_failure=float(rf))
            k_be = compute_break_even_horizon(cfg, float(gm), u_moderate=0.70)
            z2[i, j] = 400.0 if np.isinf(k_be) else min(k_be, 400.0)

    ax = axes[0, 1]
    im2 = ax.contourf(gamma_grid, rfail_grid, z2, levels=16, cmap="viridis")
    ax.scatter([gamma], [reference_cfg.r_failure], color="red", s=60, marker="X", label="Reference")
    fig.colorbar(im2, ax=ax, label="Break-even horizon K_max (steps)")
    ax.set_title("gamma x r_failure -> Break-Even Horizon (u = 0.70)")
    ax.set_xlabel("Discount factor gamma")
    ax.set_ylabel("r_failure")
    ax.legend(loc="lower left")

    surv_grid = np.linspace(0.0, 0.5, 36)
    exp_grid3 = np.linspace(0.3, 2.0, 36)
    z3 = np.zeros((len(surv_grid), len(exp_grid3)))
    for i, sv in enumerate(surv_grid):
        for j, exp_v in enumerate(exp_grid3):
            cfg = replace(reference_cfg, survival=float(sv), exponent=float(exp_v))
            g_imp = evaluate_scenario(sc_map["Imperfect Recovery"], cfg, gamma).total_discounted
            g_ec = evaluate_scenario(sc_map["Early Crash"], cfg, gamma).total_discounted
            z3[i, j] = g_imp - g_ec

    ax = axes[1, 0]
    im3 = ax.contourf(exp_grid3, surv_grid, z3, levels=18, cmap="coolwarm")
    ax.contour(exp_grid3, surv_grid, z3, levels=[0.0], colors="black", linewidths=2.0)
    ax.scatter([reference_cfg.exponent], [reference_cfg.survival], color="black", s=60, marker="X", label="Reference")
    fig.colorbar(im3, ax=ax, label="G(Imperfect) - G(Early Crash)")
    ax.set_title("exponent x survival -> Margin over Early Crash")
    ax.set_xlabel("exponent")
    ax.set_ylabel("survival")
    ax.legend(loc="lower right")

    wlat_grid = np.linspace(0.1, 1.2, 36)
    whitch_grid = np.linspace(0.05, 1.2, 36)
    z4 = np.zeros((len(whitch_grid), len(wlat_grid)))
    for i, wh in enumerate(whitch_grid):
        for j, wl in enumerate(wlat_grid):
            cfg = replace(reference_cfg, w_lat=float(wl), w_hitch=float(wh))
            g_nom = evaluate_scenario(sc_map["Nominal Success"], cfg, gamma).total_discounted
            g_osc = evaluate_scenario(sc_map["Aggressive Oscillation"], cfg, gamma).total_discounted
            z4[i, j] = g_nom - g_osc

    ax = axes[1, 1]
    im4 = ax.contourf(wlat_grid, whitch_grid, z4, levels=16, cmap="YlGnBu")
    ax.scatter([reference_cfg.w_lat], [reference_cfg.w_hitch], color="red", s=60, marker="X", label="Reference")
    fig.colorbar(im4, ax=ax, label="G(Nominal) - G(Oscillation)")
    ax.set_title("w_lat x w_hitch -> Tracking vs. Stability Separation")
    ax.set_xlabel("w_lat")
    ax.set_ylabel("w_hitch")
    ax.legend(loc="upper right")

    fig.suptitle("Pairwise Parameter Interaction Surfaces", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_interaction_matrix(
    output_path: Path, interaction_data: InteractionAnalysis
) -> None:
    param_names: list[str] = interaction_data["param_names"]
    main_effects: dict[str, np.ndarray] = interaction_data["main_effects"]
    matrices: dict[str, np.ndarray] = interaction_data["interaction_matrices"]

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), gridspec_kw={"width_ratios": [0.95, 1.15, 1.15]})

    ax = axes[0]
    y = np.arange(len(param_names))
    effects = main_effects["crash_margin"]
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in effects]
    ax.barh(y, effects, color=colors, height=0.6)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(param_names)
    ax.invert_yaxis()
    ax.set_xlabel("Main Effect on [G(Imperfect) - G(Early Crash)]")
    ax.set_title("Single-Parameter Sensitivity")
    ax.grid(True, axis="x", alpha=0.25)

    for panel_idx, (metric_key, title_str, fmt_str, cbar_lbl) in enumerate(
        [
            ("crash_margin", "Interactions: Crash Margin", "{:.1f}", "|Delta^2| on Crash Margin"),
            ("u_crash", "Interactions: Crash Threshold u*", "{:.2f}", "|Delta^2| on u*"),
        ],
        start=1,
    ):
        ax_m = axes[panel_idx]
        mat = matrices[metric_key]
        im = ax_m.imshow(mat, cmap="magma", aspect="auto")
        fig.colorbar(im, ax=ax_m, label=cbar_lbl)
        ax_m.set_xticks(np.arange(len(param_names)))
        ax_m.set_yticks(np.arange(len(param_names)))
        ax_m.set_xticklabels(param_names, rotation=40, ha="right", fontsize=8)
        ax_m.set_yticklabels(param_names, fontsize=8)
        ax_m.set_title(title_str)

        max_val = float(np.max(mat)) if np.max(mat) > 0 else 1.0
        for i in range(len(param_names)):
            for j in range(len(param_names)):
                val = mat[i, j]
                if val > 0.06 * max_val:
                    txt_col = "black" if val > 0.55 * max_val else "white"
                    ax_m.text(j, i, fmt_str.format(val), ha="center", va="center", color=txt_col, fontsize=6.8)

    fig.suptitle("Global Sensitivity and Two-Factor Parameter Interactions", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_horizon_and_termination_dynamics(
    output_path: Path, profiles: dict[str, tuple[RewardConfig, float]]
) -> None:
    horizons = np.arange(10, 420, 10)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    ax = axes[0]
    for pname, (cfg, gamma) in profiles.items():
        r_high = float(uniform_step_reward(0.75, cfg))
        returns = []
        for k in horizons:
            discounts = gamma ** np.arange(k, dtype=np.float64)
            g_val = float(np.sum(discounts) * r_high + (gamma ** (k - 1)) * cfg.r_success)
            returns.append(g_val)
        ax.plot(horizons, returns, label=pname, linewidth=2.0)

    for pname, (cfg, _) in profiles.items():
        ax.axhline(cfg.r_failure, linestyle="--", alpha=0.4, label=f"{pname} failure reward")
    ax.axhline(0.0, color="#444444", linestyle=":", linewidth=1.1)
    ax.set_title("Discounted Return vs. Horizon (High Initial Error u = 0.75)")
    ax.set_xlabel("Steps to Success K")
    ax.set_ylabel("Discounted Return G")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    ax2 = axes[1]
    u_vals = np.linspace(0.0, 1.0, 200)
    for pname, (cfg, gamma) in profiles.items():
        r_step = uniform_step_reward(u_vals, cfg)
        delay_benefit = r_step - (1.0 - gamma) * cfg.r_failure
        ax2.plot(u_vals, delay_benefit, label=pname, linewidth=2.0)

    ax2.axhline(0.0, color="black", linestyle="--", linewidth=1.4, label="Indifference: crash now vs. survive 1 step")
    ax2.axhspan(-1.5, 0.0, color="#d62728", alpha=0.07)
    ax2.set_title("One-Step Continuation Advantage vs. Error Level")
    ax2.set_xlabel("Uniform Normalized Error Fraction u")
    ax2.set_ylabel("r_step - (1 - gamma) * r_failure")
    ax2.set_ylim(-0.6, 1.35)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8, loc="lower left")

    fig.suptitle("Horizon Sensitivity and Early-Termination Incentive Curves", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def format_threshold(val: float, suffix: str = "") -> str:
    if np.isinf(val):
        return f"None (safe){suffix}"
    return f"{val:.3f}{suffix}"


def format_horizon(val: float) -> str:
    if np.isinf(val):
        return "Infinite (always worthwhile)"
    return f"{val:.1f} steps"


def format_report_value(value: float) -> str:
    if np.isnan(value):
        return "nan"
    if np.isposinf(value):
        return "inf"
    if np.isneginf(value):
        return "-inf"
    return f"{value:.6g}"


def generate_markdown_report(
    output_path: Path,
    diagnostics: dict[str, ProfileDiagnostics],
    scenarios: list[BehavioralScenario],
    interaction_data: InteractionAnalysis,
    consistency_diff: float,
) -> None:
    def cell(value: object) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    profile_names = list(diagnostics)
    config_fields = [config_field.name for config_field in fields(RewardConfig)]
    metric_names = [
        "u_zero",
        "u_crash_threshold",
        "max_step_penalty",
        "min_step_reward",
        "reward_range",
        "break_even_horizon_moderate",
        "break_even_horizon_high",
        "zero_crossing_horizon_moderate",
        "small_to_large_ratio",
        "gradient_at_small_error",
    ]

    lines = [f"# {output_path.stem.replace('_', ' ').title()}", ""]
    lines.extend([
        "## Configuration values",
        "",
        "| Profile | gamma | " + " | ".join(config_fields) + " |",
        "|---|---:|" + "---:|" * len(config_fields),
    ])
    for profile_name, diag in diagnostics.items():
        config_values = [cell(getattr(diag.cfg, name)) for name in config_fields]
        lines.append(
            f"| {cell(profile_name)} | {format_report_value(diag.gamma)} | "
            + " | ".join(config_values)
            + " |"
        )

    lines.extend([
        "",
        "## Profile metrics",
        "",
        "| Profile | " + " | ".join(metric_names) + " |",
        "|---|" + "---:|" * len(metric_names),
    ])
    for profile_name, diag in diagnostics.items():
        values = [format_report_value(getattr(diag, name)) for name in metric_names]
        lines.append(f"| {cell(profile_name)} | " + " | ".join(values) + " |")

    lines.extend([
        "",
        "## Scenario returns",
        "",
        "| Profile | Scenario | Outcome | Steps | Mean step reward | Min step reward | "
        "Max step reward | Step reward std | Discounted return | Undiscounted return | "
        "Survival | Lateral | Trailer | Tractor | Hitch | Action | Terminal |",
        "|---|---|---|---:|" + "---:|" * 13,
    ])
    for profile_name, diag in diagnostics.items():
        for scenario in scenarios:
            result = diag.scenario_returns[scenario.name]
            values = [
                result.mean_step_reward,
                result.min_step_reward,
                result.max_step_reward,
                result.step_reward_std,
                result.total_discounted,
                result.total_undiscounted,
                result.survival,
                result.lat,
                result.trailer,
                result.tractor,
                result.hitch,
                result.action,
                result.terminal,
            ]
            formatted_values = [format_report_value(value) for value in values]
            lines.append(
                f"| {cell(profile_name)} | {cell(scenario.name)} | {cell(scenario.outcome)} | "
                f"{len(scenario.steps)} | " + " | ".join(formatted_values) + " |"
            )

    invariant_names = list(dict.fromkeys(
        name for diag in diagnostics.values() for name in diag.invariants
    ))
    lines.extend([
        "",
        "## Invariant results",
        "",
        "| Invariant | " + " | ".join(cell(name) for name in profile_names) + " |",
        "|---|" + "---:|" * len(profile_names),
    ])
    for invariant in invariant_names:
        results = [
            str(diagnostics[name].invariants.get(invariant, ""))
            for name in profile_names
        ]
        lines.append(f"| {cell(invariant)} | " + " | ".join(results) + " |")

    reference_profile = interaction_data["reference_profile"]
    reference_gamma = interaction_data["reference_gamma"]
    lines.extend([
        "",
        "## Parameter sweep results",
        "",
        f"Reference profile: {cell(reference_profile)}",
        f"Reference gamma: {cell(reference_gamma)}",
        f"Maximum reward consistency difference: {format_report_value(consistency_diff)}",
        "",
        "| Metric | Parameter | Low | High | Effect |",
        "|---|---|---:|---:|---:|",
    ])
    param_names = interaction_data["param_names"]
    param_ranges = interaction_data["param_ranges"]
    main_effects = interaction_data["main_effects"]
    for metric, effects in main_effects.items():
        for index, parameter in enumerate(param_names):
            low, high = param_ranges[parameter]
            lines.append(
                f"| {cell(metric)} | {cell(parameter)} | {format_report_value(low)} | "
                f"{format_report_value(high)} | {format_report_value(float(effects[index]))} |"
            )

    lines.extend([
        "",
        "## Pairwise interaction values",
        "",
        "| Metric | Parameter A | Parameter B | Value |",
        "|---|---|---|---:|",
    ])
    for metric, pairs in interaction_data["top_pairs"].items():
        for parameter_a, parameter_b, value in pairs:
            lines.append(
                f"| {cell(metric)} | {cell(parameter_a)} | {cell(parameter_b)} | "
                f"{format_report_value(value)} |"
            )

    images = sorted(output_path.parent.glob("*.png"))
    if images:
        lines.extend(["", "## Figures", ""])
        lines.extend(f"- [{image.name}]({image.name}) \n![{image.name}]({image.name})" for image in images)

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_analysis(
    output_dir: Path,
    report_name: str,
    profiles: dict[str, tuple[RewardConfig, float]] | None = None,
) -> Path:
    output_dir = output_dir / report_name
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = build_analytical_scenarios()
    if profiles is None:
        profiles = build_candidate_profiles()
    if not profiles:
        raise ValueError("At least one reward profile is required.")

    reference_name, (reference_cfg, reference_gamma) = next(iter(profiles.items()))
    consistency_diff = verify_consistency_with_truck_mdp(reference_cfg, reference_gamma)

    diagnostics = {
        name: analyze_profile(name, cfg, gamma, scenarios)
        for name, (cfg, gamma) in profiles.items()
    }
    interaction_data = compute_pairwise_interaction_analysis(
        scenarios,
        baseline_cfg=reference_cfg,
        baseline_gamma=reference_gamma,
        reference_profile=reference_name,
    )

    plot_step_anatomy_and_exponent(
        output_dir / "01_per_step_anatomy_and_exponent.png",
        reference_cfg,
        reference_gamma,
    )
    plot_scenario_returns_and_decomposition(
        output_dir / "02_scenario_returns_and_decomposition.png",
        diagnostics,
        scenarios,
    )
    plot_pairwise_interaction_surfaces(
        output_dir / "03_pairwise_interaction_surfaces.png",
        reference_cfg,
        scenarios,
        reference_gamma,
    )
    plot_interaction_matrix(
        output_dir / "04_interaction_matrix.png",
        interaction_data,
    )
    plot_horizon_and_termination_dynamics(
        output_dir / "05_horizon_and_termination_dynamics.png",
        profiles,
    )

    report_path = output_dir / f"{report_name}.md"
    generate_markdown_report(
        report_path,
        diagnostics,
        scenarios,
        interaction_data,
        consistency_diff,
    )
    return report_path


def parse_args() -> argparse.Namespace:
    default_out = Path(__file__).resolve().parent / "reports"
    parser = argparse.ArgumentParser(
        description="Run analytical TruckMDP reward behavior and parameter interaction study."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_out,
        help="Directory where plots and the Markdown report will be saved.",
    )
    parser.add_argument(
        "--name",
        default="reward_behavior_report",
        help="Name of the generated Markdown report file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_path = run_analysis(args.output_dir, args.name)
    print(f"Analytical report generated at: {report_path}")


if __name__ == "__main__":
    main()
