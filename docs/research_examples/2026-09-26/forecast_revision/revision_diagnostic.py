"""Exact constructed forecast-update diagnostic. No market data or model training.

Run with /opt/anaconda3/bin/python <this-file>.
Outputs are written beside this script. Independent Monte Carlo checks the
analytic risks; Gauss-Hermite quadrature evaluates the proper log-score gap.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import logsumexp
from scipy.stats import norm


OUT = Path(__file__).resolve().parent
SEED = 20260926
N = 600_000
SHOCK_VAR = 1.0
OUTCOME_NOISE_VAR = 0.25
OBSERVATION_NOISE_VAR = 0.25


def exact_risks(obs_noise: float, sign_error: float = 0.0) -> dict:
    """Z is a noisy copy of the known exposure C, flipped independently at rate r."""
    prior_var = SHOCK_VAR + OUTCOME_NOISE_VAR
    observation_var = SHOCK_VAR + obs_noise
    gain = SHOCK_VAR / observation_var
    full_var = prior_var - SHOCK_VAR**2 / observation_var
    retained_var = prior_var - (1.0 - 2.0 * sign_error) ** 2 * SHOCK_VAR**2 / observation_var
    return {
        "observation_noise_variance": obs_noise,
        "exposure_sign_error_probability": sign_error,
        "prior_mse": prior_var,
        "history_aware_posterior_mse": full_var,
        "encoded_state_posterior_mse": retained_var,
        "forecast_mean_gain": gain,
        "joint_cross_moment_given_C": "E[O*Y | C] = C * shock_variance",
    }


def quadrature_log_gap(order: int) -> float:
    """E log p(Y|C,O)/p(Y|O), using symmetry to set C=+1.

    The collapsed-state predictor is the correct two-component mixture, not a
    deliberately weak Gaussian head. The full conditional is Gaussian.
    """
    x, weights = hermgauss(order)
    weights = weights / np.sqrt(np.pi)
    w = SHOCK_VAR + OBSERVATION_NOISE_VAR
    gain = SHOCK_VAR / w
    variance = SHOCK_VAR + OUTCOME_NOISE_VAR - SHOCK_VAR**2 / w
    observations = np.sqrt(2 * w) * x[:, None]
    mean = gain * observations
    outcomes = mean + np.sqrt(2 * variance) * x[None, :]
    full = norm.logpdf(outcomes, loc=mean, scale=np.sqrt(variance))
    opposite = norm.logpdf(outcomes, loc=-mean, scale=np.sqrt(variance))
    mixture = logsumexp(np.stack([full, opposite]), axis=0) - np.log(2.0)
    return float(np.sum(weights[:, None] * weights[None, :] * (full - mixture)))


def main() -> None:
    rng = np.random.default_rng(SEED)
    c = rng.choice(np.array([-1.0, 1.0]), N)
    shock = rng.normal(size=N)
    observations = shock + rng.normal(scale=np.sqrt(OBSERVATION_NOISE_VAR), size=N)
    outcomes = c * shock + rng.normal(scale=np.sqrt(OUTCOME_NOISE_VAR), size=N)
    w = SHOCK_VAR + OBSERVATION_NOISE_VAR
    v = SHOCK_VAR + OUTCOME_NOISE_VAR
    posterior_variance = v - SHOCK_VAR**2 / w
    posterior_mean = c * SHOCK_VAR * observations / w
    sample_gap = outcomes**2 - (outcomes - posterior_mean) ** 2
    observed_gain = float(sample_gap.mean())
    gain_se = float(sample_gap.std(ddof=1) / np.sqrt(N))
    expected_gain = SHOCK_VAR**2 / w
    full_nll = 0.5 * np.log(2 * np.pi * np.e * posterior_variance)
    gap_160 = quadrature_log_gap(160)
    gap_240 = quadrature_log_gap(240)
    full_log_density = norm.logpdf(outcomes, loc=posterior_mean, scale=np.sqrt(posterior_variance))
    other_log_density = norm.logpdf(outcomes, loc=-posterior_mean, scale=np.sqrt(posterior_variance))
    mixture_log_density = logsumexp(np.stack([full_log_density, other_log_density]), axis=0) - np.log(2.0)
    log_gap_samples = full_log_density - mixture_log_density
    mc_log_gap = float(log_gap_samples.mean())
    mc_log_gap_se = float(log_gap_samples.std(ddof=1) / np.sqrt(N))

    checks = {
        "mc_gain_within_six_standard_errors": abs(observed_gain - expected_gain) < 6 * gain_se,
        "mc_log_gap_within_six_standard_errors": abs(mc_log_gap - gap_240) < 6 * mc_log_gap_se,
        "quadrature_orders_agree_at_1e_minus_7": abs(gap_160 - gap_240) < 1e-7,
        "log_gap_between_zero_and_log_two": bool(0 <= gap_240 <= np.log(2.0)),
        "primary_exact_current_mse_equal": exact_risks(0.25, 0.0)["prior_mse"] == exact_risks(0.25, 0.5)["prior_mse"],
        "primary_exact_posterior_mse": abs(posterior_variance - 0.45) < 1e-12,
        "perfectly_observed_shock_leaves_outcome_noise": abs(exact_risks(0.0)["history_aware_posterior_mse"] - OUTCOME_NOISE_VAR) < 1e-12,
    }
    if not all(checks.values()):
        raise AssertionError(checks)

    results = {
        "status": "constructed_population_diagnostic_not_a_financial_result",
        "neural_training": False,
        "market_data_used": False,
        "construction": {
            "C": "Known pre-event exposure sign, independently uniform on {-1,+1}; present in full history H.",
            "S": "Independent future standard-normal shock.",
            "O": "S + independent Gaussian measurement noise; becomes observable at update time.",
            "Y": "C*S + independent Gaussian outcome noise; realized after update time.",
            "collapsed_state": "Z omits C; initial outcome and observation marginals are nevertheless exactly correct.",
            "shock_variance": SHOCK_VAR,
            "outcome_noise_variance": OUTCOME_NOISE_VAR,
            "observation_noise_variance": OBSERVATION_NOISE_VAR,
        },
        "primary": {
            "current_mse_both_states": v,
            "posterior_mse_retained_exposure": posterior_variance,
            "posterior_mse_forgotten_exposure": v,
            "posterior_mse_reduction_fraction": expected_gain / v,
            "current_gaussian_nll_both_states": float(0.5 * np.log(2 * np.pi * np.e * v)),
            "posterior_gaussian_nll_retained_exposure": float(full_nll),
            "posterior_correct_mixture_nll_forgotten_exposure": float(full_nll + gap_240),
            "posterior_log_score_gap_nats": gap_240,
            "quadrature_160_to_240_difference": abs(gap_160 - gap_240),
        },
        "sensitivity": [exact_risks(q, r) for q in [0.0, 0.0625, 0.25, 1.0, 4.0] for r in [0.0, 0.1, 0.25, 0.5]],
        "monte_carlo": {
            "seed": SEED,
            "sample_count": N,
            "prior_mse": float(np.mean(outcomes**2)),
            "history_aware_posterior_mse": float(np.mean((outcomes - posterior_mean)**2)),
            "paired_mse_gain": observed_gain,
            "paired_gain_standard_error": gain_se,
            "expected_paired_gain": expected_gain,
            "paired_log_score_gap": mc_log_gap,
            "paired_log_score_gap_standard_error": mc_log_gap_se,
            "cross_moment_C_positive": float(np.mean((observations * outcomes)[c > 0])),
            "cross_moment_C_negative": float(np.mean((observations * outcomes)[c < 0])),
        },
        "checks": checks,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "interpretation_limits": [
            "No encoder was trained; the deliberately collapsed state is a counterexample, not a claim about all JEPA optima.",
            "A supervised interaction or explicit exposure bypass solves this example; no JEPA or Mamba advantage is established.",
            "The collapsed posterior still learns about outcome magnitude from O. Only its mean remains zero.",
            "All numbers use stipulated Gaussian laws in arbitrary units, not estimated market distributions or trading returns.",
        ],
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 4.8), sharey=True)
    grid = np.linspace(-3.8, 3.8, 700)
    axes[0].plot(grid, norm.pdf(grid, scale=np.sqrt(v)), color="#17324d", lw=3, label="Both exposure signs; identical law")
    axes[0].set_title("Before the new observation")
    axes[0].text(0.04, 0.88, "Both states: optimal mean = 0\nExpected squared error = 1.25", transform=axes[0].transAxes)
    obs_example = 1.0
    m = SHOCK_VAR * obs_example / w
    positive = norm.pdf(grid, loc=m, scale=np.sqrt(posterior_variance))
    negative = norm.pdf(grid, loc=-m, scale=np.sqrt(posterior_variance))
    axes[1].plot(grid, positive, color="#147d73", lw=2.5, label="Retained positive exposure")
    axes[1].plot(grid, negative, color="#ac4b49", lw=2.5, label="Retained negative exposure")
    axes[1].plot(grid, 0.5 * (positive + negative), color="#536273", lw=2, ls="--", label="Forgotten exposure: correct mixture")
    axes[1].set_title("After the same observation O = +1")
    for ax in axes:
        ax.set_xlabel("Future outcome Y (arbitrary units)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
        ax.legend(loc="lower center", fontsize=9, frameon=True)
    axes[0].set_ylabel("Probability density")
    fig.suptitle("An accurate initial forecast can hide information needed for later updates", fontsize=14, y=0.99)
    fig.text(0.5, 0.015, "Exact constructed Gaussian diagnostic • no market data • no trained model", ha="center", fontsize=10, color="#536273")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / "forecast_revision.png", dpi=180)
    fig.savefig(OUT / "forecast_revision.svg")
    plt.close(fig)
    print(json.dumps({"primary": results["primary"], "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
