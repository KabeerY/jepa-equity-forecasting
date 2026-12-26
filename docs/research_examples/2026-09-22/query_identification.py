"""Constructed identification calculations, not empirical financial results.

Four future loss coordinates take values in {0,1,2}. Exact single and pairwise
marginals plus a nested fixed payoff bank constrain an unknown joint law.
Linear programming finds extreme expectations of one prospectively fixed
additional payoff. The uncertainty radii are hypothetical, not confidence
intervals estimated from financial data. No neural model is trained here.
"""

import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.stats import norm


HERE = Path(__file__).resolve().parent
SEED = 22092026


def main():
    rng = np.random.default_rng(SEED)
    support = np.asarray(list(itertools.product([0., 1., 2.], repeat=4)))
    reference = np.full(len(support), 1 / len(support))
    base = [np.ones(len(support))]
    for i in range(4):
        for a in [0., 1., 2.]:
            base.append((support[:, i] == a).astype(float))
    for i, j in itertools.combinations(range(4), 2):
        for a, b in itertools.product([0., 1., 2.], repeat=2):
            base.append(((support[:, i] == a) & (support[:, j] == b)).astype(float))
    base = np.asarray(base)
    weights = rng.dirichlet(np.ones(4), size=64)
    strikes = rng.uniform(.3, 1.7, size=64)
    features = np.maximum(support @ weights.T - strikes, 0).T
    query_weights = np.array([.1, .2, .3, .4])
    query_strike = 1.1
    payoff = np.maximum(support @ query_weights - query_strike, 0)

    def bounds(count, epsilon=0.0, save_laws=False):
        if epsilon == 0:
            eq = np.vstack([base, features[:count]])
            rhs = eq @ reference
            kwargs = dict(A_eq=eq, b_eq=rhs)
        else:
            eq, rhs = base, base @ reference
            upper = np.vstack([features[:count], -features[:count]])
            upper_rhs = np.r_[features[:count] @ reference + epsilon,
                              -features[:count] @ reference + epsilon]
            kwargs = dict(A_eq=eq, b_eq=rhs, A_ub=upper, b_ub=upper_rhs)
        lower = linprog(payoff, bounds=(0, None), method="highs", **kwargs)
        upper_result = linprog(-payoff, bounds=(0, None), method="highs", **kwargs)
        assert lower.success and upper_result.success
        residual = max(np.max(np.abs(eq @ lower.x - rhs)),
                       np.max(np.abs(eq @ upper_result.x - rhs)))
        violation = 0.0
        for law in [lower.x, upper_result.x]:
            assert min(law) >= -1e-8 and abs(sum(law) - 1) < 1e-8
            if epsilon:
                violation = max(violation, float(np.max(upper @ law - upper_rhs)))
        assert residual < 1e-7 and violation < 1e-7
        result = {
            "payoff_queries": count, "assumed_each_payoff_mean_error": epsilon,
            "rank_of_exact_augmented_features": int(np.linalg.matrix_rank(np.vstack([base, features[:count]]))),
            "lower": float(lower.fun), "upper": float(-upper_result.fun),
            "width": float(-upper_result.fun - lower.fun),
            "max_exact_constraint_error": float(residual),
            "max_tolerance_violation": float(violation),
        }
        if save_laws:
            result.update(lower_law=lower.x.tolist(), upper_law=upper_result.x.tolist())
        return result

    exact = [bounds(n, save_laws=n == 16) for n in [0, 4, 8, 16, 32, 48, 64]]
    tolerance = [bounds(n, eps) for n in [16, 32, 64] for eps in [0, .0001, .001, .005, .01]]
    assert all(b["width"] <= a["width"] + 1e-8 for a, b in zip(exact, exact[1:]))
    gaussian = []
    for sigma in [.5, 2.0]:
        mu, strike = 0., 1.
        d = (mu - strike) / sigma
        gaussian.append({
            "mean": mu, "sigma": sigma, "second_moment": mu * mu + sigma * sigma,
            "exceedance_probability": float(norm.sf((strike - mu) / sigma)),
            "expected_excess_loss": float((mu - strike) * norm.cdf(d) + sigma * norm.pdf(d)),
            "payoff_of_mean": max(mu - strike, 0),
        })
    report = {
        "evidence_type": "constructed_exact_finite_support_optimization",
        "seed": SEED, "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "support": support.tolist(), "reference_law": reference.tolist(),
        "base_constraint_rank": int(np.linalg.matrix_rank(base)),
        "training_query_weights": weights.tolist(), "training_query_strikes": strikes.tolist(),
        "additional_query": {"weights": query_weights.tolist(), "strike": query_strike},
        "reference_query_mean": float(payoff @ reference),
        "exact_moment_bounds": exact, "hypothetical_error_sensitivity": tolerance,
        "gaussian_mean_embedding_example": gaussian,
        "limitations": [
            "Known finite support and exact marginal distributions are unusually strong assumptions.",
            "The LP extrema demonstrate possibility, not the frequency of failure in markets.",
            "The hypothetical error radius has no claimed statistical coverage.",
            "Equal optimal payoff-mean outputs do not imply equal irreducible training loss or equal full histories.",
            "No originality claim for moment bounds, conditional mean embeddings, or Jensen's inequality.",
        ],
    }
    (HERE / "query_identification.json").write_text(json.dumps(report, indent=2) + "\n")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    x = np.array([r["payoff_queries"] for r in exact])
    lo, hi = np.array([r["lower"] for r in exact]), np.array([r["upper"] for r in exact])
    axes[0].fill_between(x, lo, hi, color="#2b6cae", alpha=.22)
    axes[0].plot(x, lo, color="#2b6cae", lw=2)
    axes[0].plot(x, hi, color="#2b6cae", lw=2, label="Compatible payoff expectations")
    axes[0].axhline(payoff @ reference, color="#333d4d", ls="--", label="Reference law")
    axes[0].set(xlabel="Exact additional payoff means supplied", ylabel="Expected additional basket payoff",
                title="More queries narrow the unidentified range")
    axes[0].legend(frameon=False, fontsize=9)
    for n, color in [(16, "#a46c2e"), (32, "#648964"), (64, "#2b6cae")]:
        rows = [r for r in tolerance if r["payoff_queries"] == n]
        axes[1].plot([r["assumed_each_payoff_mean_error"] for r in rows], [r["width"] for r in rows],
                     marker="o", color=color, label=f"{n} payoff means")
    axes[1].set(xlabel="Assumed error allowed in each payoff mean", ylabel="Width of compatible payoff expectations",
                title="Small moment errors reopen the range")
    axes[1].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.grid(alpha=.15)
    fig.text(.5, .012, "Constructed 81-outcome world; all single and pairwise distributions are known exactly. No market evidence.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(HERE / "query_identification.png", dpi=180)
    fig.savefig(HERE / "query_identification.pdf")
    print(json.dumps({"reference_mean":report["reference_query_mean"], "exact_bounds":[{k:v for k,v in r.items() if not k.endswith("law")} for r in exact], "gaussian_example":gaussian}, indent=2))


if __name__ == "__main__":
    main()
