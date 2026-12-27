"""Exact population examples, not fitted models or financial-market evidence.

Run with Python, NumPy and matplotlib. Writes the figure and JSON beside this file.
The spectral example illustrates known slow-feature-analysis behavior; it is not
a new theorem or a counterexample to the matched-dimension isotropic LeJEPA result.
"""
from itertools import product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
a, b = 0.99, 0.50

# Independent stationary unit-variance Gaussian AR(1) sources S and F.
# Z_harmonic = (S, (S**2 - 1)/sqrt(2)) has covariance I but is not jointly Gaussian.
# Z_coordinates = (S, F) also has covariance I. Both have covariance effective rank 2.
# For the first representation, optimal one-step predictors multiply by a and a**2.
spectral = {
    "source_persistence": {"slow": a, "fast": b},
    "harmonic_representation": {
        "coordinates": ["S", "(S^2 - 1)/sqrt(2)"],
        "covariance_effective_rank": 2,
        "jointly_gaussian": False,
        "alignment_loss_sum": 2 * (1 - a) + 2 * (1 - a**2),
        "optimal_latent_prediction_mse_sum": 2 - a**2 - a**4,
        "fast_next_state_r2": 0,
    },
    "source_representation": {
        "coordinates": ["S", "F"],
        "covariance_effective_rank": 2,
        "jointly_gaussian": True,
        "alignment_loss_sum": 2 * (1 - a) + 2 * (1 - b),
        "optimal_latent_prediction_mse_sum": 2 - a**2 - b**2,
        "fast_next_state_r2": b**2,
    },
    "scope": "Whitening-only nonlinear state selection with anisotropic transitions.",
}
assert spectral["harmonic_representation"]["alignment_loss_sum"] < spectral["source_representation"]["alignment_loss_sum"]

# A distinct compression example: a linear projection of three independent Gaussian
# coordinates onto two dimensions. Gaussianity is exact for both candidate outputs.
rates = np.array([0.99, 0.98, 0.5])
gaussian_compression = {
    "source_persistence": rates.tolist(),
    "input_dimension": 3,
    "output_dimension": 2,
    "scope": "Optimal two-dimensional whitened LINEAR projection; not a nonlinear optimum claim.",
    "alignment_selected": {
        "coordinates": ["S1", "S2"],
        "alignment_loss_sum": float(2 * (2 - rates[:2].sum())),
        "fast_next_state_r2": 0,
        "output_distribution": "N(0,I_2)",
    },
    "query_preserving": {
        "coordinates": ["S1", "F"],
        "alignment_loss_sum": float(2 * (2 - rates[[0, 2]].sum())),
        "fast_next_state_r2": float(rates[2] ** 2),
        "output_distribution": "N(0,I_2)",
    },
}

# Three Bernoulli losses. Every world has exactly the same one- and two-variable
# distributions, but different higher-order dependence and basket loss probabilities.
outcomes = np.array(list(product([0, 1], repeat=3)), dtype=float)
total = outcomes.sum(axis=1).astype(int)
worlds = {}
for name, weights in {
    "Even number of losses": (total % 2 == 0).astype(float) / 4,
    "Independent losses": np.full(8, 1 / 8),
    "Odd number of losses": (total % 2 == 1).astype(float) / 4,
}.items():
    mean = weights @ outcomes
    centered = outcomes - mean
    covariance = (centered.T * weights) @ centered
    pmf = np.bincount(total, weights=weights, minlength=4)
    basket_mean = float(weights @ total)
    basket_variance = float(weights @ (total - basket_mean) ** 2)
    assert np.allclose(mean, [0.5] * 3)
    assert np.allclose(covariance, np.eye(3) * 0.25)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        for x, y in product([0, 1], repeat=2):
            assert np.isclose(weights[(outcomes[:, i] == x) & (outcomes[:, j] == y)].sum(), 0.25)
    worlds[name] = {
        "outcomes": outcomes.astype(int).tolist(),
        "probabilities": weights.tolist(),
        "individual_loss_means": mean.tolist(),
        "covariance": covariance.tolist(),
        "basket_loss_pmf": pmf.tolist(),
        "basket_loss_mean": basket_mean,
        "basket_loss_variance": basket_variance,
        "probability_all_three_lose": float(pmf[3]),
    }

report = {
    "status": "Exact synthetic population calculations; no learning, sampling or market experiment.",
    "spectral_example": spectral,
    "gaussian_compression": gaussian_compression,
    "dependence_example": worlds,
}
(OUT / "results.json").write_text(json.dumps(report, indent=2) + "\n")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={"wspace": 0.35})
blue, orange, teal = "#2458A6", "#C76427", "#16877B"
fig.suptitle("A healthy embedding can still answer the wrong questions", fontsize=17, fontweight="bold", y=1.01)

fast_rates = np.linspace(0.05, 0.989, 1000)
best_state_r2 = np.where(fast_rates > a**2, fast_rates**2, 0)
axes[0].plot(fast_rates, fast_rates**2, color=teal, lw=2.5, label="Keep the fast source")
axes[0].plot(fast_rates, best_state_r2, color=blue, lw=2.5, label="Minimize temporal alignment")
axes[0].axvline(a**2, color=orange, ls=":", lw=1.5)
axes[0].scatter([b], [0], color=blue, zorder=4)
axes[0].scatter([b], [b**2], color=teal, zorder=4)
axes[0].set(title="A. Slow features crowd out a useful source", xlabel="Persistence of the faster source", ylabel="R² for its next value", ylim=(-0.035, 1.05))
axes[0].legend(frameon=False, loc="upper left", fontsize=8.5)
axes[0].text(0.05, 0.66, "Both representations have\ncovariance effective rank 2.\nWhitening-only example.", transform=axes[0].transAxes, fontsize=9)

names = ["Keep two\nslow sources", "Keep slow +\nfast source"]
values = [0, 0.25]
axes[1].bar(names, values, color=[blue, teal], width=0.55)
axes[1].set(title="B. Exact Gaussianity does not fix compression", ylabel="R² for the faster source's next value", ylim=(0, 0.36))
for i, val in enumerate(values):
    axes[1].text(i, val + 0.01, f"{val:.2f}", ha="center", fontsize=12, fontweight="bold")
axes[1].text(0.5, 0.85, "3 Gaussian sources → 2 linear coordinates\nBoth outputs: N(0, I₂)", transform=axes[1].transAxes, ha="center", fontsize=9)

x = np.arange(4)
for i, (name, result) in enumerate(worlds.items()):
    axes[2].bar(x + (i - 1) * 0.24, result["basket_loss_pmf"], width=0.24,
                label=name, color=[blue, "#84909B", orange][i])
axes[2].set(title="C. Same pairwise behavior, different joint losses", xlabel="Number of simultaneous losses", ylabel="Probability", xticks=x, ylim=(0, 0.94))
axes[2].legend(frameon=False, fontsize=8.1, loc="upper left")
fig.text(0.5, -0.025, "Exact toy worlds, not financial results. A: anisotropic Gaussian dynamics with whitening. B: a linear compression example. C: Bernoulli loss worlds.", ha="center", fontsize=9, color="#444444")
fig.savefig(OUT / "predictive_state_examples.png", dpi=180, bbox_inches="tight", facecolor="white")
fig.savefig(OUT / "predictive_state_examples.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)
print(json.dumps({"spectral": spectral, "gaussian_compression": gaussian_compression,
                  "joint_loss_probabilities": {k: v["probability_all_three_lose"] for k, v in worlds.items()}}, indent=2))
