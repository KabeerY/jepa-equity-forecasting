"""Two measured diagnostics; no training, selection or production writes."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FOLDER = Path(__file__).parent
audit = json.loads((FOLDER / "independent_audit.json").read_text())
forecast = json.loads((FOLDER / "forecast_diagnostics.json").read_text())
plt.rcParams.update(
    {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
)
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
names = ["Original\nslope", "100× larger\nslope", "Intercept\nchange"]
keys = ["issuer_slope", "issuer_slope_100_times", "intercept"]
scores = [audit["m6_oracle"]["records"][key]["old_response_score"] for key in keys]
bars = axes[0].bar(names, scores, color=["#D47742", "#D47742", "#237B75"], width=0.6)
axes[0].axhline(0.99, color="#3B4349", linestyle="--", label="Selected threshold: 0.99")
axes[0].set_ylim(0, 1.15)
axes[0].set_ylabel("Existing M6 response score")
axes[0].set_title(
    "M6 misses known slope changes\nEven with essentially exact coefficients",
    loc="left",
    pad=16,
)
axes[0].bar_label(bars, fmt="%.3f", padding=4)
axes[0].legend(loc="lower right", frameon=False)
years = ["2024", "2025", "2026"]
gain = []
for year in years:
    scores = forecast["years"][year]["MARKET_JEPA"]["scores"]
    old = scores["annual"]["issuer_holdout"]["forecast_score"]
    centered = scores["pca_center_annual"]["issuer_holdout"]["forecast_score"]
    gain.append(100 * (old - centered) / old)
bars = axes[1].bar(years, gain, color="#3177A8", width=0.6)
axes[1].set_ylim(0, 7.5)
axes[1].bar_label(bars, fmt="%.2f%%", padding=5)
axes[1].set_ylabel("CRPS score improvement over original JEPA (%)")
axes[1].set_title(
    "Forecast mean is a repair target\nJEPA shape retained; PCA supplies its mean",
    loc="left",
    pad=16,
)
fig.suptitle(
    "Independent delivery audit · frozen models · no training",
    fontsize=16,
    fontweight="bold",
)
fig.supxlabel(
    "Post-hoc diagnostics. Neither result establishes JEPA superiority or a qualified identity detector.",
    fontsize=10,
)
fig.savefig(FOLDER / "diagnosis.png", dpi=170)
plt.close(fig)
