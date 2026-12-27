"""Render recorded exploratory results and independently check target arithmetic."""

import importlib.util
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]


def readout(relative):
    local = HERE / relative
    return local if local.is_file() else PROJECT / "experiments/results/E03/readout_1" / relative


def main():
    result = json.loads(readout("etf_dependence_results.json").read_text())
    scores = pd.read_csv(readout("etf_dependence_origin_scores.csv"))
    raw = pd.read_parquet(PROJECT / result["protocol"]["source"])
    assets = result["protocol"]["universe"]
    prices = raw[raw.ticker.isin(assets)].pivot(index="date", columns="ticker", values="adj_close").sort_index()[assets]
    weights = np.asarray(result["query_weights"])[len(assets):]
    previous_end, max_error = None, 0.
    for row in scores[scores.model == "scaled_joint"].itertuples():
        origin, start, end = pd.Timestamp(row.origin), pd.Timestamp(row.target_start), pd.Timestamp(row.target_end)
        oi, si, ei = (prices.index.get_loc(d) for d in [origin, start, end])
        assert si == oi + 1 and ei == oi + 5
        assert previous_end is None or start > previous_end
        previous_end = end
        loss = -(prices.loc[end].to_numpy() / prices.loc[origin].to_numpy() - 1) @ weights.T
        max_error = max(max_error, abs(float(np.mean(loss > .01)) - row.realized_loss_1pct_frequency),
                        abs(float(np.mean(loss > .03)) - row.realized_loss_3pct_frequency))
    assert max_error < 1e-12
    spec = importlib.util.spec_from_file_location("probe", HERE / "etf_dependence_probe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert np.allclose(module.crps(np.array([[0.], [1.]]), np.array([.25])), [.25])
    assert np.allclose(module.crps(np.array([[2.], [2.]]), np.array([.5])), [1.5])
    verification = {
        "independent_direct_price_ratio_targets": "passed", "max_frequency_difference": max_error,
        "nonoverlapping_five_session_targets": "passed", "last_target_end": str(previous_end.date()),
        "crps_two_point_and_point_mass_reference_calculations": "passed",
        "matched_marginal_max_crps_difference": result["matched_marginal_max_crps_difference"],
        "scope": "Numerical and observed-session checks, not independent exchange-calendar or price-vendor verification",
    }
    (HERE / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    models = result["summaries"]["all"]["models"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    names = ["scaled_joint", "scaled_gaussian_copula", "scaled_independent"]
    labels = ["Historical\ndependence", "Gaussian\ncopula", "Independent\nassets"]
    values = [100 * models[name]["predicted_loss_3pct_frequency"] for name in names]
    axes[0].bar(labels, values, color=["#2b6cae", "#71906c", "#bb7745"], width=.6)
    observed = 100 * models["scaled_joint"]["realized_loss_3pct_frequency"]
    axes[0].axhline(observed, color="#303a4b", ls="--", label=f"Observed average: {observed:.2f}%")
    axes[0].set(ylabel="Mean probability of a five-session loss above 3%", title="Same individual-asset forecasts; different basket risk")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylim(0, 5.1)
    for i, value in enumerate(values):
        axes[0].text(i, value + .10, f"{value:.2f}%", ha="center")
    contrast_names = ["scaled_joint_minus_historical_joint", "scaled_independent_minus_scaled_joint", "scaled_gaussian_copula_minus_scaled_joint"]
    contrast_labels = ["Volatility scaling\nminus unscaled", "Independence\nminus historical dependence", "Gaussian copula\nminus historical dependence"]
    for period, offset, color, label in [("all", -.12, "#2b6cae", "2010–2026 (831 origins)"), ("2024-2026", .12, "#bb7745", "2024–2026 (132 origins)")]:
        rows = [result["paired_crps_contrasts"][period][name][1] for name in contrast_names]
        mean = np.array([row["mean_difference"] for row in rows]) * 10000
        lower = np.array([row["lower_95"] for row in rows]) * 10000
        upper = np.array([row["upper_95"] for row in rows]) * 10000
        axes[1].errorbar(mean, np.arange(3) + offset, xerr=np.vstack([mean - lower, upper - mean]),
                         fmt="o", capsize=3, color=color, label=label)
    axes[1].axvline(0, color="#9298a0", lw=1)
    axes[1].set(yticks=np.arange(3), yticklabels=contrast_labels,
                xlabel="Paired CRPS difference × 10,000; negative favors first", title="Aggregate gains do not settle later-period performance")
    axes[1].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    axes[1].grid(axis="x", alpha=.15)
    fig.text(.5, .012, "Exploratory named-ETF panel. Error bars: paired 95% circular block-bootstrap intervals, 20 origins per block. No trading claim.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig(HERE / "etf_dependence.png", dpi=180)
    fig.savefig(HERE / "etf_dependence.pdf")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
