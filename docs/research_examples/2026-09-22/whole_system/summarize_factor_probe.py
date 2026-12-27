"""Check the saved aggregate arithmetic and render the factor-rank comparison."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]


def readout(relative):
    local = HERE.parent / relative
    return local if local.is_file() else PROJECT / "experiments/results/E03/readout_1" / relative


def main():
    result = json.loads(readout("whole_system/factor_copula_results.json").read_text())
    scores = pd.read_csv(readout("whole_system/factor_copula_origin_scores.csv"))
    assert not scores.duplicated(["origin", "model"]).any()
    assert len(scores) == 4 * 831
    years = pd.to_datetime(scores.origin).dt.year
    periods = {"all": np.ones(len(scores), dtype=bool), "2010-2021": years <= 2021,
               "2022-2023": years.between(2022, 2023), "2024-2026": years >= 2024}
    maximum_summary_error = 0.
    for period, mask in periods.items():
        rows = scores[mask]
        assert rows.origin.nunique() == result["summaries"][period]["origins"]
        for model, recorded in result["summaries"][period]["models"].items():
            model_rows = rows[rows.model == model]
            for metric, value in recorded.items():
                maximum_summary_error = max(maximum_summary_error, abs(float(model_rows[metric].mean()) - value))
        wide = rows.pivot(index="origin", columns="model", values="basket_crps")
        for rank in [1, 2, 4]:
            measured = float((wide[f"rank_{rank}"] - wide.full_gaussian).mean())
            for contrast in result["paired_crps_contrasts"][period][f"rank_{rank}_minus_full"]:
                assert abs(measured - contrast["mean_difference"]) < 1e-12
    assert maximum_summary_error < 1e-12
    verification = dict(result["verification"], maximum_csv_summary_error=maximum_summary_error,
                        period_counts_and_paired_mean_differences="passed", matched_origin_model_rows=len(scores))
    (HERE / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for period, offset, color, label in [("all", -.11, "#2b6cae", "2010–2026: 831 origins"),
                                          ("2024-2026", .11, "#bb7745", "2024–2026: 132 origins")]:
        rows = [result["paired_crps_contrasts"][period][f"rank_{rank}_minus_full"][1] for rank in [1, 2, 4]]
        mean = 10000 * np.array([r["mean_difference"] for r in rows])
        low = 10000 * np.array([r["lower_95"] for r in rows])
        high = 10000 * np.array([r["upper_95"] for r in rows])
        ax.errorbar(mean, np.arange(3) + offset, xerr=np.vstack([mean - low, high - mean]),
                    fmt="o", color=color, capsize=4, label=label)
    ax.axvline(0, color="#9298a0", lw=1)
    ax.set(yticks=np.arange(3), yticklabels=["1 shared factor", "2 shared factors", "4 shared factors"],
           xlabel="Basket CRPS difference × 10,000 versus full Gaussian copula\nPositive means worse",
           title="Compact dependence is competitive overall; later differences matter")
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    ax.grid(axis="x", alpha=.16)
    fig.text(.5, .018, "Same individual-asset marginals. Nominal paired 95% block intervals, 20 origins per block.\nExploratory eight-fund panel; shared rank is not a count of economic forces.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .11, 1, 1))
    fig.savefig(HERE / "factor_copula.png", dpi=180)
    fig.savefig(HERE / "factor_copula.pdf")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
