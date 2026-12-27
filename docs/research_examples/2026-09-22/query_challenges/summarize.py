"""Check saved signed-query results and render the exploratory comparison.

This verifies saved arithmetic and provenance; it does not independently audit
the price vendor, historical publication times, or the original forecast code.
"""

import ast
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def readout(relative):
    local = HERE.parent / relative
    return local if local.is_file() else ROOT / "experiments/results/E03/readout_1" / relative


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    result = json.loads(readout("query_challenges/results.json").read_text())
    frame = pd.read_csv(readout("query_challenges/origin_scores.csv"))
    protocol = json.loads(readout("query_challenges/protocol.json").read_text())
    parent = json.loads(readout("etf_dependence_results.json").read_text())
    assert result["protocol"] == protocol
    assert sha(readout("query_challenges/protocol.json")) == result["protocol_sha256"]
    assert sha(readout("etf_dependence_protocol.json")) == result["parent_protocol_sha256"]
    assert sha(ROOT / parent["protocol"]["source"]) == result["source_sha256"]
    assert len(frame) == 831 * 6 * 2
    assert not frame.duplicated(["origin", "model", "family"]).any()
    assert set(frame.model) == set(protocol["models"])
    assert set(frame.family) == {"long_only", "pair_spreads"}
    by_origin = frame.groupby("origin")
    assert (by_origin.size() == 12).all()
    assert (by_origin.target_end.nunique() == 1).all()
    support = frame[["origin", "target_end"]].drop_duplicates().sort_values("origin")
    assert (support.target_end <= support.origin.shift(-1)).iloc[:-1].all()
    # This date check allows a prior target to end on the next origin.
    # The current five-session stride does use that same close; increments do not overlap.

    years = pd.to_datetime(frame.origin).dt.year
    masks = {"all": np.ones(len(frame), dtype=bool), "2010-2021": years <= 2021,
             "2022-2023": years.between(2022, 2023), "2024-2026": years >= 2024}
    max_error = 0.0
    summary_rows = []
    for period, mask in masks.items():
        for family in ["long_only", "pair_spreads"]:
            rows = frame[mask & (frame.family == family)]
            recorded = result["summaries"][period][family]
            assert rows.origin.nunique() == recorded["origins"]
            assert np.allclose(rows.groupby("origin").realized_second_moment.std(), 0)
            wide = rows.pivot(index="origin", columns="model", values="crps")
            for model, values in recorded["models"].items():
                actual = rows[rows.model == model][list(values)].mean()
                error = np.max(np.abs(actual.to_numpy() - np.array(list(values.values()))))
                max_error = max(max_error, float(error))
                baseline = recorded["models"]["full_gaussian"]["crps"]
                entry = {"period": period, "family": family, "model": model,
                         "origins": recorded["origins"], **values,
                         "crps_percent_vs_full_gaussian": 100 * (values["crps"] / baseline - 1),
                         "predicted_to_realized_second_moment": values["predicted_second_moment"] / values["realized_second_moment"]}
                if model != "full_gaussian":
                    delta = (wide[model] - wide.full_gaussian).mean()
                    for interval in result["paired_crps_contrasts"][period][family][model]:
                        assert interval["origins"] == len(wide)
                        assert abs(delta - interval["mean_difference"]) < 1e-12
                        assert interval["lower_95"] <= interval["upper_95"]
                    interval = result["paired_crps_contrasts"][period][family][model][1]
                    assert interval["block_origins"] == 20
                    entry.update({"difference": interval["mean_difference"],
                                  "lower_95_block20": interval["lower_95"],
                                  "upper_95_block20": interval["upper_95"]})
                summary_rows.append(entry)
    assert max_error < 1e-12
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(HERE / "summary.csv", index=False)
    assert result["verification"]["maximum_single_asset_crps_difference"] < 1e-12
    assert max(result["verification"]["per_model_long_only_reproduction_errors"].values()) < 1e-12
    for family, weights in result["query_weights"].items():
        w = np.asarray(weights)
        assert w.shape == (19 if family == "long_only" else 28, 8)
        assert np.allclose(np.abs(w).sum(axis=1), 1)
        if family == "pair_spreads":
            assert np.allclose(w.sum(axis=1), 0)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.8), sharex=True, sharey=True)
    models = ["scaled_joint", "rank_1", "rank_2", "rank_4"]
    labels = ["Historical joint scenarios", "1 shared component", "2 shared components", "4 shared components"]
    colors = ["#197c80", "#b2632c", "#526ba9", "#825e99"]
    for ax, family, title in zip(axes, ["long_only", "pair_spreads"],
                                 ["19 long-only baskets", "28 fixed pair spreads"]):
        for i, (model, color) in enumerate(zip(models, colors)):
            d = result["paired_crps_contrasts"]["all"][family][model][1]
            point = d["mean_difference"] * 10000
            error = np.array([[d["mean_difference"] - d["lower_95"]],
                              [d["upper_95"] - d["mean_difference"]]]) * 10000
            ax.errorbar(point, i, xerr=error, fmt="o", color=color, capsize=4,
                        markersize=7, elinewidth=2)
        ax.axvline(0, color="#333333", lw=1)
        ax.set_title(title, pad=15, fontweight="bold")
        ax.set_yticks(range(len(models)), labels)
        ax.set_xlim(-.40, .40)
        ax.grid(axis="x", alpha=.18)
        ax.set_xlabel("CRPS difference × 10,000")
    axes[0].invert_yaxis()
    fig.suptitle("The forecast can look adequate until the financial question changes", x=.5, y=.97,
                 fontsize=15, fontweight="bold")
    fig.text(.5, .895, "Difference from full Gaussian copula · identical individual-asset marginals · lower is better",
             ha="center", fontsize=10.5, color="#3b4752")
    fig.subplots_adjust(left=.23, right=.98, top=.79, bottom=.26, wspace=.14)
    fig.text(.04, .15, "831 origins, 2010–2026 · five-session targets · eight surviving ETFs · exploratory historical sample", fontsize=10)
    fig.text(.04, .105, "Bars: nominal paired 95% intervals, 20-origin circular blocks. Dependence and multiple comparisons remain limitations.", fontsize=9.3)
    fig.text(.04, .06, "Independence is omitted from the plot scale: CRPS was 2.446% worse on baskets and 4.103% worse on spreads.", fontsize=9.5)
    fig.savefig(HERE / "query_challenges.png", dpi=180, facecolor="white")
    fig.savefig(HERE / "query_challenges.pdf", facecolor="white")
    plt.close(fig)

    # A constructed exposure-identity example, not an empirical financial result.
    constructed = {
        "evidence_type": "exact_constructed_same_claim_example",
        "assumptions": "One random payoff R has variance 1; all tickets reference exactly the same claim, with the same terms and no funding, transaction, counterparty, settlement or margin differences.",
        "one_position_variance": 1.0,
        "two_half_tickets_correct_variance": float(np.array([.5, .5]) @ np.ones((2, 2)) @ np.array([.5, .5])),
        "two_half_tickets_if_incorrectly_independent_variance": .5,
        "net_long_short_correct_variance": float(np.array([1., -1.]) @ np.ones((2, 2)) @ np.array([1., -1.])),
        "net_long_short_if_incorrectly_independent_variance": 2.0,
        "interpretation": "A different bookkeeping description must not create diversification or risk; this tests claim identity and aggregation, not market predictability or a new theorem."
    }
    (HERE / "exposure_identity_example.json").write_text(json.dumps(constructed, indent=2) + "\n")
    for file in [HERE / "probe.py", HERE / "summarize.py"]:
        ast.parse(file.read_text())
    checks = {
        "status": "passed", "score_rows": len(frame), "origins": len(support),
        "first_origin": support.origin.min(), "last_origin": support.origin.max(),
        "last_target_end": support.target_end.max(),
        "maximum_saved_summary_error": max_error,
        "source_sha256_verified": result["source_sha256"],
        "protocol_and_parent_protocol_hashes_verified": True,
        "common_support_and_exposure_weights_checked": True,
        "saved_marginal_and_parent_reproduction_checks_passed": True,
        "scope": "Checks saved score arithmetic, date support, protocol/source hashes and exposure identities. Does not independently validate vendor history or regenerate forecast draws.",
        "artifacts_sha256": {name: sha(readout("query_challenges/" + name)) for name in ["protocol.json", "probe.py", "results.json", "origin_scores.csv", "summary.csv", "summarize.py", "exposure_identity_example.json"]}
    }
    (HERE / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
