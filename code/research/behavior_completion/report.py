"""Consolidate measured completion evidence and export scientific figures."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import CONFIG, DOCS, RUN, read, save, utc


def mean_point(points, cfg, cell, head, target, metric="mse"):
    return float(
        np.mean(
            [
                points[f"{cell}_{s}"][head]["development"]["issuer_holdout"][target][
                    metric
                ]
                for s in cfg["seeds"]
            ]
        )
    )


def main():
    cfg = read(CONFIG)
    choice = read(RUN / "representation_selection.json")
    point = read(RUN / "evaluation/point_scores.json")
    paired = read(RUN / "evaluation/paired_points.json")
    probability = read(RUN / "evaluation/probabilistic_scores_and_slices.json")[
        "models"
    ]
    monitoring = read(RUN / "monitoring/results.json")
    DOCS.mkdir(parents=True, exist_ok=True)
    cells = {}
    curve = {}
    parents = []
    for cell in cfg["cells"]:
        cells[cell] = {}
        for head in ("original", "repaired"):
            cells[cell][head] = {
                k: mean_point(point, cfg, cell, head, k)
                for k in (
                    "return1",
                    "return5",
                    "return20",
                    "log_risk20",
                    "log_relative_volume20",
                    "beta_equity20",
                )
            }
            cells[cell][head]["equity_change_mse"] = mean_point(
                point, cfg, cell, head, "beta_equity20", "observed_prior_change_mse"
            )
            cells[cell][head]["conditional_mse"] = float(
                np.mean(
                    [
                        point[f"{cell}_{s}"][head]["development"]["issuer_holdout"][
                            "conditional_response_fixed_risk"
                        ]["standardized_squared_error"]
                        for s in cfg["seeds"]
                    ]
                )
            )
        curve[cell] = []
        for seed in cfg["seeds"]:
            parent = f"{cell}_{seed}"
            record = read(RUN / "parents" / parent / "complete.json")
            parents.append(record)
            curve[cell].append(
                [
                    r["selection_loss"]
                    for r in read(RUN / "parents" / parent / "learning_curve.json")[
                        "records"
                    ]
                ]
            )
    refs = {
        name: {
            k: point[name]["original"]["development"]["issuer_holdout"][k]["mse"]
            for k in (
                "return20",
                "log_risk20",
                "log_relative_volume20",
                "beta_equity20",
            )
        }
        for name in (
            "RMS_EWMA",
            "HAR_PERSIST",
            "C_tree",
            "R_tree",
            "C_ridge",
            "R_ridge",
            "PHYSICAL_CARRY",
        )
    }
    probability_summary = {}
    for name in [choice["parent"], "ZERO_EWMA", "FACTOR_EWMA"]:
        probability_summary[name] = probability[name]["stored_scores"]["development"][
            "issuer_holdout"
        ]
    for cell in cfg["cells"]:
        values = {}
        for h in (1, 5, 20):
            values[str(h)] = {}
            for regime in ("raw", "calibrated"):
                values[str(h)][regime] = {
                    key: float(
                        np.mean(
                            [
                                probability[f"{cell}_{seed}"]["stored_scores"][
                                    "development"
                                ]["issuer_holdout"][str(h)][regime][key]
                                for seed in cfg["seeds"]
                            ]
                        )
                    )
                    for key in (
                        "nll",
                        "crps",
                        "coverage80",
                        "width80",
                        "direction_brier",
                        "point_mae",
                    )
                }
        probability_summary[cell] = values
    finished_last = sum(p["last_selection_still_improving"] for p in parents)
    summary = {
        "at_utc": utc(),
        "selected": choice,
        "cells": cells,
        "references": refs,
        "probability": probability_summary,
        "paired": paired,
        "monitoring": monitoring,
        "candidate_parents": len(parents),
        "candidate_updates": sum(p["optimizer_updates"] for p in parents),
        "preflight_updates": 824,
        "unit_optimizer_updates": 2,
        "last_checkpoint_selected_parents": finished_last,
        "parent_active_hours_sum": sum(p["active_seconds"] for p in parents) / 3600,
        "campaign_wall_hours": read(RUN / "campaign_status.json")[
            "coordinator_active_seconds"
        ]
        / 3600,
        "historical_examples": read(RUN / "historical_examples/manifest.json"),
        "population": "503 current securities,500 CIKs;278 eligible fit issuers;112110 fit rows,423 fit dates;93 issuer holdouts,179 later dates;16 calendar blocks",
        "evidence": "Inspected survivor-conditioned historical development, modern-vintage facts and approximate publication timing; no prospective/economic identity confirmation",
    }
    save(RUN / "completion_summary.json", summary)
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"SUP": "#285a83", "JEPA": "#258475", "FIXED": "#a76828"}
    for cell, series in curve.items():
        a = np.asarray(series)
        mu = a.mean(0)
        sd = a.std(0, ddof=1)
        x = np.arange(1, 4)
        color = colors[cell.split("-")[0]]
        ax.plot(
            x,
            mu,
            label=cell,
            color=color,
            ls="-" if cell.endswith("R") else "--",
            marker="o",
        )
        ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.07)
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Complete supervised passes")
    ax.set_ylabel("2019 fit-issuer selection loss")
    ax.set_title("All cells receive complete, date-balanced coverage")
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(DOCS / "learning_curves.png", dpi=180)
    fig.savefig(DOCS / "learning_curves.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    contrasts = [
        ("SUP-C__vs__SUP-R", "Richer inputs"),
        ("SUP-R__vs__JEPA-R", "JEPA vs SUP"),
        ("FIXED-R__vs__JEPA-R", "JEPA vs FIXED"),
    ]
    for ax, (target, title) in zip(
        axes.flat,
        [
            ("return20", "20-session return"),
            ("log_risk20", "Future daily log RMS"),
            ("log_relative_volume20", "Future relative activity"),
            ("conditional_response", "Factor-response score"),
        ],
        strict=True,
    ):
        y = []
        errors = []
        for key, _ in contrasts:
            r = paired["original"][key]["issuer_holdout"][target]
            y.append(100 * r["relative_loss_reduction_b_over_a"])
            errors.append(np.asarray(r["paired_calendar_block_descriptive_95"]) * 100)
        e = np.asarray(errors)
        ax.errorbar(
            y,
            np.arange(3),
            xerr=np.maximum(
                0, np.c_[np.asarray(y) - e[:, 0], e[:, 1] - np.asarray(y)].T
            ),
            fmt="o",
            capsize=3,
            color="#285a83",
        )
        ax.axvline(0, color=".6", lw=1)
        ax.set_yticks(np.arange(3), [p[1] for p in contrasts])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("Error reduction (%), positive is better")
    fig.suptitle("Five-seed individual-loss contrasts on the same issuer holdout")
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    fig.text(
        0.02,
        0.01,
        "Descriptive95% paired60-session block intervals on179 dates. No independent confirmation or multiplicity claim.",
        fontsize=9,
    )
    fig.savefig(DOCS / "matched_contrasts.png", dpi=180)
    fig.savefig(DOCS / "matched_contrasts.pdf")
    plt.close(fig)
    selected = probability_summary[choice["parent"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    for i, regime in enumerate(("raw", "calibrated")):
        values = [100 * selected[str(h)][regime]["coverage80"] for h in (1, 5, 20)]
        axes[0].bar(np.arange(3) + (i - 0.5) * 0.3, values, 0.28, label=regime)
    axes[0].axhline(80, color=".4", ls="--")
    axes[0].set_xticks(np.arange(3), ["1", "5", "20"])
    axes[0].set_xlabel("Sessions")
    axes[0].set_ylabel("80% interval coverage (%)")
    axes[0].set_ylim(0, 100)
    axes[0].legend()
    axes[0].set_title("Selected neural artifact")
    for name, color in ((choice["parent"], "#285a83"), ("ZERO_EWMA", "#a76828")):
        axes[1].plot(
            [1, 5, 20],
            [
                100 * probability_summary[name][str(h)]["calibrated"]["crps"]
                for h in (1, 5, 20)
            ],
            marker="o",
            label=name,
            color=color,
        )
    axes[1].set_xlabel("Sessions")
    axes[1].set_ylabel("CRPS (return percentage points)")
    axes[1].set_title("Calibrated marginal forecast score")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DOCS / "uncertainty.png", dpi=180)
    fig.savefig(DOCS / "uncertainty.pdf")
    plt.close(fig)
    worlds = list(monitoring["results"])
    names = list(monitoring["results"][worlds[0]])
    matrix = np.array(
        [
            [monitoring["results"][w][n]["annual_alert_probability"] for w in worlds]
            for n in names
        ]
    )
    fig, ax = plt.subplots(figsize=(13, 5))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(
        np.arange(len(worlds)),
        [w.replace("_", " ") for w in worlds],
        rotation=50,
        ha="right",
        fontsize=8,
    )
    ax.set_yticks(np.arange(len(names)), names)
    ax.set_title("Actual frozen readouts: annual alerts across constructed mechanisms")
    fig.colorbar(image, ax=ax, label="Fraction of256 worlds with an alert")
    fig.tight_layout()
    fig.savefig(DOCS / "actual_monitoring.png", dpi=180)
    fig.savefig(DOCS / "actual_monitoring.pdf")
    plt.close(fig)
    with (DOCS / "experiment_table.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "cell",
                "head",
                "return20_mse",
                "log_rms20_mse",
                "activity20_mse",
                "equity_level_mse",
                "equity_change_mse",
                "conditional_mse",
            ]
        )
        for cell, heads in cells.items():
            for head, value in heads.items():
                writer.writerow(
                    [
                        cell,
                        head,
                        *[
                            value[k]
                            for k in (
                                "return20",
                                "log_risk20",
                                "log_relative_volume20",
                                "beta_equity20",
                                "equity_change_mse",
                                "conditional_mse",
                            )
                        ],
                    ]
                )
    rows = []
    for cell in cfg["cells"]:
        a = cells[cell]["original"]
        b = cells[cell]["repaired"]
        rows.append(
            f"| {cell} | {a['return20']:.6f} | {a['log_risk20']:.5f} | {a['log_relative_volume20']:.5f} | {b['log_relative_volume20']:.5f} | {a['conditional_mse']:.5f} |"
        )
    drows = []
    for h in (1, 5, 20):
        r = selected[str(h)]["calibrated"]
        baseline = probability_summary["ZERO_EWMA"][str(h)]["calibrated"]
        drows.append(
            f"| {h} | {r['nll']:.5f} | {100 * r['crps']:.4f} | {100 * r['coverage80']:.2f}% | {100 * r['width80']:.2f}% | {baseline['nll']:.5f} |"
        )

    def contrast(key, target, head="original"):
        r = paired[head][key]["issuer_holdout"][target]
        lo, hi = r["paired_calendar_block_descriptive_95"]
        return f"{100 * r['relative_loss_reduction_b_over_a']:.3f}% [{100 * lo:.3f}%, {100 * hi:.3f}%]"

    text = f"""# WORLDLINE: completed company-behavior comparison

Start with the [interpretation and decision](DECISION.md) and [replay commands](REPLAY.md). Numerical results, controls and their limitations are recorded below.

This report records a bounded daily US-equity development experiment and a functioning historical prediction adapter. **All30 candidate fits completed**, each42,618 updates over three complete passes: **1,278,540 trajectory updates**. Additional disposable qualification:824 updates plus two unit-test updates. No further candidate campaign, larger model or data search follows automatically.

The selected representation cell is **{choice["chosen_cell"]}**, using the median-validation-loss seed **{choice["representative_seed"]}** for the historical artifact. Its choice uses the original2019fit-issuer aggregate averaged over five seeds. It is the selected neural representation in this experiment; stronger classical forecasts remain visible. The old EWMA deployment choice and earlier negative studies are preserved.

## Information, objective and readout findings

On the same inspected93-issuer/179-date development holdout, positive means lower MSE. Brackets are descriptive95% paired60-session block intervals, conditional on five seeds. They are not confirmation or multiplicity-adjusted findings.

| Contrast | Future activity | Future log RMS risk | Return20 | Fixed-risk response |
| --- | ---: | ---: | ---: | ---: |
| SUP-R versus SUP-C | {contrast("SUP-C__vs__SUP-R", "log_relative_volume20")} | {contrast("SUP-C__vs__SUP-R", "log_risk20")} | {contrast("SUP-C__vs__SUP-R", "return20")} | {contrast("SUP-C__vs__SUP-R", "conditional_response")} |
| JEPA-R versus SUP-R | {contrast("SUP-R__vs__JEPA-R", "log_relative_volume20")} | {contrast("SUP-R__vs__JEPA-R", "log_risk20")} | {contrast("SUP-R__vs__JEPA-R", "return20")} | {contrast("SUP-R__vs__JEPA-R", "conditional_response")} |
| JEPA-R versus FIXED-R | {contrast("FIXED-R__vs__JEPA-R", "log_relative_volume20")} | {contrast("FIXED-R__vs__JEPA-R", "log_risk20")} | {contrast("FIXED-R__vs__JEPA-R", "return20")} | {contrast("FIXED-R__vs__JEPA-R", "conditional_response")} |

![Matched contrasts](matched_contrasts.png)

| Cell, five-seed means | Return20 MSE | Log RMS MSE | Activity MSE | Activity after repair | Fixed-risk response MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

The full scorecard includes SUP/JEPA/FIXED in both C/R views; original and identical repaired heads; all eight targets; exposure levels and observed-prior change error; rank measures; conditional scores; seeds and yearly/stress slices. Exposure repair has a historical-beta bypass and must not be credited entirely to the latent. Lower latent loss, teacher decodability or a repaired head alone does not establish better predictive information.

## What changed before this campaign

The new implementation corrects running target/condition/fixed-target first and second moments, preserving common variation between dates. Actual conditions still exclude the entire scored issuer. The twenty-session future packet now includes returns and daily comparable volume relative to one fixed, pre-issue20-session mean, with separate masks. Missing volume preserves return supervision. FIXED projects both channels and their masks. SUP gets the same training-only future condition as JEPA.

All112,110 eligible canonical fit rows are scored exactly once in each pass. Date/support weights reproduce the original equal-calendar loss, including397 remainder batches/pass. No per-batch normalization cancels those weights. Checkpoints at2000 updates are diagnostics; selection occurs only after complete passes. {finished_last} of30 parents selected the final pass, which records remaining budget sensitivity rather than proving convergence. There was no automatic extension.

![Learning curves](learning_curves.png)

The auxiliary coefficient was calibrated once after20 updates. Its later encoder-gradient ratios and teacher variance were reconstructed from immutable checkpoints using the next fixed scheduled fit batch, without optimizer updates. This is disclosed as checkpoint replay, not an original full step log. Teacher activity/risk decoding uses fit-only dates, not heldout forecast labels. Core history activity projection columns have no data gradient; future teacher sensitivity is measured rather than described as newly learned activity columns.

## Marginal uncertainty and the historical demonstration

The common Student-t location/scale family is fitted to every parent's frozen state with identical fit/selection/calibration roles. Its degrees of freedom are shared and chosen on a fit-only reference. Scale uses issue-only total-EWMA RMS as an offset;2020calibration uses fit CIKs only. This stage does not alter the fixed risk used in representation response comparisons. Marginals are approximate, unbounded Student-t distributions, not a coherent joint path, copula or trading policy. [Scoring formula](https://scoringrules.readthedocs.io/en/latest/forecast_dists.html#student-s-t-distribution).

| Horizon | Selected neural NLL | CRPS, return pp | Actual80% coverage | Mean80% width | Zero/EWMA NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(drows)}

![Uncertainty](uncertainty.png)

Yearly and fit-threshold high-volatility slices are included. Calibration-period slices are in-calibration diagnostics, not out-of-sample stress confirmation. Direction has its own Brier/accuracy and fit-base comparison; distribution quality is not evidence of trading profit.

The historical bundle contains only issued-time encoder/observable parameters and fitted readouts. It contains no teacher, optimizer, future-view running moments or future packet. Predict and Predict All use one canonical snapshot and return the same company row. Observable target scalers are fit-period parameters. The examples include an ordinary day, a dated SEC-availability case and a recent available historical prefix. Later actual outcomes are attached separately from the forecast.

**Clock:** inputs end at i-1 while labels are close i to close i+h. Close i is not admitted, so receipts provide a future-interval return and explicitly no issued dollar-price endpoint. The latest known comparable close is context only. The selected/calibrated artifact rejects pre-2023 issuance and all reserve-crossing histories. August2026source data are not called live November inputs. Publication timing for facts is approximate filed-date-plus-one-session, not original accepted timestamps.

## Actual M6 evaluation

The frozen SUP/JEPA/FIXED readouts for the selected information set/representative seed are tested with original and repaired exposure heads, rolling exposures and risk-only controls. The simulated histories are fully warmed before both compared states, avoiding an earlier loading-availability artifact. Independent256stable calibration worlds set covariance and annual thresholds before256evaluation worlds per mechanism. Unknown onsets, heavy tails, changing volatility and all-world denominators are retained. There are14mechanisms, including an unobserved fourth-driver correlation shift with a fixed company function.

![Actual model monitoring](actual_monitoring.png)

Annual alerts, false alerts in null worlds, within90-session sensitivity, delay, episodes, support and Wilson intervals are separate in `monitoring/results.json`. Missingness/weak excitation can cause abstention; zero alerts with no coverage is not success. These out-of-domain constructed tests do not financially calibrate a detector. A changed risk/activity forecast is not a changed response mechanism, and the exposure head cannot independently validate itself. **Economic identity migration remains unvalidated.** Independent disjoint future relationships and dated economic corroboration have not been supplied by this experiment.

## Architecture and capability status

| Role | Implemented behavior | Evidence boundary |
| --- | --- | --- |
| M1 company / M2 market | Joint temporal126-session encoder with dated facts,64-dimensional state | Shared weights, company-specific histories; August encoders are historical controls |
| M3 relations | Detached future peer condition during training, whole-CIK exclusion | No inference graph or causal relation discovery |
| M4 prediction | Eight observable point targets and fitted marginal return readout | No general nonlinear market simulator or coherent joint scenarios |
| M5 target | EMA future return/activity encoder | Removed from serving; future information never enters issued adapter |
| M6 monitoring | Frozen readout tested on unknown-onset challenges | Report measured failures and abstention; economic validation remains open |

MC-JEPA is direct prior art for the training-only market conditioning through history-dependent loadings. This is a small daily return/activity adaptation with matched supervised/fixed-target controls, not a minute-data reproduction or a new conditioning theorem. [Primary method](https://arxiv.org/html/2611.13572v1). A defensible paper reports the measured information/objective/readout effects and failure modes. Adding volume and fixing standard moment estimation do not establish new-method novelty.

## Source scope, integrity and use

The broad population has503current securities/500CIKs, with278eligible fit issuers on423 dates. The inspected issuer holdout has93names/179dates and16calendar blocks. Today's constituents are not a historical index universe. Modern-vintage CompanyFacts and approximate clocks remain; the395-name dollar-volume overlap gate and all original missingness/unit masks remain. No2021 numeric observation or ancestry, protected/heldout peer target, old normalized store, unadmitted Alpaca row, paid provider, cloud upload, outreach, agent or dashboard enters the campaign.

The candidate runner completed in {summary["campaign_wall_hours"]:.3f} coordinator wall hours with two single-thread workers. Sum of per-parent elapsed work is {summary["parent_active_hours_sum"]:.3f} hours, including model evaluation/export/repair. This is measured elapsed work, not a GPU estimate. Exact interrupted resume covers online/EMA/moments/optimizer/RNG/cursor/lambda/selection; corrupt checkpoints are rejected. The final audit and seal bind the new artifacts while verifying all prior seals.

Use the replay guide for commands. Scientific source code, source/label hashes, matched schedules, all checkpoints and score tables remain available locally. This is a functioning retrospective research system. Current deployment, prospective confirmation, coherent joint simulation, profitable trading and economically validated identity change remain outside its demonstrated capability.
"""
    (DOCS / "README.md").write_text(text)
    save(DOCS / "summary.json", summary)
    print(
        {
            "completion_report": str(DOCS / "README.md"),
            "figures": 4,
            "full_experiment_table": True,
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
