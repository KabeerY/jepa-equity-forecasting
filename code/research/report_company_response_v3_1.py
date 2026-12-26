"""Produce the final model readout from saved comparisons, calibration and audit receipts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from worldline_models.company_response_v3_1.training import save_json


def main():
    project = Path(__file__).resolve().parents[2]
    run = project / "artifacts/research/company_response_v3_1_2026-11-13_v1"
    out = project / "docs/research_examples/2026-11-13/company_response_v3_1"
    results = json.loads((run / "results.json").read_text())
    audit = json.loads((run / "verification.json").read_text())
    assert audit["status"] == "passed" and audit["full_parents"] == 30
    selected = results["selected_by_validation"]
    models = results["models"]
    display = json.loads((run / "display_calibration_evaluation.json").read_text())
    supplementary = json.loads((run / "supplementary_controls.json").read_text())
    yearly = json.loads((run / "yearly_model_evaluation.json").read_text())
    mc = {}
    for group in (selected, "K", "EMA"):
        primary = run / "scores" / group
        if models[group]["parents"] == 5:
            primary = primary / "seed_61111"
        low = json.loads((primary / "score.json").read_text())["summary"][
            "fit_issuers"
        ]["F"]
        high = json.loads((run / "monte_carlo" / group / "score512.json").read_text())[
            "summary"
        ]["fit_issuers"]["F"]
        mc[group] = {
            "F256": low,
            "F512": high,
            "difference": high - low,
            "neural_seed": 61111 if models[group]["parents"] == 5 else None,
        }
    order = sorted(models, key=lambda a: models[a]["validation_F"])
    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), constrained_layout=True)
    y = np.arange(len(order))
    colors = [
        "#176f77" if a == selected else "#6657a5" if a == "EMA" else "#9aa7b2"
        for a in order
    ]
    axes[0].barh(y, [models[a]["score_F"] for a in order], color=colors)
    axes[0].set(
        yticks=y,
        yticklabels=order,
        xlabel="Normalized CRPS (lower is better)",
        title="Historical forecast score",
    )
    axes[0].invert_yaxis()
    axes[1].barh(
        y, [100 * models[a]["horizons"]["20"]["cover80"] for a in order], color=colors
    )
    axes[1].set(
        yticks=y,
        yticklabels=[],
        xlabel="Actual coverage (%)",
        title="20-session nominal 80% interval",
        xlim=(0, 100),
    )
    axes[1].axvspan(75, 85, color="#dceee5", alpha=0.6, zorder=0)
    axes[1].axvline(80, color="#276749", lw=1, ls="--")
    axes[1].invert_yaxis()
    fig.suptitle(
        "WORLDLINE v3.1 | inspected historical development | selection uses 2016 H1"
    )
    for suffix in ("png", "svg"):
        fig.savefig(out / f"score_and_coverage.{suffix}", dpi=180)
    plt.close(fig)
    best_neural = min(
        (a for a in models if models[a]["parents"] == 5),
        key=lambda a: models[a]["validation_F"],
    )
    falsifier_order = list(dict.fromkeys(("K", "EMA", best_neural, "ROLLING252")))
    falsifiers = {
        a: json.loads((run / "falsifiers" / f"{a}.json").read_text())
        for a in falsifier_order
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    for j, (arm, f) in enumerate(falsifiers.items()):
        for axis, world in zip(
            axes, ("market_volatility", "issuer_slope"), strict=True
        ):
            r = f["worlds"][world]
            lo, hi = r["wilson95"]
            p = r["rate"]
            axis.bar(j, 100 * p, color=("#6696bd", "#8068aa", "#438477", "#9aa7b2")[j])
            axis.errorbar(
                j,
                100 * p,
                yerr=np.array([[100 * (p - lo)], [100 * (hi - p)]]),
                color="#243746",
                capsize=4,
            )
    for axis in axes:
        axis.set(
            xticks=range(len(falsifiers)),
            xticklabels=list(falsifiers),
            ylabel="Eligible anchors (%)",
        )
    axes[0].axhline(7.5, color="#b83232", ls="--", label="Upper-CI budget 7.5%")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Volatility-only false alerts")
    axes[1].axhline(70, color="#b83232", ls="--", label="Sensitivity target 70%")
    axes[1].legend(fontsize=8)
    axes[1].set(title="Planted issuer-change sensitivity", ylim=(0, 100))
    fig.suptitle(
        "Frozen trained readouts | 256 fresh worlds per mechanism | Wilson 95% intervals"
    )
    for suffix in ("png", "svg"):
        fig.savefig(out / f"change_falsifier.{suffix}", dpi=180)
    plt.close(fig)
    comparisons = results["paired_date_differences"]
    jepa_checks = []
    for comparator in ("K", "FIXED", "MULTI"):
        paired = comparisons[f"EMA_minus_{comparator}"]["60"]
        improvement = (
            models[comparator]["score_F"] - models["EMA"]["score_F"]
        ) / models[comparator]["score_F"]
        jepa_checks.append(
            {
                "comparator": comparator,
                "relative_improvement": improvement,
                "paired_60": paired,
                "clears_numeric_threshold": bool(
                    improvement >= 0.01 and paired["interval"][1] < 0
                ),
                "formal_promotion_qualified": False,
            }
        )
    card = {
        "name": "WORLDLINE company response v3.1",
        "selected_forecaster": selected,
        "validation_best_neural": best_neural,
        "display_calibration_evaluation": display,
        "yearly_evaluation": yearly,
        "monte_carlo_sensitivity": mc,
        "stress_and_direction_qualification": "not established; 2018 undercoverage and no fitted-base directional win",
        "training": {
            "full_neural_parents": 30,
            "forecaster_updates": 60000,
            "packet_optimizer_updates": 66000,
            "seeds": [61111, 61112, 61113, 61114, 61115],
            "fixed_last_step": 2000,
            "fit_through": "2015-12-31",
            "original_securities": 32,
            "fit_issuers": 30,
        },
        "source_repair": json.loads(
            (run / "source_repair_audit_final.json").read_text()
        ),
        "architecture": "shared 126-session patch attention towers; 252-session measured exposure anchor; bounded response correction; EWMA risk; training-only packet teacher; peer pooling disabled",
        "prediction": "provider-aware capital returns at 1/5/20 sessions; ordinary dividends excluded; no invented starting price under lag-one availability",
        "source_hash": results["source_hash"],
        "data_hash": results["data_hash"],
        "teacher_effect_checks": jepa_checks,
        "structural_falsifier_passes": {
            a: f["specific_gate_passed"] for a, f in falsifiers.items()
        },
        "economic_change_adjudication": "not performed; unknown",
        "deployment": "historical research replay only",
        "limits": [
            "inspected early development dates",
            "final-vintage records and assumed publication delay",
            "conditional on identified original-claim outcomes",
            "one surviving held-out issuer in score period",
            "thin calendar support makes block intervals descriptive",
            "later original-cohort prices and current 503-stock deployment unqualified",
        ],
    }
    save_json(run / "model_card.json", card)
    lines = [
        "# Company response v3.1 - completed historical comparison",
        "",
        f"Validation selects **{selected}**. The corrected campaign completed **30 neural parents, 60,000 forecaster updates and 66,000 packet-optimizer updates**. All 117 primary score files share the same per-horizon support. These are inspected historical development results, not untouched confirmation or current deployment.",
        "",
        "[Module-by-module status, stopped work and remaining qualification](STATUS.md). The independent audit and 219 regression checks passed; the scientific findings include explicit negative results.",
        "",
        "| Forecaster | Parents | Validation F | Score F | Joint F |",
        "|---|---:|---:|---:|---:|",
    ]
    for a in order:
        row = models[a]
        lines.append(
            f"| {a}{' (selected)' if a == selected else ''} | {row['parents']} | {row['validation_F']:.6f} | {row['score_F']:.6f} | {row['joint_F']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Lower F is better. Neural rows average the five paired seeds. Selection uses 2016 H1; later scores do not change it. D/K/FIXED/EMA/MULTI receive the full matched histories. Ridge/PCA use own-price and filing summaries; characteristic interactions are observed-factor controls, not a latent-factor IPCA replication.",
            "",
            "![Historical scores and coverage](score_and_coverage.png)",
            "",
            "## Point, direction and risk",
            "",
            "| Sessions | Median MAE (%) | No-change MAE (%) | Sign Brier | Fit-base Brier | Raw 80% coverage |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for h in (1, 5, 20):
        q = models[selected]["horizons"][str(h)]
        lines.append(
            f"| {h} | {100 * q['median_absolute_error']:.3f} | {100 * q['no_change_absolute_error']:.3f} | {q['sign_brier']:.6f} | {q['sign_base_brier']:.6f} | {100 * q['cover80']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "Raw samples/scores remain separate from the H2-2016 display-only interval overlay. A fitted sign probability is not evidence of trading skill.",
            "",
            "The H2-only display overlay gives 80.38%, 79.32% and 77.22% coverage at 1/5/20 sessions. It leaves raw scores unchanged. The selected model's point MAE and sign Brier do not beat their no-change/base-rate references.",
            "",
            "**Stress limitation:** the 2018 scoring slice has only 38 dates. EWMA raw coverage is 71.82%, 69.75% and 69.07%; the display overlay narrows coverage to 68.09%, 65.45% and 65.21%. Aggregate coverage therefore does not qualify stress robustness. Every neural arm also remains below 70% at 20 sessions in this slice. No present deployment or calibrated-stress claim follows.",
            "",
            "## Learned-target comparison",
            "",
            "| EMA minus control | Relative F improvement | 60-session paired difference interval |",
            "|---|---:|---|",
        ]
    )
    for row in jepa_checks:
        lo, hi = row["paired_60"]["interval"]
        lines.append(
            f"| {row['comparator']} | {100 * row['relative_improvement']:.2f}% | [{lo:.6f}, {hi:.6f}] |"
        )
    lines.extend(
        [
            "",
            "Adding the qualified filing fields improves K over K_PRICE_ONLY by about 0.90% on this inspected comparison. This small component result does not grant a JEPA effect or independent confirmation.",
        ]
    )
    lines.extend(
        [
            "",
            "Seeds are averaged before 10,000 contiguous date-block resamples; 20/120-session sensitivities are saved. Blocks never cross missing calendar dates. The available independent calendar support is thin and the dates inspected: these intervals are descriptive. No formal JEPA forecast promotion follows this development comparison alone.",
            "",
            "## Actual-model change falsification",
            "",
            "| Readout | Volatility-only alerts | Planted-change detections | Initial gate |",
            "|---|---:|---:|---|",
        ]
    )
    for a, f in falsifiers.items():
        v = f["worlds"]["market_volatility"]
        s = f["worlds"]["issuer_slope"]
        lines.append(
            f"| {a} | {v['alerts']}/{v['eligible']} | {s['alerts']}/{s['eligible']} | {'passed' if f['specific_gate_passed'] else 'failed'} |"
        )
    lines.extend(
        [
            "",
            "![Fresh constructed change checks](change_falsifier.png)",
            "",
            "These tests use the actual frozen conditional response readout, overlapping 252/126-session histories, heavy tails, autoregressive volatility, common/scale/sector shifts, missingness and weak-excitation abstention. Five consecutive anchors and separately calibrated 3-of-5 episode thresholds do not establish long-run financial false-episode rates. A quiet detector with inadequate planted-change sensitivity does not establish company-change skill. No blinded economic adjudication was performed.",
            "",
            "## Conditional, dependence and scenario controls",
            "",
            "The frozen-model conditional diagnostic supplies actual future factors offline. Its daily score is a different estimand from the issued 1/5/20-session aggregate.",
            "",
            "| Model | Conditional daily score | Joint original | Joint shuffled | Co-loss Brier original | Co-loss Brier shuffled |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for group in ("EWMA", "FIXED_FACTOR", "K", "FIXED", "MULTI", "EMA"):
        s = supplementary["conditional_and_dependence"][group]
        lines.append(
            f"| {group} | {s['conditional_daily_normalized_crps']:.6f} | {s['joint_original']:.6f} | {s['joint_shuffled']:.6f} | {s['co_loss_original']:.6f} | {s['co_loss_shuffled']:.6f} |"
        )
    lines.extend(
        [
            "",
            "The simple fixed-factor conditional model remains stronger than the neural models. Joint dependence helps basket/spread CRPS, while the marginal-preserving shuffle has better co-loss Brier in this comparison. These outcomes do not grant a universal dependence advantage.",
            "",
            "| Model / alternative market law | Validation F | Score F |",
            "|---|---:|---:|",
        ]
    )
    for group in ("K", "EMA"):
        for mode, s in supplementary["scenario_controls"][group].items():
            lines.append(
                f"| {group} / {mode} | {s['validation_F']:.6f} | {s['score_F']:.6f} |"
            )
    lines.extend(
        [
            "",
            "These frozen-model scenario controls retain the original model selection. Volatility scaling helps modestly; EMA remains worse than K with the same alternative law.",
            "",
            "Doubling scenario draws from 256 to 512 changes the selected EWMA score by about 0.000194, K seed 61111 by 0.000068 and EMA seed 61111 by 0.000003. The matched first-seed JEPA-versus-K ordering is unchanged; this sensitivity does not replace the five-seed primary result.",
        ]
    )
    lines.extend(
        [
            "",
            "## Source repair and evidence boundaries",
            "",
            "Free direct SEC queries succeeded for all 32 original CIKs. The historical prefix contains 14,615 records filed by March 27, 2018; record bytes are filtered before numeric decoding. Three source tests cover reserved/later exclusion, USD units and revenue-concept comparability. Cash/assets coverage rose from approximately 55% to 88%; revenue growth from 43% to 79%. Both long-term debt components and matching ratio periods are required. Missing values remain masked.",
            "",
            "The first partial filing-cache campaign was stopped and preserved with 21 completed parents and two partial checkpoints. Its incomplete enriched comparison is not pooled into this corrected run. The previous 42 financial models and their negative findings remain intact. All corrected price/market/prior/outcome arrays equal the original qualified early cohort; only filing construction/provenance changed. Final-vintage records, assumed 18:00 New York plus one-session availability, original-claim action exclusions, survivor-independent cohort selection and source missingness remain explicit. The later-price gate and current 503-stock inference are uncompleted.",
            "",
            "## Replay the selected forecaster or a trained neural comparator",
            "",
            "From the canonical project root:",
            "",
            "```sh",
            "PYTHONPATH=code/modeling .venv/bin/python -B code/research/predict_company_response_v3_1.py --case ordinary --symbol WFC --verify-replay",
            "PYTHONPATH=code/modeling .venv/bin/python -B code/research/predict_company_response_v3_1.py --run artifacts/research/company_response_v3_1_2026-11-13_v1/neural_examples/EMA --case release --symbol V --verify-replay",
            "```",
            "",
            "Single-company and all-company views return exactly the same stored rows. Full samples replay from input-only bundles without CompanyData, actual outcomes or optimization. WFC January 3, 2017 and Visa February 3, 2017 were fixed before corrected-model scores. Both leads share targets; matured outcomes are attached separately. Descriptive response movements remain separate from calibrated structural/economic claims.",
            "",
            f"Final verification: {audit['score_replays']} exact score replays, {len(audit['input_only_panel_replays'])} full input-only panel replays and {audit['independent_simple_endpoints']} independent endpoint calculations. See the run's `verification.json`, `model_card.json`, contracts, source snapshots, score hashes, calibration, stratification and conditional/dependence diagnostics. Dashboard work remains deferred.",
        ]
    )
    (out / "README.md").write_text("\n".join(lines) + "\n")
    save_json(
        run / "report_decisions.json",
        {
            "selected": selected,
            "jepa_comparisons": jepa_checks,
            "structural_gate": card["structural_falsifier_passes"],
            "source_and_computation_audit": "passed",
            "formal_forecast_or_economic_promotion": False,
        },
    )
    # The root-reviewed package is sealed separately after producer logs exit.
    print(
        json.dumps(
            {
                "selected": selected,
                "full_parents": 30,
                "requires_final_seal": True,
                "report": str(out / "README.md"),
            }
        )
    )


if __name__ == "__main__":
    main()
