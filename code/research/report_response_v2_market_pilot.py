"""Package verified shared-market evidence; no fitting or outcome-based selection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    project, run = args.project.resolve(), args.run.resolve()
    sys.path.insert(0, str(run / "source_snapshot/code/modeling"))
    import pandas as pd
    from worldline_models.response_v2.artifacts import write_json

    card, audit = read(run / "scorecard.json"), read(run / "verification.json")
    selection, paired = (
        read(run / "selection.json"),
        read(run / "paired_comparisons.json"),
    )
    assert audit["status"] == "passed" and selection["selected"] == "EWMA_HISTORY"
    protocol = read(run / "lag1/protocol.json")
    arms = [
        "NO_CHANGE",
        "EWMA_HISTORY",
        "RIDGE",
        "FACTOR",
        "DISCOUNTED_FACTOR",
        "D0",
        "A0",
        "A1",
        "A3",
    ]
    labels = {
        "NO_CHANGE": "Point no-change",
        "EWMA_HISTORY": "Historical/EWMA (selected)",
        "RIDGE": "Pooled Ridge",
        "FACTOR": "Fixed factor exposures",
        "DISCOUNTED_FACTOR": "Rolling exposures",
        "D0": "D0 direct",
        "A0": "A0 scenario response",
        "A1": "A1 fixed response target",
        "A3": "A3 EMA/JEPA response target",
    }
    additional = {"main_lag": 1, "selected": selection["selected"], "arms": {}}
    reference = read(run / "lag1/inputs/metric_reference.json")
    for arm in arms:
        frame = pd.read_parquet(run / f"lag1/comparison/{arm}_matched_scores.parquet")
        allowed = frame.loc[
            frame.stage.eq("score")
            & frame.supported
            & frame.lead.eq(0)
            & frame.issuer_fold.eq("fit")
        ]
        unique = allowed.groupby(["origin", "horizon", "security_id"]).agg(
            positive_outcome=("positive_outcome", "first"),
            median_mae=("median_mae", "mean"),
            no_change_mae=("no_change_mae", "first"),
        )
        direction = {}
        for horizon in (1, 5, 20):
            g = unique.reset_index().loc[lambda x: x.horizon.eq(horizon)].copy()
            predicted = reference["sign_base_rate"][[1, 5, 20].index(horizon)] > 0.5
            g["base_correct"] = g.positive_outcome.eq(predicted)
            direction[str(horizon)] = {
                "unique_asset_outcomes": len(g),
                "base_sign_accuracy": float(
                    g.groupby("origin").base_correct.mean().mean()
                ),
            }
        joint = pd.read_parquet(run / f"lag1/comparison/{arm}_matched_joint.parquet")
        j = joint.loc[
            joint.stage.eq("score")
            & joint.supported
            & joint.lead.eq(0)
            & joint.query_split.eq("validation")
        ]
        J = float(
            j.groupby(["origin", "horizon", "query_id"])
            .normalized_crps.mean()
            .groupby(["origin", "horizon"])
            .mean()
            .groupby("horizon")
            .mean()
            .mean()
        )
        additional["arms"][arm] = {
            "validation_query_J": J,
            "direction_control": direction,
        }
    overlay = pd.read_parquet(run / "lag1/display_score.parquet")
    overlay = overlay.loc[
        overlay.supported & overlay.lead.eq(0) & overlay.issuer_fold.eq("fit")
    ]
    columns = [
        "coverage_80",
        "display_coverage_80",
        "sign_brier",
        "display_sign_brier",
        "base_sign_brier",
    ]
    additional["selected_display"] = {
        str(h): {k: float(v) for k, v in row.items()}
        for h, row in overlay.groupby(["origin", "horizon"])[columns]
        .mean()
        .groupby("horizon")
        .mean()
        .to_dict("index")
        .items()
    }
    write_json(run / "additional_metrics.json", additional, immutable=True)
    lines = [
        "# Shared-market financial comparison — completed 2026-11-12",
        "",
        "The prespecified 2016-H1 selection chooses **historical/EWMA**. All 24 neural fits completed (48,000 updates). "
        "The scenario-response model and EMA/JEPA objective do not clear the promotion gate. Retain the simpler forecaster and close this campaign; "
        "a new representation or architecture needs a separate concrete hypothesis. This is a retrospective early-period result, not a validated current trading system.",
        "",
        "## Matched forecast comparison",
        "",
        "Lower is better. F is fit-issuer normalized marginal CRPS, assets → dates → horizons; J is the corresponding score on the predeclared validation baskets/spreads. "
        "Neural entries average five fixed training seeds before comparison. Selection uses 2016 H1 only; the 2017–March 2018 score period cannot change the winner.",
        "",
        "| Forecaster | Selection F | Score F | Joint score J |",
        "|---|---:|---:|---:|",
    ]
    for arm in arms:
        a = card["1"]["arms"][arm]
        lines.append(
            f"| {labels[arm]} | {a['select']['primary_F']:.6f} | {a['score']['primary_F']:.6f} | {additional['arms'][arm]['validation_query_J']:.6f} |"
        )
    lines += [
        "",
        "Fixed factor exposures have the lowest later-period F among these models, but historical/EWMA won the frozen validation rule. "
        "Do not replace that selection using the score period. No matched no-market neural ablation was run here, so this comparison alone cannot isolate the value of adding market inputs relative to the earlier stock-only study.",
        "",
        "## Direction, point error and intervals",
        "",
        "Selected historical/EWMA, same 264 supported dates and 7,057 distinct fit-issuer outcomes per horizon. MAE is in percentage points of capital return. "
        "The fit-only sign-base-rate control predicts positive at all three horizons; accuracy alone is misleading in this rising-market period.",
        "",
        "| Sessions | Median MAE | No-change MAE | Sign accuracy | Fit-base accuracy | Raw sign Brier | Fit-base Brier | Raw 80% coverage | Display 80% coverage |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in card["1"]["arms"]["EWMA_HISTORY"]["score"]["groups"]:
        if g["lead"] or g["issuer_fold"] != "fit":
            continue
        h = str(g["horizon"])
        b = additional["arms"]["EWMA_HISTORY"]["direction_control"][h]
        display = additional["selected_display"][h]
        lines.append(
            f"| {h} | {100 * g['median_mae']:.3f} | {100 * g['no_change_mae']:.3f} | {100 * g['sign_accuracy']:.2f}% | {100 * b['base_sign_accuracy']:.2f}% | {g['sign_brier']:.6f} | {g['base_sign_brier']:.6f} | {100 * g['coverage_80']:.2f}% | {100 * display['display_coverage_80']:.2f}% |"
        )
    lines += [
        "",
        "There is no raw directional win over the fitted base-rate control. The selected model's 20-session MAE is slightly lower than no-change, "
        "while shorter-horizon MAE is slightly higher. Its raw 20-session 80% interval covers only 68.38%; the H2-2016-only display overlay raises that to 69.17%. "
        "This fails the prescribed coverage requirement, so delivery is historical research replay. The overlay's 20-session sign Brier is 0.243961 versus base 0.246037; "
        "that empirical calibration result has no separate directional-confidence claim. It does not change raw scenarios or CRPS.",
        "",
        "The neural models are more underdispersed: A3's raw 80% coverage is 69.19%, 64.39% and 51.63% at 1/5/20 sessions. "
        "Its median MAE is worse than no-change at each horizon. Fixed factor exposures remain within five percentage points of nominal 80% coverage at all three horizons, "
        "but were not the validation-selected delivery.",
        "",
        "## Paired uncertainty and the JEPA verdict",
        "",
        "10,000 circular calendar-block resamples, 60-session primary blocks; seeds averaged before resampling. Unsupported calendar gaps remain explicit. "
        "The 20/120-session sensitivities and horizon-specific comparisons are in `paired_comparisons.json`. These are exploratory intervals from one retrospective panel, without multiplicity adjustment.",
        "",
        "| First minus second | Marginal F difference | 95% block interval | Joint J difference | 95% block interval |",
        "|---|---:|---|---:|---|",
    ]
    for key in [
        "A0_minus_D0",
        "A1_minus_A0",
        "A3_minus_A0",
        "A3_minus_A1",
        "A3_minus_D0",
        "EWMA_HISTORY_minus_D0",
        "EWMA_HISTORY_minus_DISCOUNTED_FACTOR",
    ]:
        values = [
            v
            for v in paired["1"][key]
            if v.get("block") == 60 and v.get("horizon") is None
        ]
        a = next(v for v in values if v["query_set"] == "fit_issuer_marginals")
        b = next(v for v in values if v["query_set"] == "validation_joint")

        def fmt(value):
            return f"[{value[0]:.6f}, {value[1]:.6f}]"

        lines.append(
            f"| {key.replace('_minus_', ' − ')} | {a['difference_first_minus_second']:.6f} | {fmt(a['interval_95'])} | {b['difference_first_minus_second']:.6f} | {fmt(b['interval_95'])} |"
        )
    lines += [
        "",
        "A3 improves joint scores over A0, and some short-horizon marginal intervals exclude zero. Preserve those findings. "
        "Its overall marginal gain over D0 is only 0.76%, the interval crosses zero, A1 matches it, and simpler controls remain substantially stronger. "
        "There is no JEPA-specific forecasting promotion, so no extra head-repair campaign is warranted for this result. The earlier failed exposure-invariance/identity-change claim remains closed.",
        "",
        "## Population, timing and target support",
        "",
        "The same 32 hash-selected 2013 formation securities remain in the ledger; 30 fit issuers, two held out. Only MTB survives into the held-out score period; "
        "original MEG ended earlier. Fit through 2015; select January–June 2016; calibrate July–December 2016; score January 2017–March 27, 2018. "
        "All main arms assume bars/actions become usable at 18:00 New York one trading session later. This is a final-vintage timing assumption, not historical publication proof. "
        "At lead zero the issue-session target-start price is therefore unobserved; receipts omit an equivalent-capital price.",
        "",
        "The common target is a complete original-share capital path through 21 future sessions, with terminal returns at 1/5/20 and actual source-arrival maturity. "
        "Ordinary dividends are excluded. The WIKI November 8, 2017 gap, unqualified child/successor marks, exits and special-cash ambiguities retain explicit masks. "
        "This stricter support differs from the previous stock-only endpoint pilot; their F scores cannot establish a causal or matched market-input gain. "
        "There are 310 candidate score dates, 264 supported dates, 21,171 distinct fit-issuer asset/horizon outcomes and 792 held-out outcomes at primary lead zero. "
        "No comparison loses additional cases to arm-specific support intersection.",
        "",
        "The fixed 30-fit-name all-leg basket is unsupported throughout the score period because original securities exited. Three of four predeclared three-name validation baskets "
        "are supported on 264 dates. Five of eight validation spreads are supported (four on 264 dates, one on 240). No missing leg is dropped or reweighted. "
        "See `joint_support.json` for every declared query. There is no full-cohort basket performance claim.",
        "",
        "## Source qualification",
        "",
        "Existing locally retained SPY/TLT/HYG/LQD cache: 1,236 sessions per ETF, 4,944 admitted rows, zero missing closes. Independent saved raw 2018 quotes cover 59 dates per ETF; "
        "close differences are below $0.0001. Several open/high/low fields disagree, so only ETF closes enter. All volume and VIX fields remain masked. "
        "The factor coordinates are SPY, TLT, and HYG-minus-LQD capital returns; they are market proxies, not exogenous policy shocks. "
        "No ETF splits are reported in this prefix; this is cached metadata, not a complete independent corporate-action archive. "
        "The raw-stock identity/action ledger and original publisher/source hashes are reverified. `lag1/data_gate.json` contains hashes, comparison discrepancies, identities and limitations. "
        "Private retrospective local-cache use only; no new Yahoo collection or public raw-data redistribution is authorized. No 2021 numerical records enter.",
        "",
        "## Same-session timing sensitivity",
        "",
        "One seed (61111), four separately fitted arms, same scoring rules; this does not replace the five-seed delayed-feed main study.",
        "",
        "| Arm | Selection F | Score F |",
        "|---|---:|---:|",
    ]
    for arm in ["RIDGE", "EWMA_HISTORY", "FACTOR", "D0", "A0", "A1", "A3"]:
        a = card["0"]["arms"][arm]
        lines.append(
            f"| {arm} | {a['select']['primary_F']:.6f} | {a['score']['primary_F']:.6f} |"
        )
    lines += [
        "",
        "RIDGE wins that sensitivity's validation rule. A3 is below D0 on later scores, but remains well above the simpler baselines. No favorable seed was selected after scoring.",
        "",
        "## Verification and replay",
        "",
        f"Audit passed: {len(audit['checkpoints'])} checkpoint hashes, {len(audit['score_files'])} raw marginal/joint tables and {audit['score_rows_checked']:,} rows; "
        f"{audit['replayed_forecasts']} exact historical panel replays and {audit['replayed_supported_summaries']:,} supported summaries. "
        "DTV/PCP terminal accounting and the archive gap pass. Unadmitted values/missingness leave D0/A0/A3 forecasts unchanged at both timing conventions. "
        "Independent cross-company scenario permutation preserves single-stock marginals and changes 45 supported joint scores at each timing convention: the scenario IDs carry joint dependence. "
        "This is a computation diagnostic, not evidence of a trading edge. The selected 32-name scenario panel and three WFC receipts replay exactly. "
        "169 modeling and 24 backend tests pass (193 total); Ruff passes. The historical and new evidence are preserved separately.",
        "",
        "From the canonical project root:",
        "",
        "```sh",
        ".venv/bin/python code/research/replay_response_v2_market_pilot.py --run artifacts/research/response_v2/market_response_2026-11-12_v1 --symbol WFC --asof 2017-01-03",
        "```",
        "",
        "Add `--arm A3` for the saved neural response model, or `--lead 1` for the paired earlier issue. "
        "The serving command loads the frozen model computation and an input archive sliced at the requested as-of session, with history access masked at the actual issue cutoff. With lead one, issuance precedes that as-of target-start session. No labels or optimizer are loaded. "
        "Its scenario IDs are shared across company requests. These are historical receipts, not forecasts issued in 2017.",
        "",
        "The frozen 95-member training archive has SHA-256 `0d2b0efc9b97db504fd3833951984f0bba0789222551599095b8f16a1030bbc7`; "
        "model code hash `e20698c611e05b22feaf447d9ce884b96c2cd1e9ac163d7e1fc4edb6836d7656`. "
        "Postprocessing hoists two invariant calendar bounds out of repeated full-table scans; three exact equivalence checks pass, and the RNG, resampling and estimand are unchanged. "
        "`postprocessing_contract.json` pins that separate reporting change. Models were not retrained or edited after scoring. "
        "A separate 25-update D0 timing diagnostic remains under `market_response_preflight_2026-11-12`.",
        "",
        "## Completion boundary",
        "",
        "This finishes the authorized shared-market comparison and supplies trained model checkpoints, a selected historical forecaster, exact replay, calibrated-display diagnostics and a reproducible research report. "
        "Across the two November real-data campaigns there are 42 completed neural checkpoints and 84,000 updates, plus the separate 25-update diagnostic. "
        "The earlier 24 constructed checkpoints and negative mechanism results remain separate. The original later-period historical-data gate, independent economic-change validation, "
        "present-data deployment and executable trading backtests remain uncompleted. The stock-history-only JEPA branch is closed. Dashboard work remains deferred. "
        "The newly requested literature review is a separate hypothesis review; it does not alter this frozen result or start a replacement training campaign.",
        "",
    ]
    report = "\n".join(lines)
    (run / "REPORT.md").write_text(report)
    documentation = project / "docs/research_examples/2026-11-12/shared_market_response"
    documentation.mkdir(parents=True, exist_ok=True)
    (documentation / "README.md").write_text(
        report.replace(
            "## Direction, point error and intervals",
            "![Forecast scores and interval coverage](score_and_coverage.png)\n\n"
            "## Direction, point error and intervals",
        ).replace(
            "`paired_comparisons.json`",
            "[paired comparisons](../../../../artifacts/research/response_v2/market_response_2026-11-12_v1/paired_comparisons.json)",
        )
    )
    model_card = {
        "status": "verified_historical_replay_only",
        "selected": "EWMA_HISTORY",
        "scope": protocol["scope"],
        "fit_through": protocol["fit_through"],
        "selection": protocol["select"],
        "calibration": protocol["calibrate"],
        "score": protocol["score"],
        "source_lag": 1,
        "horizons": [1, 5, 20],
        "scenario_shape": [512, 32, 20],
        "trained_neural_checkpoints": 24,
        "optimizer_updates": 48000,
        "registered_trainable_parameters_per_neural_arm": 238727,
        "marginal_F": card["1"]["arms"]["EWMA_HISTORY"]["score"]["primary_F"],
        "joint_J": additional["arms"]["EWMA_HISTORY"]["validation_query_J"],
        "selected_by": "2016 H1 only; no score-period reselection",
        "architecture_promoted": False,
        "jepa_specific_gain_established": False,
        "point_or_directional_trading_edge_established": False,
        "raw_interval_gate_passed": False,
        "full_later_period_gate_passed": False,
        "economic_identity_change_established": False,
        "data_evidence": "retrospective final vintage with assumed publication lag",
        "rights": "existing local cache/private research; no redistribution or cloud authorization inferred",
        "source_archive_sha256": audit["source_archive_sha256"],
        "model_code_hash": audit["source_code_hash"],
        "audit_status": audit["status"],
        "tests": {"modeling": 169, "backend": 24},
        "limitations": [
            "early-period development observations",
            "only one surviving heldout issuer",
            "complete-path-dependent exclusions",
            "all-leg full-cohort basket unavailable",
            "unverified historical publication times",
            "calibrated displays do not repair raw joint law",
            "no no-market neural ablation or untouched prospective replication",
        ],
    }
    write_json(run / "model_card.json", model_card, immutable=True)
    # Scientific figure: aggregate evidence only, independent of any dashboard.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen = ["EWMA_HISTORY", "FACTOR", "DISCOUNTED_FACTOR", "D0", "A0", "A1", "A3"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), layout="constrained")
    short = [
        "EWMA",
        "Fixed factor",
        "Rolling factor",
        "Direct",
        "Response",
        "Fixed target",
        "JEPA",
    ]
    colors = [
        "#176b67",
        "#408b75",
        "#7da58d",
        "#5f70aa",
        "#8a82b4",
        "#b09bbe",
        "#c3817a",
    ]
    values = [card["1"]["arms"][a]["score"]["primary_F"] for a in chosen]
    axes[0].barh(short[::-1], values[::-1], color=colors[::-1])
    axes[0].set_xlim(0, 0.9)
    axes[0].set_xlabel("Normalized forecast CRPS (lower is better)")
    axes[0].set_title("Shared-market comparison")
    for y, v in enumerate(values[::-1]):
        axes[0].text(v + 0.006, y, f"{v:.3f}", va="center", fontsize=9)
    for a, c, label in zip(
        ["EWMA_HISTORY", "FACTOR", "A3"],
        [colors[0], colors[1], colors[-1]],
        ["Selected EWMA", "Fixed factor", "JEPA"],
    ):
        g = [
            r
            for r in card["1"]["arms"][a]["score"]["groups"]
            if r["lead"] == 0 and r["issuer_fold"] == "fit"
        ]
        axes[1].plot(
            [r["horizon"] for r in g],
            [100 * r["coverage_80"] for r in g],
            "o-",
            color=c,
            label=label,
        )
    axes[1].axhline(
        80, color="#555555", linestyle="--", linewidth=1, label="Nominal 80%"
    )
    axes[1].set_xticks([1, 5, 20])
    axes[1].set_ylim(45, 90)
    axes[1].set_xlabel("Trading sessions ahead")
    axes[1].set_ylabel("Raw interval coverage (%)")
    axes[1].set_title("Long-horizon coverage fails")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(alpha=0.15)
    fig.suptitle(
        "2017–March 2018 · one-session input lag · five neural seeds", fontsize=12
    )
    fig.savefig(documentation / "score_and_coverage.png", dpi=180)
    fig.savefig(documentation / "score_and_coverage.svg")
    plt.close(fig)
    print(
        json.dumps(
            {
                "report": str(documentation / "README.md"),
                "model_card": str(run / "model_card.json"),
                "figure": str(documentation / "score_and_coverage.png"),
            }
        )
    )


if __name__ == "__main__":
    main()
