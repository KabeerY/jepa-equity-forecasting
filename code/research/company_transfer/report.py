"""Generate the final research readout from immutable scored predictions."""

from __future__ import annotations

import csv

from .common import PROJECT, RUN, read, save

DOC = PROJECT / "docs/research_examples/2026-11-16/company_transfer"


def interval(row):
    low, high = row["interval_percent"]
    return f"{row['relative_gain_percent']:+.2f}% [{low:+.2f}%, {high:+.2f}%]"


def write_scorecards(result):
    DOC.mkdir(parents=True, exist_ok=True)
    with (DOC / "scorecard.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["label_fraction", "issuer_role", "procedure", "FCF_MAE_assets_fraction", "FCF_MSE", "OCF_MAE_assets_fraction", "capex_MAE_assets_fraction"])
        for fraction, roles in result["tables"].items():
            for role, methods in roles.items():
                for method, values in methods.items():
                    writer.writerow([fraction, role, method, *[values[k] for k in ("fcf_mae", "fcf_mse", "ocf_mae", "capex_mae")]])
    lines = ["# Complete transfer scorecard", "", "FCF MAE is shown in percentage points of reporting-date assets; lower is better. Values average three seed procedures. The deterministic full-label classical controls have identical repetitions. `fine` updates the encoder; `frozen` fits an equal ridge readout to a fixed state and the same past business ledger. Three-seed/two-calendar-quarter uncertainty for the primary comparisons is in the main report and machine-readable results.", ""]
    for fraction, roles in result["tables"].items():
        for role, methods in roles.items():
            lines += [f"## {int(100 * float(fraction))}% labels — {role}", "", "| Procedure | FCF MAE (assets pp) | OCF MAE (assets pp) | Capex MAE (assets pp) |", "| --- | ---: | ---: | ---: |"]
            for method, values in methods.items():
                lines.append(f"| {method} | {100 * values['fcf_mae']:.6f} | {100 * values['ocf_mae']:.6f} | {100 * values['capex_mae']:.6f} |")
            lines.append("")
    (DOC / "SCORECARD.md").write_text("\n".join(lines) + "\n")


def figure(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for ax, group, title in zip(axes, ("primary_comparisons", "frozen_state_comparisons"), ("After equal encoder fine-tuning", "With the encoder frozen"), strict=True):
        for i, control in enumerate(("RANDOM", "SUP", "MASK")):
            value = result[group]["JEPA_vs_" + control]
            point = value["relative_gain_percent"]
            lo, hi = value["interval_percent"]
            ax.errorbar(point, i, xerr=[[point - lo], [hi - point]], fmt="o", color="#176b87", capsize=4)
        ax.axvline(0, color="#666666", linestyle="--", linewidth=1)
        ax.set_yticks([0, 1, 2], ["vs random initialization", "vs supervised pretraining", "vs masked reconstruction"])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("JEPA reduction in FCF MAE (%)\npositive values favor JEPA")
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Cash-generation transfer: full labels, fit issuers\nPaired seed/calendar intervals (98.33%); already-used development panel", fontsize=11)
    fig.tight_layout()
    fig.savefig(DOC / "transfer_comparisons.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    result, audit = read(RUN / "results.json"), read(RUN / "audit.json")
    replay, final = read(RUN / "replay_verification.json"), read(RUN / "final_checks.json")
    distinct_replay_inputs = len({(x["issuer"], x["issue"]) for x in replay["results"]})
    write_scorecards(result)
    figure(result)
    table = result["tables"]["1.0"]["fit"]
    table_lines = ["| Procedure | FCF MAE, percentage points of assets |", "| --- | ---: |"]
    for key in ("RANDOM_fine", "SUP_fine", "MASK_fine", "JEPA_fine", "RANDOM_frozen", "SUP_frozen", "MASK_frozen", "JEPA_frozen", "RAW_RIDGE", "RAW_TREE", "SEASONAL", "PREVIOUS"):
        table_lines.append(f"| {key} | {100 * table[key]['fcf_mae']:.5f} |")
    comparisons = ["| Full-label comparison | Fine-tuned reduction | Frozen-state reduction |", "| --- | ---: | ---: |"]
    for control in ("RANDOM", "SUP", "MASK"):
        key = "JEPA_vs_" + control
        comparisons.append(f"| JEPA vs {control} | {interval(result['primary_comparisons'][key])} | {interval(result['frozen_state_comparisons'][key])} |")
    scarcity = ["| Label fraction | Random init, fine | SUP, fine | MASK, fine | JEPA, fine | Raw tree |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for fraction in ("0.25", "0.5", "1.0"):
        row = result["tables"][fraction]["fit"]
        scarcity.append(f"| {round(100 * float(fraction))}% | " + " | ".join(f"{100 * row[key]['fcf_mae']:.5f}" for key in ("RANDOM_fine", "SUP_fine", "MASK_fine", "JEPA_fine", "RAW_TREE")) + " |")
    report = f"""# Company-outcome transfer — completed 16 November 2026

**Result: the tested temporal JEPA pretraining recipe has not demonstrated useful transfer to next-reported-quarter cash generation.** All nine pretraining trajectories and 36 downstream fine-tuning trajectories finished. The primary criterion failed. Preserve the models and close this candidate at the declared boundary; no larger run, teacher repair, identity alert or serving change follows automatically.

The design uses the corrected student-study findings and archived implementations. The old frozen-function auxiliary result stays closed. This experiment tests a separate pretraining-to-transfer hypothesis. It is not a new architecture merely because it applies established shared-encoder temporal prediction to stocks.

## What was actually tested

The downstream object is the next reported fiscal quarter's **(operating cash flow minus capex) / reporting-date assets**. It is a forecast/nowcast of a later publication: part of the quarter has usually elapsed at issuance. It is different from the previous daily market-response loss. It is neither an investor return nor a ground-truth identity change.

Independent dated business-change adjudication is absent from the cache. Quarterly cash generation was chosen because the existing admitted filing records can measure it with source accessions and compatible periods. This is narrower than the original identity-migration question; failure or success here does not settle that question.

Every method uses the same 126-session historical inputs, 12 stock / eight market / eight filing fields and masks/ages, plus the same past-only business ledger at downstream fitting. The ledger includes up to four recent qualified quarterly flow pairs, possibly nonconsecutive, their masks/ages and a seasonal baseline. No company IDs, future filing values or future market values enter serving.

Four starts: **RANDOM**, **SUP** on all 30 declared observed pretraining outcomes, **MASK** with whole-lineage reconstruction, and **JEPA** predicting disjoint 20/60/120-session future representations. The latter uses one shared encoder, gradients through both branches, horizon conditioning and SIGReg on both states and the prediction. There is **no EMA or fitted response-function teacher**.

The future JEPA view contains within-window daily price/activity/market observations and causally recomputed short indicators. It masks all future filing values, including new publications, and long-window loadings. SUP receives eligible future filing/quarter-flow labels. That is the deliberately strong supervised control. This is cross-observation transfer from market-view prediction to a business outcome, **not** a complete multimodal JEPA comparison. The downstream predictor is freshly initialized for every method; the pretrained JEPA predictor is discarded. These declared view and checkpoint-selection choices limit generalization of the negative finding.

The mechanism draws on [HEPA](https://arxiv.org/html/2605.11130v1) and [LeJEPA](https://arxiv.org/html/2511.08544v1), checked 15 November. Our fixed finite horizons, existing financial encoder, regularization placement and accounting readout differ from those complete published recipes. Their reported nonfinancial gains are not financial evidence.

## Support, clocks and budgets

* Source: 503 securities / 500 issuers, current-constituent-conditioned and modern-vintage.
* Pretraining: 2010–2014; **44,259 fit histories / 229 issuers / 202 issue dates**, plus 16,590 issuer-validation histories / 84 issuers. The normalizer uses only pretraining fit issuers/years. Common `i+121` maturity, no 2021 data and no future values in historical views.
* Downstream fit: 2015–2018, **1,541 cases / 136 fit issuers**. Selection: 2019, 432 fit-role cases / 149 issuers. Calibration diagnostics: 2020.
* Later development: 2023–August 2026 matured reports; **2,146 primary cases / 170 fit-role issuers / 14 issue quarters**, plus **790 issuer-held-out cases / 62 issuers**. Fit-role issuers need not all have downstream fit labels. The complete support is in [qualification.json](../../../../artifacts/research/company_transfer_2026-11-15_v1/qualification.json).
* Shared encoder: **356,480 parameters**, state width 128, two Transformer layers. Each downstream model has 375,682 parameters. Decoder/predictor heads differ by objective; equal update/example budgets are not equal FLOPs. Disposable profiles were SUP 12.5 ms, MASK 14.0 ms and JEPA 24.1 ms per update.
* Three paired seeds. All trained pretraining arms received **eight passes / 5,536 updates per parent**. A fixed observed-financial ridge probe on pretraining issuer-validation selected checkpoints; it did not score downstream cash-flow labels. Every downstream arm received **80 epochs** at its matched label fraction. Neither finite extension rule fired. Selected checkpoints often precede the last epoch; this is not evidence that every possible larger model or pretext objective is exhausted.
* **49,824 pretraining + 42,560 downstream = {audit['total_neural_parent_optimizer_updates']:,} parent optimizer updates.** An additional 123 disposable preflight/resume/profile updates are separate. There were zero fitted-function-teacher updates. Fifty-four tree candidate estimators, each with 200 boosting iterations, are counted separately from neural optimization. Frozen ridge fits use closed-form solves.
* Campaign elapsed {final['campaign_wall_seconds_including_pause']:.2f} seconds, including {final['user_pause_seconds']:.2f} seconds spent in an explicit pause; approximately {final['campaign_wall_seconds_excluding_explicit_pause'] / 60:.2f} active minutes. Maximum two CPU workers, no paid data/compute, GPU, outreach, agents or dashboard work.

The [pre-score protocol](../../../proposals/2026-11-15-company-transfer/PROTOCOL.md) and [training contract](../../../../artifacts/research/company_transfer_2026-11-15_v1/training_contract.json) were frozen before parent fitting and later scoring. Fitting/evaluation source files have not changed since that freeze. Post-fit files generate reports, perform added integrity checks and seal the result; they do not update weights or replace the evaluation policy.

The checkpoint probe's 20 outputs comprise five capital-return labels, three realized-risk labels, three activity labels and nine finite-window loading estimates. Those loadings are noisy measurement proxies, not true company sensitivities. The proxy choice is another declared limitation of this transfer recipe; no cash-flow outcome selected the pretraining checkpoint.

## Full-label observed performance

Lower is better. Equal weight per issue calendar quarter, then per eligible case within the quarter. Values average seed-specific procedures, not an ensemble. Full-label statistical controls are deterministic; their repeated seed outputs are identical.

{chr(10).join(table_lines)}

JEPA fine-tuning is **2.22% worse than random initialization**, **3.96% better than SUP** and **7.34% better than MASK** on this period. All three fine-tuned comparison intervals include zero. Its frozen state is **9.55% worse than random features** and **11.36% worse than MASK**. Being better than two weaker fine-tuned controls is insufficient to earn the primary claim.

Positive reductions favor JEPA. Intervals are the declared paired three-seed/two-calendar-quarter circular block bootstrap, 5,000 repetitions, 98.33% confidence for the three primary comparisons. The same confidence is also displayed for the frozen-state diagnostics.

{chr(10).join(comparisons)}

![JEPA comparison intervals](transfer_comparisons.png)

On held-out issuers, JEPA fine-tuning is **6.52% worse than random initialization**, with reduction interval **−23.09% to +3.21%**. Its point improvements over SUP/MASK also have intervals spanning zero. Frozen held-out JEPA MAE is 1.41833 assets percentage points, versus 1.32575 for random features. This does not establish a generalization advantage.

## Scarcity and model selection

The same nested hash-selected cases were used for all methods in each seed. The following are descriptive primary-role scores in assets percentage points; the protocol's primary inference remains the full-label comparison above.

{chr(10).join(scarcity)}

The 50%-label JEPA point gain over random initialization is about 0.87%; at 25% it is worse by about 7.40%. There is no consistent scarcity advantage. Complete frozen/fine-tuned results for all four issuer roles are in [SCORECARD.md](SCORECARD.md) and [scorecard.csv](scorecard.csv).

The original **2019 selector chose RAW_RIDGE** for this research task. RAW_TREE has the lowest later error on the displayed full-label primary table; that later observation does not replace the selector. The existing stock forecaster's serving registration and original validation selections are unchanged. This report does not choose a new live model.

## Verification and source repair

* Seven mechanism tests passed: genuine both-branch gradients; whole-lineage and metadata masking; SIGReg's constant-code penalty; target-view lineage restrictions; a positive linear-readout control; nested outcome-independent scarcity; and calendar-balanced scoring.
* Preflight independently reconstructed **64 fit-period flow values** and exactly reextracted **153,030 input values** under a guard that rejects all issue-day/future reads. Full ancestry/issuer/cutoff metadata checks passed. The exact JEPA optimizer-resume test passed.
* Before any parent fitting, the seasonal-input rule was corrected to use an expected calendar from the old quarter, rather than a realized future quarter end. The initial untrained support census is preserved in `stage_zero_calendar_fix`; all parent models use the corrected past-only rule. The new loader also applies one common previous-session cutoff to filing and price inputs.
* Post-score integrity checks reconstructed the two flows in the **five largest absolute primary outcomes**, giving **10 additional arithmetic/unit checks**. No outcome was removed or repaired after scoring. These checks do not certify original filing vintage or exact acceptance times.
* All **{audit['independent_score_reductions']:,} independent score reductions** and **{audit['numerical_errors_verified']:,} error values** verified on common row identities. Thirty-six downstream checkpoint/readout selectors reproduced their original 2019 scores; nine pretraining selectors were verified.
* **{replay['cases']} saved checkpoint/input replay pairs**, {replay['model_pairs']} fine/frozen predictions and {replay['numerical_predictions']} output numbers passed, with maximum numerical difference **{replay['maximum_replay_difference']:.3g}**. These exercise **{distinct_replay_inputs} distinct issuer/date inputs** (one fit-role and one held-out issuer) across all 36 fine-tuned/frozen readout procedures; they are not 72 independent historical episodes. Replay opens no target store and performs no optimization. The separate source checks above sample inputs across all folds.
* The reusable [source repair](../../../../artifacts/research/broad_source_repair_2026-11-15_v2/manifest.json) corrects all OHLC/volume units and recomputes derived MNST fields. Its [dependency audit](../../../../artifacts/research/broad_source_repair_2026-11-15_v2/dependency_audit.json) identifies **one older broad development input window and five target windows**. Fit/select/calibration are unaffected; **none of the frozen function-teacher financial packets** depends on the bad MNST rows. Five old student response episodes were already corrected in its sealed report. Older later broad scores require a versioned replay before reuse; intact hashes alone do not repair measurements.

Main artifacts: [results](../../../../artifacts/research/company_transfer_2026-11-15_v1/results.json), [audit](../../../../artifacts/research/company_transfer_2026-11-15_v1/audit.json), [replay receipt](../../../../artifacts/research/company_transfer_2026-11-15_v1/replay_verification.json), [final checks](../../../../artifacts/research/company_transfer_2026-11-15_v1/final_checks.json), [input census](../../../../artifacts/research/company_transfer_2026-11-15_v1/input_census.json), [decision record](../../../DECISION_LOG_2026-11-16_TRANSFER.md).

## Interpretation and limits

The JEPA states did not collapse: their selected-checkpoint validation variance is approximately 0.86–0.89 and effective rank approximately 32–38. Training and validation/probe curves do not trigger the declared continuation rule. This removes a concrete collapse/runaway/unfinished-fit explanation, but does not identify a universal capacity limit or rule out different information, views or optimization.

Quarterly operating behavior has strong persistence and seasonality. Random-feature and raw-summary readouts already receive the same informative accounting ledger. The measured result is that this market-view pretraining has not added a reliable useful advantage on top of those observations. Future filing views, a business-specific selection rule or more company information would be different hypotheses, not hidden explanations that make this run positive.

Later dates have previously informed market research, there are only 14 development issue quarters and three seeds, and targets use modern CompanyFacts with conservative assumed filing clocks. Current constituents are selected retrospectively. This is an exploratory, approximate historical measurement system. No return-direction, causal response, calibrated change-detection, economic-identity or live-trading claim is established. M6 remains unqualified. No further automatic campaign is authorized by a negative result; the owner and independent reviewer decide the next scientific investment.

For replay from the canonical root:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=code/research:code/modeling .venv/bin/python -B -m company_transfer.replay --model JEPA_151181_f100 --case issuer_holdout
```

For the read-only final archive verification:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=code/research:code/modeling .venv/bin/python -B -m company_transfer.seal --verify
```
"""
    (DOC / "README.md").write_text(report)
    save(RUN / "report_manifest.json", {"date": "2026-11-16", "report": DOC / "README.md", "complete_scorecard": DOC / "SCORECARD.md", "primary_criterion_pass": result["primary_JEPA_transfer_criterion_pass"], "no_new_models_or_measurement_changes": True})
    print({"report_written": str((DOC / "README.md").relative_to(PROJECT)), "primary_criterion_pass": result["primary_JEPA_transfer_criterion_pass"]}, flush=True)


if __name__ == "__main__":
    main()
