"""Write the engineering readout and model card from completed saved receipts."""
from __future__ import annotations

from .common import BUILD,M6,PROJECT,read,save,utc


def main():
    verification = read(BUILD/"RELEASE_VERIFICATION.json")
    assert (BUILD/"M6_RUNTIME_CAUSALITY.json").exists()
    scores = read(BUILD/"annual_scorecards.json")["years"]
    m6 = read(M6/"RESULTS.json")
    serving = read(BUILD/"folds/serving/NEURAL_COMPLETE.json")
    registry = read(BUILD/"delivery/registry.json")
    rows = []
    for year in ("2024","2025","2026"):
        for kind in ("MARKET_JEPA","PCA_RIDGE","EWMA_ZERO_LOG"):
            score = scores[year][kind]["calibrated"]["issuer_holdout"]
            rows.append(f"| {year} | {kind} | {score['forecast_score']:.6f} | {100*score['horizons']['20']['coverage80']:.2f}% |")
    table = "\n".join(rows)
    readout = f'''# Final model build — 17 November 2026

The authorized model stage is complete: **four one-pass JEPA refits, four fixed PCA/ridge refits, recent calibration, standalone inference, annual backtests, one fixed M6 suite, and saved evidence records**. All compute workers have exited. No dashboard or academic deliverables were created.

## Delivered architecture

- M1/M2: shared temporal attention encoder, 252 sessions, width 128, two blocks, four heads, six-session patches; approximately 707,000 parameters. R admits 12 stock, eight market and eight dated fundamental fields. Tensor widths remain 13/40/12; excluded fields and filing memory are masked.
- M3: disabled. No graph or request-dependent peer aggregation occurs in forecasting.
- M4: physical prior plus learned response adjustment; two-component distributions of 1/5/20-session **log comparable-capital returns**. A separate conditional-response mean was supervised **only at 20 sessions**.
- M5: market-conditioned JEPA with the EMA future-return/activity encoder during training. The serving graph has no teacher, optimizer or training labels.
- M6: separate quadratic conditional Bayesian regression change-point monitor with full design covariance, proper Normal–Inverse-Gamma updates, Student-t predictive laws, missingness handling, fixed peers and an evidence ledger. Its qualification is false; see below.
- Reference: explicit PCA_RIDGE, rank 32, penalty 1.0. There is no hidden reference substitution.

## Fits, dates and data

The annual 2024/2025/2026 neural fits used 708,247 / 779,716 / 851,848 eligible fit examples. Parameters and transformations stop at the preceding June; July–December calibration labels mature before evaluation. Holdout/protected issuers never fit annual weights, transforms or calibration. All original source/score seals remain valid.

The separate serving fit used **{serving['rows']:,} examples, 497 fit issuers, one retained pass and {serving['updates']:,} updates**, including all eligible original issuer roles. Its parameter cutoff is **2026-04-20**. The 126 calibration origins run **2026-04-21 through 2026-10-19**, with labels matured by **2026-11-16**. Transforms and auxiliary-gradient calibration were refitted within each fit support. Four disposable 100-update gradient-calibration prefixes were discarded; they are not retained model fits.

The versioned free-source refresh extends prices/drivers through **2026-11-16**, the last completed exchange session at acquisition. Original admitted R inputs were reproduced before extension. Price-basis continuity failures are masked; unverified new VIX3M values remain missing. Fundamentals retain the qualified **August cache**, carried with original publication/period ages and staleness limits. This is a current-constituent-conditioned, modern-vintage approximation, not a complete historical universe or original-vintage archive. Numerical 2021 observations remain excluded; histories and targets never cross that gap.

`FINAL_DATA_AUDIT.json` and each fold's `ACTUAL_DATA_SUPPORT.json` give the authoritative final array hashes and support. The serving preparation metadata contains intermediate calibration counts from before the 126-origin restriction; it is preserved as consumed provenance. The final arrays and calibrator both contain exactly 126 origins, and the correction changes no targets, transforms, weights or scores.

**Reserved-year loading deviation:** the first refresh implementation decoded complete cached price/market tables and primary CSVs before restricting the admitted session grid. That temporarily loaded 2021 raw numbers. They were not inspected as outcomes or admitted to any feature, normalization, training, calibration, scoring or query array. The loader now excludes those rows before numerical materialization; the final-array audit confirms no reserved-year samples or gap-crossing targets. This is a documented breach of the stronger no-loading rule, so the reserve must not be described as never opened. Consumed manifests are preserved with an explicit loading-disclosure addendum rather than silently rewritten. No model or test result was changed to conceal this deviation.

Latest inference supports **{verification['eligible_symbols']['jepa']} of 503 archived securities** for each model. Predict-All returns explicit unsupported reasons for the remainder. This is eligibility at this snapshot, not historical cohort completeness.

For speed, serving computation overlapped annual scoring **after all annual neural weights were fixed**. This deviates from the literal serial execution order in the proposal. The serving recipe was already fixed; no annual scores selected or changed any weights, transforms, objective, prior or hyperparameters. See `execution_order_disclosure.json`.

## Annual observed results

Lower forecast score is better. These are equal-date normalized CRPS scores on issuer holdouts, with each model's past-only scale calibration. Every year, role, horizon, raw/calibrated variant and baseline is retained in `annual_scorecards.json`; the table does not select favorable years.

| Year | Model | Forecast score | 20-session nominal 80% coverage |
|---|---|---:|---:|
{table}

Across these dates, JEPA's calibrated holdout score is **2.83% higher than PCA/ridge**. Its relative gain is −2.83%, with a 63-session calendar-bootstrap 95% interval approximately [−4.53%, +0.16%]. This is a single frozen seed per annual fit: uncertainty is from calendar resampling, not replication across new seeds. Alternative 21/126-session blocks and all roles remain saved. No new matched annual SUP fit was authorized; there is no new JEPA-versus-SUP claim. These inspected years give development-informed retrospective walk-forward evidence, not pristine confirmation. The original architecture-selection failures remain unchanged.

Recent scale calibration is a fitted adjustment, not a guaranteed 80% coverage statement. The observed annual undercoverage remains visible.

## M6 fixed stopping outcome

The suite completed **512 calibration cases and 1,408 test cases**, using fresh draws of all original simulator worlds/effect sizes and the original unknown onset range/daily dates. Each draw includes its entire eight-company panel. The reset convention, proper prior, function queries, pruning, 3-of-5 episode persistence, joint channels and 60-session refractory rule were frozen before the test. Numerical, missingness, full-covariance and exact-versus-pruned fixtures passed.

BOCPD selected threshold **0.99** on calibration only. It passed false-alert and ordinary-support gates but detected:

- Issuer slope: **0/128** within 90 sessions.
- Sector slope: **0/128**.
- Issuer residual-scale change: **53/128 (41.4%)**.

The rolling/discounted controls also failed power (risk detections 49/128 and 76/128, respectively; both slope detections 0/128). The power requirement is 70%; no method qualifies. All intervals, null-world false-attribution scores, quality/support denominators and delays remain in the M6 results. Omitted-driver changes retain **cause unknown** semantics. This does not repair or promote the older failed neural detector.

The registered AVGO/MSFT/XOM cases and QCOM/ADBE/EOG comparators were replayed with a fixed fit-issuer panel and saved diagnostic states. None emitted a candidate in the declared inspection. The acquisition evidence remains dated descriptive corroboration, not a response-change label. Exact filing-accession overlap and common SEC/issuer source-family limits are recorded. The two-disjoint-30-session confirmation implementation preserves shared parameter uncertainty across windows and compares old, rolling and discounted controls; it has not gained real-case detection evidence.

**M6 ships as exploratory diagnostics. No output is confirmed economic identity migration. No new teacher repair, detector tournament or architecture campaign is authorized by this completion.**

## Standalone delivery and verification

`delivery/` contains two independently runnable serving bundles, weights, transforms, scenario support, calendar, calibration, input-only snapshots, registry, CLI and local HTTP service. Six additional annual replay bundles are retained under `bundles/`. Both forecasts identify their model/source/cutoffs and report raw/calibrated probability, expected return and intervals. Issue time is 18:00 New York, with actual exchange close separately recorded. Marginals are not joint market paths. Dollar price targets remain withheld because nominal-USD mapping was not independently qualified.

Verification passed all eight saved-model replays, exact historical tensor/tabular-input parity, Predict-One/All parity, isolated CLI execution outside the repository, HTTP identity/error behavior, immutable issued-forecast maturity, future-data access guards for inference and M6, conditional-horizon/support rejection, runtime/calibration episode parity and an identical-function persistence negative control. The older package verification passed **3,241 files** with weights/scores unchanged; its original documented log-only correction remains disclosed.

Primary receipts:

- `RELEASE_VERIFICATION.json`, `INPUT_INFERENCE_VERIFICATION.json`, `M6_RUNTIME_CAUSALITY.json`
- `annual_scorecards.json`, `annual_calendar_uncertainty.json`
- Each `folds/*/model.pt`, `reference.npz`, normalization/calibration/fit-plan and training-resume file
- `../worldline_final_m6_v2_2026-11-17_v1/RESULTS.json`, `BUSINESS_EVIDENCE.json`, financial receipts and states
- `delivery/PACKAGE_MANIFEST.json` and `FINAL_MANIFEST.json`

Application integration is separate from the annual evaluation and standalone model release.
'''
    report = PROJECT/"docs/research_examples/2026-11-17/final_build/README.md"
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(readout)
    card = f'''# WORLDLINE model card

Checked: 2026-11-17. Local research prototype; architecture frozen by the final build contract.

- Research model: MARKET_JEPA, R temporal attention, 252×128, two blocks; seed 161165; one retained pass. Training-only EMA future packet teacher.
- Practical reference: PCA/ridge, rank 32, penalty 1. Explicit separate identity.
- Serving fit: 2010–2026-04-20 eligible origins with targets mature by cutoff; 2021 excluded. {serving['rows']:,} examples, 497 issuers. Former holdouts participate only in the separate serving refit.
- Calibration: 126 origins 2026-04-21–2026-10-19; labels mature by 2026-11-16; positive horizon-wise scale only. No coverage guarantee.
- Snapshot: market/price data through 2026-11-16; dated August fundamental cache with ages/staleness masks. {verification['eligible_symbols']['jepa']}/503 symbols currently eligible.
- Outputs: 1/5/20-session comparable-capital return marginals; conditional mean for a supported, user-specified **20-session** market summary. Neither 1/5 conditional heads, joint paths nor nominal USD price targets are qualified.
- Evaluation: all annual 2024–2026 outcomes retained. JEPA's calibrated issuer-holdout score is 2.83% higher than PCA/ridge in the pooled date-weighted comparison; calendar uncertainty includes zero. No established JEPA superiority. One retained seed per year; development-informed retrospective evaluation.
- M6: false-alert/support gates passed; power failed (0/128 issuer slopes, 0/128 sector slopes, 53/128 risk changes). `monitor_qualification=false`; diagnostics and evidence records are exploratory. No confirmed economic identity migration.
- Limitations: current-constituent/modern-vintage conditioning, incomplete historical aliases/claims, publication-date availability assumptions, stale/missing fields, unqualified live trading/economic-identity claims. Training a conditional expectation does not establish aggregate market belief.
- Provenance deviation: raw reserved-year price/market rows were initially decoded before the session-grid filter, though no 2021 numbers entered any model or evaluation arrays. The loader is corrected and the breach is disclosed; do not claim the reserve was never opened.
- Serving: CPU inference; no labels, teacher, optimizer, absolute experiment directory, retraining-on-click or implicit reference fallback. Source and model identities are emitted.

The full execution readout, all year/role scorecards, bootstrap sensitivity, source audit and frozen M6 suite remain in the parent research archive. Dashboard/report/PPT/paper are separate future work.
'''
    root = BUILD/"delivery"
    (root/"MODEL_CARD.md").write_text(card)
    (root/"README.md").write_text('''# WORLDLINE standalone model delivery

Two explicit serving models and the statistical monitor, with all required input arrays and preprocessing inside this directory. Copy the whole directory to relocate it. Install `requirements.txt` in a compatible Python 3.12 environment if needed. The current project environment is already installed.

From this directory:

```sh
python predict.py --model jepa --ticker WFC
python predict.py --model pca --ticker WFC
python predict.py --model jepa --all --output predictions.json
python predict.py --model jepa --ticker WFC --monitor
python predict.py --model jepa --ticker WFC --receipt-dir ../issued_forecasts
python serve.py --port 8088
python verify.py
```

The CLI aliases resolve explicit versioned IDs in `registry.json`; responses contain the actual identity. The HTTP service at `127.0.0.1:8088` exposes `/health`, `/models`, `/predict-one`, `/predict-all`, `/monitor` and `/docs`. Every POST requires a `model_id` returned by `/models`. No server remains running by default.

Example forecast POST body:

```json
{"model_id":"COPY_THE_ID_FROM_MODELS","ticker":"WFC","as_of":"2026-11-16"}
```

For a supported hypothetical query, add `"scenario":{"horizon_sessions":20,"standardized_query":[0,0,0,0,0,0]}`. Coordinates are three standardized cumulative market drivers followed by three log realized-RMS ratios. Only the 20-session conditional mean is trained; support limits are enforced. No future market realization is fetched.

The immutable receipt option stores the exact issued distribution. `worldline_final_build.ledger.matured_surprise` accepts a receipt, its actual next-session maturity date and the observed log comparable-capital return; it never swaps in a new calibration. Forecast surprise and conditional response-change evidence have separate meanings.

Current snapshot is November 16, 2026; this directory does not acquire new data or retrain in response to a request. Fundamental values retain their dated August cache with explicit freshness limits. Read `MODEL_CARD.md` before interpreting results. M6 remains exploratory and no method here is a confirmed economic-identity detector.
''')
    save(BUILD/"DOCUMENTATION_COMPLETE.json", {"at": utc(), "readout": str(report)})


if __name__=="__main__":
    main()
