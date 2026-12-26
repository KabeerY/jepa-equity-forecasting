"""Engineering completion receipt; report/paper/PPT remain user-directed work."""
from __future__ import annotations
import shutil
from .common import BASE,BUILD,M6,PROJECT,REVIEW,read,save,sha,utc
from .source import DESTINATION


def main():
    verified=read(BUILD/"RELEASE_VERIFICATION.json")
    assert (BUILD/"STANDALONE_ENTRYPOINT_VERIFICATION.json").exists()
    forecasts=read(BUILD/"FORECAST_RESULTS.json")
    uncertainty=read(BUILD/"CALENDAR_UNCERTAINTY.json")
    result=read(M6/"RESULTS.json")
    registry=read(BUILD/"delivery/registry.json")
    rows=[]
    for year in ("2024","2025","2026"):
        scores=forecasts["folds"]["annual_"+year]["scores"]
        rows.append("| "+year+" | "+" | ".join(f"{scores[v]['issuer_holdout']['forecast_score']:.6f}" for v in
            ("JEPA_ORIGINAL","JEPA_SOURCE_ONLY","JEPA_HEAD_ONLY","JEPA_COMBINED","PCA_SOURCE_ONLY"))+" |")
    table="\n".join(rows)
    m6rows=[]
    for method in ("BOCPD","ROLLING_LINEAR","DISCOUNTED_LINEAR"):
        m6rows.append("| "+method+" | "+str(result["thresholds"][method])+" | "+" | ".join(
            str(result["results"][method][w]["correct_channel_detection_count"])+"/128" for w in
            ("issuer_slope","sector_slope","issuer_residual_scale"))+" | false |")
    alpha=read(BUILD/"calibration/serving/HYBRID_SOURCE.json")["alpha"]
    summary={"at":utc(),"architecture_and_weights_unchanged":True,"neural_optimizer_updates":0,
         "models":registry,"serving_mean_alpha":alpha,"eligible_symbols":verified["eligibility"],
         "source":{"version":read(DESTINATION/"source.json")["source_version"],"restored_VIX3M_rows":85,
                   "source_manifest_sha256":sha(DESTINATION/"manifest.json"),"latest_session":"2026-11-16", "SEC_cache":"August, unchanged age/staleness masks"},
         "weights_sha256":{"JEPA":sha(BASE/"folds/serving/model.pt"),"PCA":sha(BASE/"folds/serving/reference.npz")},
         "calibration_sha256":{p.stem:sha(p) for p in (BUILD/"calibration/serving").glob("*.json")},
         "M6_qualification":result["qualification"],"M6_results_sha256":sha(M6/"RESULTS.json"),
         "forecast_holdout_uncertainty":uncertainty["roles"]["issuer_holdout"]["63"],
         "original_archive_verified_files":4882,"report_paper_PPT_or_dashboard_started":False,
         "next_work_order":["report after user format","research paper","PPT","later user item"],
         "dashboard":"only when requested or needed for report screenshots"}
    save(BUILD/"DELIVERY_SUMMARY.json",summary)
    directory=PROJECT/"docs/research_examples/2026-11-17/final_delivery_corrections"
    directory.mkdir(parents=True,exist_ok=True)
    save(directory/"DELIVERY_SUMMARY.json",summary)
    text=f'''# Final delivery corrections — 17 November 2026

**The correction and release pass is complete. Architecture and all neural/reference weights stay unchanged. No new encoder training, teacher repair or architecture search occurred.** Application integration is separate from this frozen-weight correction study.

## Corrected M6 statistic and stopping result

The v2 mean score I implemented averaged local effect evidence and did not measure the declared finite-query RMS response change. It could not pass the selected threshold for a pure slope change, even with negligible uncertainty. The new `worldline_final_m6_v3` retains all estimators, priors, drivers, fixed peer rules, 59 queries, planted effects, clocks, risk readout and numerical approximation controls. It replaces only the mean statistic with the frozen Bonferroni/working-Student-t lower bound on the RMS function difference. Unsupported queries contribute zero to the lower bound with the original denominator. The reported score is the highest fixed confidence level with a material lower bound and sufficient recent-run mass.

The seven exact-response cases now behave correctly. Sign, return-unit and equivalent coefficient-coordinate scaling, query permutation, unsupported-query denominator, high uncertainty, full covariance, exact/pruned recursion and runtime/qualification episode checks passed. A biased overconfident estimator can still false-alert: a mathematically corrected bound does not repair an incorrect uncertainty model. No oracle result is finite-sample qualification.

The complete new suite ran once: **512 calibration panels + 1,408 test panels**, fresh frozen seeds, original effects, daily monitoring and unknown onsets. Joint mean/risk calibration retained the original threshold grid, 3-of-5 persistence, 60-session refractory interval, 10% false-alert upper bound, 70% power and 80% support gates. All methods passed calibration, false-alert and ordinary-support gates. All failed slope power:

| Method | Selected threshold | Issuer slope | Sector slope | Residual-risk change | Qualified |
|---|---:|---:|---:|---:|---|
{chr(10).join(m6rows)}

The risk channel's formula is unchanged. Discounted-control risk detection changes because the **joint calibration threshold** is now 0.75; its old-score replay at the frozen v2 threshold detected 77/128 on these same fresh draws. BOCPD's 61/128 differs from the previous 53/128 because the replication uses new draws, not a neural improvement. Every world, delay, CI, support denominator and old-score replay remains saved. The six registered financial case/comparator receipts were replayed; none emitted a candidate. No convenient acquisition label was used to promote M6.

**M6 remains exploratory. This is a stopping outcome, not authorization for another detector campaign.** The corrected statistic resolves the construct defect; finite-sample estimation/detection power remains inadequate. No confirmed economic identity migration is emitted.

## Past-only marginal mean adjustment

The explicit combined model uses the original JEPA mixture weights, relative component offsets and scales, with mean `PCA + alpha_h*(JEPA-PCA)`. Exactly three bounded scalars are fitted on lawful past calibration roles/dates using equal-date CRPS, followed by the existing bounded equal-date NLL scale calibration. The fitting rule and source repair were frozen before evaluating the reconstructed annual variants. Nothing was fitted on annual holdout/protected outcomes.

Serving alpha at 1/5/20 sessions is **{alpha[0]:.6f} / {alpha[1]:.6f} / {alpha[2]:.6f}**. This is largely a PCA-centred location, so the combined output is named **JEPA_PCA_MEAN_SHRINK**, with both component IDs visible. It is not silently called standalone JEPA.

Lower is better; all scores below are issuer-holdout, equal-date normalized CRPS. Full point error, direction/Brier, NLL, coverage and width are retained for every year and issuer role, with original, source-only, head-only, combined, fixed PCA-mean and zero-mean controls.

| Year | Original JEPA | Source only | Head only | Combined | PCA with repaired source |
|---|---:|---:|---:|---:|---:|
{table}

The combined rule improves the pooled original JEPA score **3.02%**, descriptive 63-session calendar-bootstrap 95% interval **[0.92%, 4.15%]**. Relative to repaired-source PCA, its gain is **0.27%**, interval **[−0.51%, 1.55%]**. The latter is not established superiority. One frozen seed per annual fit and already-inspected history limit these intervals; they do not account for the entire research-selection history. Alternative 21/126-session blocks and all issuer roles remain available.

The source repair alone slightly worsens pooled JEPA score (~0.010%) and slightly improves PCA (~0.005%). Restoring a valid field is not proof of predictive gain. The earlier monthly scale-recalibration diagnostic, including its coverage/score trade-off, is preserved and **not automatically promoted**.

The unchanged 20-session conditional head is shown separately. Recentring marginal means does not create a coherent conditional/joint scenario law; the API explicitly exposes this limitation. Marginal 1/5/20 forecasts remain distinct from a conditional mean supervised only at 20 sessions.

## Primary VIX3M repair

Saved CBOE VIX3M matches the old admitted level on **3,903 dates**, maximum relative difference **0.478%** within the prior 1% tolerance. The new source restores **85** missing term-feature values after July 17 through November 16, using positive finite primary levels, date/unit checks and agreement with the unchanged admitted VIX companion. All previously nonmissing values and every other field/price are preserved.

Parameter fitting ended April 20, before this gap. Fit-period inputs are byte-identical, justifying frozen-weight replay. Only affected issue dates are re-encoded; annual and serving calibrators use their lawful original support. Current eligibility is **488/503** for all three models. The SEC cache retains August vintage, explicit ages and staleness masks; no unrelated ticker/action or new input-family admission occurred.

The new CSV route reads strings/dates, filters 2021, then parses numeric closes. Both previous raw reserve-loading disclosures remain visible. They prevent claiming the raw reserve was never opened; no new reserved-year numeric values entered this correction. The universe/current-vintage/publication-clock approximations remain.

## Release and verification

The new package is `artifacts/research/worldline_final_corrected_2026-11-17_v2/delivery/`. It exposes explicit `jepa`, `pca`, and `hybrid` aliases resolving versioned IDs. The original v1 release and all 4,882 hashes are unchanged. Original JEPA/PCA weight bytes are reused. Source/calibration/model identities are recorded in `DELIVERY_SUMMARY.json` and the release manifests.

Corrected source and mixture replays, the convex mean optimum and unit invariance, heldout-target denial, calibration maturity, earlier-issue mean withholding, future-read denial for inference and M6, Predict One/All parity, unchanged conditional head, unsupported horizons/scenarios, three-model CLI/API, per-model entry points, immutable forecast receipts and package hashes are verified. No training occurs on Predict. CPU workers exit after the fixed work; no server is left running.

The mean wrapper is unavailable before its calibrator's last label maturity. Base models can return their raw distributions before current calibration is available. This prevents serving a November-fitted mean as a May-issued forecast. Serving calibration still uses the same 126 origins, April 21–October 19, with labels mature November 16.

The architecture remains the approved shared temporal attention encoder, M3 off, probabilistic response heads, training-only market-conditioned EMA teacher, and separate M6 statistics. No broader predictive, trading, aggregate-belief or economic-identity claim follows from completing the software.

Stop model work. Report comes next when the user provides its format; paper and PPT follow. Dashboard code is deliberately untouched until the user requests it or report screenshots make it necessary.
'''
    (directory/"README.md").write_text(text)
    root=BUILD/"delivery"
    (root/"README.md").write_text('''# Corrected WORLDLINE model release

Copy this whole directory to relocate the release. Python 3.12 and `requirements.txt` provide the runtime; the project environment is already installed. Three explicit models retain the same trained weights and use the qualified primary-source VIX term repair:

- `jepa`: original MARKET_JEPA neural forecaster, with lawful repaired-source scale calibration.
- `pca`: full PCA/ridge reference, with its repaired-source calibration.
- `hybrid`: JEPA mixture shape with a past-calibration PCA/JEPA mean blend and scale adjustment. Both component identities are visible. This is the corrected forecast variant; its small advantage over PCA is uncertain.

```sh
python predict.py --model hybrid --ticker WFC
python predict.py --model jepa --ticker WFC
python predict.py --model pca --ticker WFC
python predict.py --model hybrid --all --output predictions.json
python predict.py --model hybrid --ticker WFC --monitor
python predict.py --model hybrid --ticker WFC --receipt-dir ../issued_forecasts
python serve.py --port 8088
python verify.py
```

HTTP endpoints: `/models`, `/health`, `/predict-one`, `/predict-all`, `/monitor`, `/docs`; POSTs require an explicit ID from `/models`. The server is not started automatically. Individual model folders also have a standalone `predict.py --bundle PATH --ticker WFC` entry point.

Current inputs end 2026-11-16; fundamental values retain their dated August cache. All models support 488 securities, with explicit unsupported reasons for others. The hybrid's fitted mean is withheld before calibrator availability. Only the 20-session conditional mean is trained; it remains the original JEPA head, with marginal/conditional coherence explicitly unenforced. Three marginals are not joint paths or verified nominal-USD targets.

M6 v3 uses a corrected global response-change statistic but still fails slope power. It is exploratory; no confirmed economic identity label is emitted. Read `MODEL_CARD.md` and `evidence/` for the results and provenance. 
''')
    (root/"MODEL_CARD.md").write_text(f'''# Corrected model card — 17 November 2026

- Architecture/weights: unchanged 252-session width-128 two-block MARKET_JEPA and fixed rank-32/ridge-1 reference. No new neural updates; M3 off; EMA teacher training-only.
- Explicit new variant: JEPA_PCA_MEAN_SHRINK; 1/5/20 mean alpha {alpha}. Three scalars fit on past equal-date CRPS, then existing scale calibration. Both components are exposed.
- Current source: primary CBOE repair of 85 missing VIX term values; 3,903 historical matches; previous nonmissing observations unchanged. Latest session Nov 16, 488/503 eligible securities. August SEC cache remains dated/staleness-masked.
- Clocks: parameters through Apr 20; 126 Apr 21–Oct 19 calibration origins, labels mature Nov 16. Fitted hybrid mean is withheld for earlier issues. Annual holdout/protected rows never calibrate annual reconstructions; former holdouts participate only in separate serving fitting/calibration.
- Measured benefit: 3.02% pooled holdout score improvement over original JEPA, descriptive calendar CI [0.92%,4.15%]. Versus repaired-source PCA: 0.27%, CI [−0.51%,1.55%]; no established superiority. Single seed per annual fit, inspected history; all years/roles and unfavorable controls retained.
- M6: corrected finite-query RMS lower bound; safety/support pass, issuer/sector slope power 0/128; BOCPD risk 61/128. Qualification false. No economic identity-validation claim. Oracle checks only establish the corrected statistic's construct behavior.
- Outputs: 1/5/20 comparable-capital marginals; only a 20-session conditional mean is supervised. The hybrid leaves this head unchanged and exposes lack of joint/conditional coherence. No qualified nominal-dollar price mapping or trading policy.
- Provenance: previous raw reserve-loading breaches remain disclosed. This correction filters dates/text before numeric primary-source conversion; no 2021 values are used. Current-constituent, modern-vintage and approximate publication-clock limits remain.
- Runtime: self-contained inputs, weights and calibration; explicit IDs, One/All parity, future-read denial, CLI/API, immutable receipts; no training or silent PCA substitution on a request.

Further model or monitoring comparisons require a separately specified protocol and evaluation.
''')
    evidence=root/"evidence";evidence.mkdir(exist_ok=True)
    for old,new in ((BUILD/"DELIVERY_SUMMARY.json","delivery_summary.json"),(M6/"RESULTS.json","M6_v3_results.json"),
                    (BASE/"RESERVED_YEAR_LOADING_DISCLOSURE.json","previous_source_loading_disclosure.json"),
                    (REVIEW/"AUDIT_READ_ORDER_CORRECTION.json","previous_review_read_order_correction.json")):
        shutil.copy2(old,evidence/new)
    save(BUILD/"DOCUMENTATION_COMPLETE.json", {"at": utc(), "delivery": str(root)})


if __name__=="__main__":main()
