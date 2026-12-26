# Saved equity forecasters

Checked: **3 December 2026**. This is the current navigation card, not a replacement for the release manifests or original experimental reports.

## Exact serving identity

The authoritative release is:

```
artifacts/research/worldline_final_corrected_2026-11-17_v2/delivery/
```

Its `registry.json` selects three explicit aliases:

| Alias | Saved base identity | Role |
|---|---|---|
| `jepa` | `jepa_source_v2_a5c26eb2a07c` | Neural market-conditioned JEPA forecaster |
| `pca` | `pca_source_v2_72592a6f06c5` | Same-information PCA/ridge reference |
| `hybrid` | `jepa_pca_mean_v2_399be3708164` | Explicit JEPA+PCA mean correction and scale calibration |

A refreshed source can append a source-derived suffix to the issued identity. It does not mean the encoder was retrained. Receipts preserve the actual selected identity, source version, cutoff and supported companies. The older November 14 behavior-completion model is a different historical experiment.

The current supported set is computed from the selected model's input-only eligibility rules on the latest admitted source. 

## One forecast, from inputs to output

The online neural encoder reads a **252-session** company/market history and dated company fundamentals. Its retained R information view admits 12 company-price/activity features, 8 market features, 8 financial ratios and 13 past-only prior/risk summaries, with separate masks, observation counts and ages. Larger stored tensors contain disabled channels; their presence is not evidence that the selected model uses them.

Six-session patches produce 42 history tokens, plus a classification token, processed by two attention blocks of width 128 with four heads. A parallel static path handles dated facts. The historical encoder has 441,472 parameters and the full online predictor 706,966, shared across companies. The retained serving graph has no ticker-ID embedding or request-dependent peer graph.

For each horizon, a projected financial-prior anchor and learned historical revision form the response state. A decoder returns a two-component Gaussian mixture in log-return units. The API reports expected log return, expected simple comparable-capital return, positive-return probability and quantiles. Exponentiating a mean log return alone does not give the expected simple return; mixture variances also matter.

During model fitting, the EMA target encoder sees a disjoint completed future return/activity packet. The realized market summary enters the market-conditioned auxiliary comparison, not the serving information set. EMA decay is 0.995; direct/conditioned latent terms use weights 0.25/0.75. Observable supervision averages marginal NLL across horizons and includes separately eligible 20-session conditional-return, future return RMS/risk and activity tasks. Teacher packets, targets and fitting routines are not opened by forecast requests.

The PCA reference uses the same admitted input view, fit-only transforms, 32 principal components and ridge penalty 1.0. The hybrid is an explicit combination with that reference; it is not a separately invented neural backbone.

## Clock, outputs and limits

- Issue clock: **18:00 America/New_York**, after the completed exchange session.
- Marginal horizons: **1, 5 and 20** subsequent trading sessions.
- Conditional-response head: supervised at **20 sessions**, separate from mean-shifted marginals.
- Targets: comparable-capital cumulative log returns, excluding ordinary dividends; unresolved corporate-action windows are masked.
- The current software universe conditions on current constituents and does not reconstruct historical membership. Unsupported names remain explicit records.
- Normalization/calibration is fit-only under each experiment's contract; numerical 2021 model arrays are excluded with a hard segment break. Earlier raw-source reserve-read disclosures remain part of the historical record.
- No joint law across horizons is enforced. The simulator samples terminal outcomes independently; it is not a learned future price-path engine.
- A prediction can refresh qualified quote/driver inputs. It does not fetch new SEC filings or turn old fundamentals into fresh ones.
- Structural-change/M6 outputs remain exploratory and unqualified; neither anomaly detection nor identity migration is validated by the forecast UI.

## What the measured evidence supports

The annual retrospective correction reduces normalized CRPS by about **3.02%** versus the original, already scale-calibrated JEPA. Its roughly **0.27%** point gain over PCA remains uncertain. The November 30 attribution separates source, location, total spread and standardized shape, and does not establish a material JEPA uncertainty advantage over matched supervision/fixed-target controls. Coverage, width and proper interval score must be read together. These results are not prospective trading performance or guarantees.

Primary records:

- [Final delivery corrections](experiments/E23.md)
- [Matched final architecture campaign](experiments/E21.md)
- [Forecast attribution](experiments/E25.md)
- [Numerical source map](../experiments/results/E25/NUMERICAL_SOURCE_MAP.json)
- [Complete experiment ledger](../experiments/HISTORY.md)

The November 17 annual/serving model parameter cutoff is reported by each saved manifest; the dashboard displays it. For exact reproduction use the registry, model/source hashes, fit-support manifests, masks and replay tools, not an obsolete prose pointer.
