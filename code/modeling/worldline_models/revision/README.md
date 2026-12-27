# Forecast-revision baseline harness

This is the first implemented slice of the new temporal research program. It does not train
JEPA, Mamba, a graph model, or an identity-migration detector. It leaves the old frozen feature
store and M1/M2 checkpoints unchanged.

## Run

From the project root, with the modeling package installed in a Python environment:

```sh
python -m pip install -e 'code/modeling[dev]'
python -m worldline_models.cli prepare-revision \
  --config config/modeling/forecast_revision_v1.json \
  --project-root . \
  --output-dir artifacts/research/forecast_revision_v1/data
python -m worldline_models.cli run-revision-baselines \
  --dataset artifacts/research/forecast_revision_v1/data \
  --output-dir artifacts/research/forecast_revision_v1/baselines \
  --allow-exploratory --threads 4
```

On the current machine use `.venv/bin/python`. That environment inherits existing system
packages; `code/modeling/requirements-revision-local.txt` records the working versions. It is
not a separately validated clean-container or CUDA lock. The run manifest records actual
versions, source hashes, code hash and the frozen protocol.

Prepared data cannot be overwritten. A different protocol needs a different output path.
For interrupted/completed baseline runs, repeat the second command with `--resume`. It verifies
the data, protocol, scientific code and completed-model artifacts, then skips completed models.
An interrupted classical fit restarts only that model; it does not resume mid-solver. Omit
`--allow-exploratory` to score only the selection interval. A changed evaluation scope requires
a new run directory. Load joblib checkpoints only from a trusted local source.

## Information and target contract

- Eight targets: SPY, QQQ, IWM, TLT, GLD, HYG, LQD, IYR. Seven context updates: DIA, XLE,
  XLK, XLF, XLU, VIX and VIX3M. This is a fixed ETF case study, not a historical S&P 500 panel.
- XNYS calendar alignment, unique ticker/session rows and positive observed adjusted prices.
  No calendar compression, forward fill, or crossing a missing session when calculating returns.
- Initial history: 512 completed sessions through t. Fifteen log changes plus two log VIX levels,
  with explicit observed masks. The first log change also needs the preceding price.
- Initial issue: 18:00 New York at t. Revised issue: 18:00 at t+1. DST and early closes are
  recorded explicitly. Historical close-data availability at 18:00 is assumed, not certified.
- The updater receives only the seven context changes and masks at t+1. Target-ETF t+1 prices
  are deliberately withheld. VIX changes describe an index, not an investable return.
- Both forecasts target the same adjusted simple return from close(t+1) to close(t+6).
  The auxiliary risk label sums squared log returns over those five newly realized sessions.
  It is not a shifted rolling window containing already observed returns.
- Fit origins nominally 2010–2018, but 512-session history makes the actual first eligible origin
  2011-01-13. Selection: 2019–2020. Reserved calibration: 2021. Diagnostic: 2022–2026-08-27.
  Six origins are purged at each boundary because target maturity is six sessions after t.
- Calibration outcomes are neither fitted, selected on, scored nor exported as forecasts by this
  runner. Transform fitting, target scales and dependence estimates use only fitting data.
  Calibration remains a future stage, not an assertion that 2021 is untouched by prior research.

`RevisionData.history(ids, length=64)` supports a shorter view on identical 512-session-eligible
origins. The present run uses 512 sessions only; the matched neural 64/512 comparison is pending.
Raw prices/actions are retained in the original source; this cache is not a replacement provider.
Vendor-adjusted historical vintages and survivor ETF selection remain explicit limitations.

## Models and scoring

Eleven baseline variants: zero-mean EWMA risk with full shrinkage correlation or a two-factor
plus diagonal approximation; summary-history ridge (initial, updated, interaction, shuffled-update
control); PCA-history ridge (initial, updated, interaction); raw-history ridge (initial, updated).
Summary interactions are history statistics multiplied by updates. They are not measured issuer
contract exposures or identified causal effects. The placebo shuffles training updates within
year, while evaluation uses real updates. This is a diagnostic control, not a null p-value.

Ridge learns mean-return and log future realized-variance heads. A training-only smearing factor
reverses log-target bias. The resulting Gaussian simple-return law is an approximation; realized
variance is a proxy for conditional forecast variance. The heads are not calibrated on 2021.
The fixed correlation matrix comes from shrinkage of training targets scaled by ex-ante EWMA
risk. It is shared across the ridge models. The factor reference changes only dependence, with
exactly the same marginal forecasts. Tail shape and adaptive dependence are later comparisons.

Selection uses mean pinball at 0.1–0.9, normalized per asset by fitting-target standard deviation.
The ridge penalty per sample is selected from 0.01, 0.1 and 1.0. PCA has 32 components.
No fitting on selection data follows hyperparameter selection. Deterministic classical models
do not receive three redundant seed runs. The pre-result practical-improvement criterion is 1%.

Secondary outputs include mean-head MSE, 10–90% interval coverage, and Gaussian CRPS for 19
long-only baskets and 28 gross-one pair spreads. Queries use the fixed order and weights saved
in `fitted_reference.json`; query scales use fitting targets only. These are terminal-return
questions, not drawdown/path predictions or executable trading strategies.

Paired differences are resampled in 20/60/120 trading-session blocks, preserving calendar gaps
and keeping the complete cross-section together. Reported 95% intervals are exploratory and
not adjusted for multiplicity. Overlapping targets do not create independent observations.

Every model exports forecasts, date-level scores, query scores and year/stress breakdowns.
Stress is SPY EWMA risk at the initial cutoff, bucketed by fitting-period p50/p90 thresholds.
These labels expose performance changes; they do not mean the model understands COVID, AI
adoption or any particular economic mechanism. A frozen-versus-scheduled-retraining comparison
and more explicit dated economic evidence remain planned.

## Tests and artifacts

```sh
python -m pytest code/modeling/tests -q
```

Tests cover exact target intervals; future-mutation invariance of both information views;
missing sessions; duplicate/invalid source rows; boundary maturity; DST/early closes; train-only
transforms; known proper-score values; valid factor covariance; constructed interaction-positive
and null cases; date-block pairing; calibration exclusion; artifact integrity and resume.

The initial measured run is under `artifacts/research/forecast_revision_v1/`. Start with
`baselines/report.md`, `baselines/summary.csv`, `baselines/comparisons.json`, and
`baseline_resources.log`. It is exploratory evidence about these baselines only. Choosing a
new neural architecture, stronger data source or predictive-state objective still requires its
own matched experiment.
