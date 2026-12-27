# Evaluation

The project evaluates return distributions, not only a predicted price or direction.

## Measures

- **CRPS:** a proper score for the full predictive distribution; lower is better.
- **Negative log likelihood:** assesses the probability assigned to realised outcomes.
- **Coverage and width:** measure how often an interval contains the outcome and how wide it is.
- **Interval score:** assesses misses and interval width together. Coverage alone can improve simply by widening intervals.

Probability of a gain is a model estimate. It is not the percentage of forecasts that proved correct. The reported study gains are score changes, not portfolio returns.

## Main comparisons

The annual study compares original JEPA, corrected hybrid and PCA-ridge across separately fitted 2024, 2025 and partial-2026 folds, with the stated issuer holdouts and matured calibration periods.

The matched study uses five training seeds and gives the neural models the same mean log return. JEPA and direct supervision exchange total spread and standardised shape; fixed-target training is a separate control. This isolates uncertainty contributions without attributing a better mean to the representation objective.

| Finding | Interpretation |
|---|---|
| 3.02% annual CRPS improvement over original JEPA | Forecast correction helped; the ordered diagnosis attributes the gain to moving the mean |
| 0.27% point improvement over PCA-ridge | The uncertainty interval spans zero; a clear win was not established |
| Adjusted upper bounds of 0.55% and 0.76% for the matched uncertainty comparisons | Both fall below the declared 1% material-improvement threshold in these comparisons |
| Interval adaptation improved coverage but widened forecasts and worsened the interval-score point estimate | It failed the declared helpfulness rule |

The [E25 record](experiments/E25.md) describes populations, estimands and limits. [Saved result JSONs](../experiments/results/E25/) and their numerical source map preserve the reported values.

## Validity boundaries

Keep training, calibration and evaluation roles distinct. Use input availability clocks, matured feedback, horizon-specific masks, common support and paired seed/calendar inference. Do not count stock-date rows as independent market regimes.

The data uses modern-vintage sources and a survivor-selected universe. The annual and matched studies overlap in time and are not independent replications. Results are retrospective; they do not establish prospective trading performance or a validated economic identity-migration detector.
