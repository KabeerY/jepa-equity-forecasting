# Forecast-attribution protocol

The completed study evaluates saved equity-return distributions without updating neural weights. `experiments/results/E25/FROZEN_INPUTS.json` identifies the exact original input files. The original run's detailed protocol and hashes remain in its separately retained artifacts.

## Population and estimand

Use the original 1-, 5- and 20-session targets, issuer roles, support masks, fit-only normalization and numeric-2021 segment gap. Keep the five-seed matched study separate from the annual issuer-holdout refits. Scores are in log-return units; the common mean is the PCA-ridge mean log return.

## Comparisons

- Reproduce original JEPA, hybrid and PCA-ridge scores before a new diagnosis.
- Give all neural models the same mean. Exchange total spread and standardized shape only between JEPA and direct supervision; retain fixed-target training as a separate comparator.
- Retain mean-only, scale-only and combined annual corrections. Decompose the correction through the original ordered source/location/width bridge.
- Use the 2024 zero-blend fold for the same-mean Gaussian-variance versus mixture-shape diagnosis.

## Inference and calibration

Preserve the paired training seeds, calendar-block resampling, 5,000 draws, 21/63/126-session block sensitivities and the original two-comparison adjustment. A material JEPA benefit must exceed 1% against both declared controls under the adjusted rule.

For delayed 80% intervals, choose the adaptation step using matured 2020 issuer-validation outcomes. Update only from eligible matured fit-issuer feedback. Evaluate coverage together with width and proper interval score. Outcomes from held-out or immature forecasts must not update issued intervals.

The implementation and saved result JSONs record exact constants and selections. This public protocol summarises the original design; it does not rename an exploratory or inspected comparison as preregistered confirmation.
