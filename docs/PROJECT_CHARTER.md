# Project scope

JEPA Equity Forecasting studies probabilistic forecasts of U.S. equity returns and exposes saved predictors through a local application.

## Task

For an eligible company and an information cutoff, predict cumulative log-return distributions over 1, 5 and 20 trading sessions. Use only inputs available by the cutoff. Report the forecast date, horizon, source snapshot and model identity with each output.

The application displays expected return, probability of a positive return and a central prediction interval. A probability is a model estimate, not measured accuracy or a trading guarantee.

## Delivered predictors

- **JEPA:** a shared historical attention encoder with prior-anchored probabilistic forecast heads and a training-only EMA target encoder.
- **PCA-ridge:** a simpler reference using summaries of the same admitted information.
- **Hybrid:** bounded mean recentering toward PCA-ridge followed by uncertainty recalibration.

The [model card](MODEL_CARD.md) describes their inputs, construction and evaluation. The research pipeline is independent of the dashboard.

## Evaluation principles

Use chronological boundaries, explicit issuer support, timestamped inputs, matched controls and proper distributional scores. Separate training, calibration and evaluation. Record approximate universe construction or source limitations where they occur. Keep negative results and distinguish new experiments from replays of earlier outputs.

The [25-stage catalogue](../experiments/README.md) records the development history. Historical design proposals are not evidence that every proposed component was implemented or validated.

## Evidence boundaries

Forecast correction improved the original JEPA score in the annual study. A clear advantage over PCA-ridge and a material uncertainty advantage from the JEPA objective were not established. See [the study findings](experiments/E25.md).

The initial motivation included changes in company behaviour, termed identity migration. Exploratory monitoring does not establish a validated economic identity-migration detector. Forecast error, statistical anomaly, persistent break and independently validated economic change remain separate claims.

## Reproduction

Source code, configurations and compact research readouts are public. Trained models and financial datasets require separately retained assets and their applicable source permissions. Consult [reproduction limits](../experiments/RETENTION.md) before rerunning a historical campaign.
