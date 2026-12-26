# JEPA Equity Forecasting

Probabilistic U.S. equity forecasts, matched model comparisons and a local market application.

For a selected company, the models estimate the return over the next **1, 5 and 20 trading sessions**. The application displays expected return, probability of a positive return and an uncertainty interval alongside historical prices.

## Project overview

Three predictors are retained: a market-conditioned **JEPA** neural model, a simpler **PCA-ridge** reference and a **hybrid** that corrects the neural forecast using the linear reference. JEPA means joint-embedding predictive architecture.

The input window contains 252 trading sessions, with company prices/activity, market indicators, dated SEC financial ratios and historical risk/exposure estimates. Availability masks and observation ages distinguish missing or stale information.

```mermaid
flowchart LR
    D[Company and market history] --> F[Features and availability checks]
    S[Dated financials and risk estimates] --> F
    F --> J[JEPA forecaster]
    F --> P[PCA-ridge reference]
    J --> H[Mean correction and calibration]
    P --> H
    J --> O[Return distributions]
    P --> O
    H --> O
    O --> A[Market application]
```

The target encoder is used during training only. Issuing a forecast uses historical inputs and saved weights; it does not train the models. See the [architecture](docs/ARCHITECTURE.md) and [model card](docs/MODEL_CARD.md).

## Research and results

The [experiment catalogue](experiments/README.md) records **25 stages**, including constructed-data studies, financial comparisons, negative findings and later corrections. Stages are not a count of independent trained models.

The latest study separates forecast-mean improvements from uncertainty improvements:

- Correcting the original JEPA forecast reduced normalized **CRPS by 3.02%** in the annual retrospective comparison. Lower CRPS is better.
- Its **0.27% improvement over PCA-ridge remained uncertain**.
- Matched controls did not establish a material uncertainty advantage from the JEPA objective.

These are distributional forecast scores, not investment returns. The results do not establish a validated identity-migration detector. Read the [evaluation](docs/EVALUATION.md), [research history](experiments/HISTORY.md) and [recorded results](experiments/results/).

## Application

The interface provides stock search/watchlists, historical price charts, forecasts for one or all supported companies, a heatmap, input inspection and a model walkthrough. The research journal explains the experiment sequence. Light and dark themes are supported.

The reference snapshot contains **486 supported companies from 503 candidates**, with admitted prices through **December 8, 2026**. Input, issue and horizon dates are shown explicitly. The data is a dated research snapshot.

## Run locally

Requirements: **Python 3.12**, **Node.js 22.13+** and Git. Python 3.12 is the tested dependency environment; use it for a fresh installation.

```bash
python3.12 -m venv .venv
make setup
make doctor
make dashboard
```

Open **http://localhost:3000/**. Stop the services with `make stop`.

Windows PowerShell commands, including setup without Make, are in [getting started](docs/guides/GETTING_STARTED.md#windows-powershell).

Trained weights and financial datasets are separate assets. A source checkout does not download them automatically or substitute synthetic forecasts. Follow [getting started](docs/guides/GETTING_STARTED.md) for the required assets and [reproduction limits](experiments/RETENTION.md) for historical work.

## Repository map

| Path | Contents |
|---|---|
| `code/frontend/` | React/TypeScript application |
| `code/backend/` | FastAPI, data processing and saved-model serving |
| `code/modeling/`, `code/research/` | Model implementations, experiments and tests |
| `config/` | Data, model and experiment settings |
| `experiments/` | Study catalogue, findings and compact result snapshots |
| `docs/` | Architecture, evaluation and development guides |
| `tools/` | Source checks and catalogue generation |
| `references/` | Research bibliography and data sources |

## Checks

```bash
make check
make public-check
make test
make frontend-check
```

Historical research tests can require separately retained assets and large caches; see the [development guide](docs/guides/DEVELOPMENT.md). Existing internal `worldline_*` package/model identifiers are preserved for compatibility.

Original software and technical documentation use the [MIT license](LICENSE). [Third-party notices](NOTICE.md) cover reused UI components; external data and dependencies retain their own terms.
