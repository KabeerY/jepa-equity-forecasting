# Architecture

The system has a research pipeline and an application that serves saved predictors.

## Forecast model

```mermaid
flowchart TD
    A[252 completed trading sessions] --> B[Features, masks and observation ages]
    F[Dated financials and historical risk] --> B
    B --> E[Shared attention encoder]
    E --> Z[128-dimensional company state]
    Z --> H[Prior-anchored forecast heads]
    H --> J[Two-Gaussian return mixtures: 1, 5, 20 sessions]
    B --> P[PCA-ridge reference]
    J --> C[Bounded mean correction and scale calibration]
    P --> C
    C --> O[Expected return, gain probability and quantiles]
```

The encoder uses 42 six-session history patches plus a classification token. Two attention blocks have width 128 and four heads; dated financial facts also use a static path. Each horizon combines a financial-prior anchor with a learned revision. Weights are shared across companies; the serving model has no ticker-ID embedding or request-dependent peer graph.

The EMA target encoder receives completed future packets during training only. It supplies a stop-gradient target for the auxiliary comparison. Neither its future packet nor the realised future market summary is available to a forecast request.

## Application

```mermaid
flowchart LR
    U[Browser application] --> API[FastAPI]
    API --> Q[Qualified input snapshot]
    Q --> M[Saved JEPA, PCA-ridge or hybrid]
    M --> R[Forecast distribution and receipt]
    R --> U
    API --> X[Project-local exports]
    API --> E[Experiment catalogue]
```

A request selects an eligible company, predictor and horizon. Source qualification and forecast timing are explicit. The browser displays model output; it does not retrain the predictors. Research implementations remain independent of the interface.

See the [model card](MODEL_CARD.md) for exact identities and limitations, and [evaluation](EVALUATION.md) for the measured comparisons.
