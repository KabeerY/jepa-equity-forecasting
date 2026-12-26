# Development

## Application map

- Entry: `code/frontend/app/page.tsx` and `components/worldline/project-dashboard.tsx`.
- Views: `forecast-workspace.tsx`, `market-map-page.tsx`, `model-journey.tsx` and `experiment-history.tsx`.
- Shared presentation: model-input inspection, interactive return distributions, theme and project exports.
- Styles: `app/market.css`, `app/market-refinements.css` and shared styles in `app/project.css` and `app/research.css`.
- Backend: `code/backend/worldline_api/app.py` assembles the FastAPI routes.
- Inference: `forecasts.py`; source refresh: `serving_refresh.py`; eligibility/prices: `market_view.py`; input inspection: `input_inspection.py`; exports: `exports.py`.
- Research catalogue: `experiments/studies.json`; application summaries: `config/dashboard_experiments.json`.

Research and model inference remain independent of the interface. Do not reconnect illustrative preview data to real forecast output.

## Making a change

Read the [model card](../MODEL_CARD.md) and the relevant study readout. Use a feature branch, keep the change reviewable and record scientific or architectural decisions in the [technical decision log](../DECISION_LOG.md).

Use `PYTHONPATH=code/backend:code/modeling:code/research` for direct module commands. Preserve historical package names and sealed experiment identifiers. Avoid mass-formatting scientific source as part of an interface edit.

## Checks

```bash
make check
make public-check
make test-backend
make frontend-check
```

`make test` adds portable modeling and maintenance checks. Targeted pytest commands should use the root `pyproject.toml`; it defines the import paths and collection mode. CI runs the backend/maintenance and frontend checks without private model assets.

`make test-research` and `make test-all` include historical scientific checks. They may need separately retained data, checkpoints and substantial caches. The two older feature-store integration tests are opt-in through `make test-modeling-assets`.

Tests should check clocks, missingness, source identity, shapes, score arithmetic, exports and real interactions. Run browser checks for interface behaviour. Keep negative findings and append corrections explicitly rather than rewriting the historical outcome.
