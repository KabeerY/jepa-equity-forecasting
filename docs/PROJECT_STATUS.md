# Current project state

Checked December 25, 2026.

| Area | State | Start with |
|---|---|---|
| Application | Markets, Heatmap, The model and Research journal; stock search, charts, one/all prediction, input inspection and themes | `code/frontend/app/page.tsx` |
| Backend | Data processing, saved-model inference, input refresh, eligibility and local exports | `code/backend/worldline_api/app.py` |
| Predictors | Saved JEPA, PCA-ridge and calibrated hybrid | [Model card](MODEL_CARD.md) |
| Reference input snapshot | Prices through December 8, 2026; 486 supported companies from 503 candidates | [Input requirements](guides/GETTING_STARTED.md) |
| Research | 25 recorded stages with negative, corrected and completed findings | [Experiment catalogue](../experiments/README.md) |
| Latest study | Attribution of forecast mean, spread and shape | [Study readout](experiments/E25.md) |
| Evidence limits | No established material JEPA-objective advantage or validated identity-migration detector | [Research history](../experiments/HISTORY.md) |
| Reproduction | Source and compact readouts are versioned; real forecasts need separate model/data assets | [Asset availability](../experiments/RETENTION.md) |

The research source is available. The application source import is in progress; setup instructions describe the complete project.

The dataset date, forecast issue date and horizon end are distinct. Historical replays retain their actual timing. Internal package names, model IDs and seals preserve their original spelling for compatibility.
