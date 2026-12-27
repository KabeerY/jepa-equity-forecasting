# JEPA Equity Forecasting application

React 19, TypeScript, vinext/Vite and Tailwind. `app/page.tsx` imports `components/worldline/project-dashboard.tsx`. The four laptop views share theme and project-export providers:

| Component | Purpose |
|---|---|
| `forecast-workspace.tsx` | Markets: stock browser, charts, explicit one/all predictions, saved forecasts and exact model inputs |
| `market-map-page.tsx` | Market-wide heatmap; selecting a tile opens the stock |
| `model-journey.tsx`, `inference-scene.tsx` | Six computation scenes, real saved input/output values, finite playback and optional training-only branch |
| `experiment-history.tsx`, `experiment-map.tsx` | The 25 research stages, findings and visual journey map |

`stock-browser.tsx` provides search, watchlists, filters and ordering. `market-charts.tsx` reads admitted daily closes through `lib/market-api.ts`. `app/market.css` and `app/market-refinements.css` define the current layout and themes.

```bash
npm ci
npm run dev
npm run typecheck
npm run lint
npm test
npm run build
```

Use root `make dashboard` to run the complete app. `NEXT_PUBLIC_WORLDLINE_API_URL` remains a compatible API configuration key; internal module paths keep their historical names.

The stock list comes from the latest admitted model inputs using the selected package's original eligibility gate. It does not depend on a daily-trial registration, outcome record or saved prediction. The initial forecast is a real saved record matching the current source and date. The short daily scoring feature, its endpoint and inactive screens have been removed.

Quote/history GET requests never collect prices, train a model or write financial records. Predict refreshes sources only when its checkbox is enabled. JSON Save controls write under the project's `exports/` folder. Source-only checkouts report unavailable assets explicitly.
