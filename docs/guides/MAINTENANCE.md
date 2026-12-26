# Operating the application

## Services

Use `make doctor`, `make dashboard` and `make stop`. The runner manages only services it starts. Logs and process records are local to `data/runtime/demo/`.

Predict uses saved models; input refresh can qualify newer completed-session data. A failed refresh preserves the earlier qualified source and reports its reason. Price history, dated SEC facts and display weights have separate update clocks.

## Saved outputs

The application's Save controls write records to `exports/{forecasts,inputs,simulations,market}/YYYY-MM-DD/`. Unique filenames avoid overwriting existing records. Exports and runtime receipts stay outside Git.

Keep verification logs/renders in `output/`, datasets in `data/` and model/run outputs in `artifacts/`.

## Display weights

```bash
PYTHONPATH=code/backend .venv/bin/python -m worldline_api.display_weights
```

This reads State Street's SPY holdings workbook, records its source/date and updates the display cache. SPY holdings provide a labelled proxy for S&P 500 weights. This cache affects ordering and visualisation, not model training or eligibility.

## Evidence and storage

Use a new versioned namespace for a scientific change. Update the model card only after selecting a new release under its declared evaluation protocol. Back up unique model/data assets separately from Git and consult [asset availability](../../experiments/RETENTION.md) before removing anything.


Before sharing a change, check current documentation, affected tests, browser interactions and `make public-check`. Preserve external data and template licenses.
