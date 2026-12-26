# Getting started

Commands below run from the repository root. They launch services or checks; they never start an experiment automatically.

## Existing working machine

```bash
make doctor
make dashboard
# browser: http://localhost:3000/
make stop
```

The runner manages only services it owns. Logs/PIDs are in `data/runtime/demo/`; forecast job records and receipts are in `data/runtime/serving/`. Do not kill unrelated programs merely because they use the same port.

## Fresh source checkout

Install Python 3.12 and Node.js 22.13+ using their normal supported installers, then:

```bash
python3.12 -m venv .venv
make setup
make doctor
make test-backend
```

`make setup` installs the package requirements and `npm ci` from the committed lockfile. It does not copy `.env`, download market archives or train weights. If needed, create a local `.env` from `.env.example`; never commit actual credentials or an identifying contact address. Public macro/price routes do not require a paid-data key. SEC collection needs an identifying user agent.

## Windows PowerShell

Use Python 3.12 for the declared dependency versions. Newer Python versions can lack matching binary wheels, including the pinned PyArrow dependency; this is separate from application runtime support.

```powershell
py -3.12 -m venv .venv
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
npm --prefix code/frontend ci
.\.venv\Scripts\python.exe tools/doctor.py
.\.venv\Scripts\python.exe code/run_dashboard.py
# Stop the services:
.\.venv\Scripts\python.exe code/run_dashboard.py --stop
```

Make is optional. The launcher uses the Python interpreter running it and handles Windows command scripts and service shutdown. The usual model/data asset requirements below also apply on Windows.

## Required assets for the existing forecasts

A code-only clone is intentionally missing the following local data:

1. The corrected serving directory at `artifacts/research/worldline_final_corrected_2026-11-17_v2/delivery/`, including its registry, models, normalization, calibration and input-only model bundles.
2. The declared company metadata in `data/processed/universe_current.parquet`.
3. For Markets and Heatmap, the admitted source pointer and qualified input folder under `data/runtime/serving/`; these provide the current stock list and daily price charts.
4. Optionally, saved ordinary forecast receipts in `data/runtime/serving/receipts/` for an initial example. These are matched to the admitted source/date. No daily-trial registrations are required.
5. Optionally, `data/processed/display/sp500_weights.json` for weight ordering. It can be refreshed independently using the command in the maintenance guide.

Restore only assets whose ownership/source terms allow the intended use. Keep their recorded relative paths and run `.venv/bin/python artifacts/research/worldline_final_corrected_2026-11-17_v2/delivery/verify.py` to check the included package manifest. This repository has no invented public model-download URL or fake fallback forecasts. The backend health/export service starts without trained bundles; forecast endpoints return an explicit 503 with these setup instructions.

## Working on another machine

Use the package manifests, npm lockfile, experiment config and exact study asset hashes. The local `.venv` and `node_modules` directories are disposable installations and should not be copied into Git. MPS/CUDA-dependent historical campaigns have their own documented hardware/precision rules; a general setup command is not a promise of bit-identical results across accelerators.
