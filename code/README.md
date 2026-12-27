# Source map

- `frontend/`: the active laptop dashboard. Its entry is `app/page.tsx`; the old dashboard is archived outside this tree.
- `backend/`: ingestion, availability-aware features, local saved-model serving, input inspection and project exports.
- `modeling/`: reusable earlier modeling/training packages and regression tests.
- `research/`: bounded later study implementations, controls, audits and replay/packaging tools.
- `run_dashboard.py`: supported local start/stop runner; no training on launch.
- `verify_dashboard.py`: the older delivery verification helper; read its asset requirements first.
- `start_local.sh`: compatibility entry point forwarding to the supported runner.

For experiments, use [the catalogue](../experiments/README.md) and its full code/config inventory. Do not infer a selected model from a package's filename or a historical `latest` pointer. Scientific package paths stay stable to preserve archived seals/imports.
