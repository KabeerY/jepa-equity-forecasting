# Model and data requirements

Source code and small research records are versioned. Large assets are kept outside Git.

| Work | Required local assets |
|---|---|
| Saved-model application | The selected delivery under `artifacts/research/worldline_final_corrected_2026-11-17_v2/delivery/`, company metadata and an admitted serving input snapshot |
| E25 forecast attribution | The 172 exact inputs listed in `experiments/results/E25/FROZEN_INPUTS.json`, plus the corresponding scored/interval outputs |
| Earlier studies | The data, manifests and model artifacts specified by each study's protocol and readout |

Use [getting started](../docs/guides/GETTING_STARTED.md) for the application and [reproduction limits](RETENTION.md) for historical work. Some original fitting arrays and checkpoints are unavailable. A source checkout alone cannot reproduce every historical result.

Checkpoint copies, repaired heads, seeds and fitting trajectories are not interchangeable with independent experiments. Scientific conclusions come from the declared comparison and readout, not directory or file counts.
