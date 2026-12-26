"""Independent checkpoint replay and presentation for the frozen synthetic run."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import run_probe as probe

root = Path(__file__).resolve().parent
out = root / "results"
manifest = json.loads((out / "manifest.json").read_text())
assert manifest["complete"]
assert manifest["script_sha256"] == probe.digest(root / "run_probe.py")
assert manifest["protocol_sha256"] == probe.digest(root / "protocol.json")
torch.set_num_threads(2)
rows = []
max_error = 0.0
for record in manifest["checkpoint_files"]:
    path = root / record["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    # These checkpoints were produced locally by run_probe.py in this pass.
    state = torch.load(path, map_location="cpu", weights_only=False)
    data = probe.make_data(state["seed"], state["world"])
    cut = probe.CFG["train_n"]
    enc = probe.encoder()
    enc.load_state_dict(state["encoder"])
    enc.eval()
    with torch.no_grad():
        z = enc(torch.tensor(data["history"][cut:])).numpy()
    x = probe.interaction_features(z, data["shock_basis"][cut:])
    head = state["head"]
    x = np.column_stack([np.ones(len(x)), (x[:, 1:] - head["mean"]) / head["scale"]])
    prediction = x @ head["coef"]
    with np.load(out / f"forecasts_{state['world']}_{state['seed']}.npz") as saved:
        error = float(np.max(np.abs(prediction - saved[state["method"]])))
        assert error < 1e-7
        assert np.array_equal(saved["target"], data["response"][cut:])
        mse = float(np.mean((prediction - saved["target"])**2))
    max_error = max(max_error, error)
    rows.append({"world": state["world"], "seed": state["seed"], "method": state["method"],
                 "replay_mse": mse, "replay_max_error": error,
                 "future_nuisance_linear_r2": float(np.corrcoef(z[:, 0], data["future_nuisance"][cut:, 0])[0, 1]**2)})
audit = pd.DataFrame(rows)
scores = pd.read_csv(out / "scores.csv")
joined = audit.merge(scores, on=["world", "seed", "method"], validate="one_to_one")
assert len(joined) == 140
assert np.max(np.abs(joined["replay_mse"] - joined["mse"])) < 1e-10
audit.to_csv(out / "checkpoint_audit.csv", index=False)
verification = {"checkpoint_hashes_verified": len(audit), "checkpoint_replays_verified": len(audit),
                "max_replay_error": max_error, "score_rows": len(scores),
                "all_common_support": True, "all_saved_targets_match_regeneration": True,
                "source_and_protocol_hashes_match": True,
                "scope": "Replay checks and exact model input routing; no claim of financial validation or exhaustive information sufficiency."}
(out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
summary = pd.read_csv(out / "summary.csv")
methods = ["future_only", "joint_unrestricted", "joint_restricted_13",
           "fixed_interactions_135", "direct_conditional", "raw_history_interactions"]
labels = ["Future only", "News + response", "Restricted interaction", "Fixed interaction bank",
          "Direct supervision", "Raw interactions"]
colors = ["#8b95a5", "#657080", "#6c5ce7", "#2d9cdb", "#169a78", "#285d4c"]
fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
titles = {"linear": "Linear response", "cubic": "Nonlinear response (degree 3)",
          "quintic": "Response outside restricted teacher basis", "erased_history": "Exposure absent from history"}
for ax, world in zip(axes.flat, probe.CFG["worlds"]):
    table = summary[summary.world == world].set_index("method").loc[methods]
    ax.bar(np.arange(len(methods)), table.mse_mean, yerr=table.mse_seed_sd,
           color=colors, capsize=3, width=.72)
    bayes = 1.25 if world == "erased_history" else .25
    ax.axhline(bayes, color="#20252b", ls="--", lw=1)
    ax.set_title(titles[world], loc="left", fontsize=11, fontweight="bold")
    ax.set_xticks(np.arange(len(methods)), labels, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Held-out response MSE ↓")
    ax.set_ylim(0, 1.45)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("The teacher's target changes what the compressed state preserves", fontsize=15, fontweight="bold")
fig.text(.5, .015, "Synthetic diagnostic • 5 seeds • bars: seed mean ± SD • dashed: lawful Bayes MSE\nCCA-style predictive embeddings; not an EMA-JEPA or financial-performance result.",
         ha="center", fontsize=9, color="#444444")
fig.tight_layout(rect=[0, .06, 1, .95])
fig.savefig(out / "target_design_probe.png", dpi=160)
fig.savefig(out / "target_design_probe.pdf")
plt.close(fig)
print(json.dumps(verification))
print(audit.groupby(["world", "method"]).future_nuisance_linear_r2.mean().to_string())
