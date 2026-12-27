"""Regenerate held-out episodes, replay every checkpoint, and summarize all seeds."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

import run_study as study

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def read_rows(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert manifest["protocol_sha256"] == study.sha(ROOT / "protocol.json")
    assert manifest["source_sha256"] == study.sha(ROOT / "run_study.py")
    rows = read_rows("scores.csv")
    index = {(int(r["seed"]), int(r["width"]), r["method"], r["head"], r["world"]): r for r in rows}
    assert len(index) == len(rows) == 675
    audit = []
    max_forecast_error = max_score_error = max_norm_error = 0.0
    for checkpoint_name, expected_hash in manifest["checkpoints"].items():
        checkpoint = OUT / checkpoint_name
        assert study.sha(checkpoint) == expected_hash
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert state["protocol_sha256"] == manifest["protocol_sha256"]
        assert state["source_sha256"] == manifest["source_sha256"]
        seed, width, method = state["seed"], state["width"], state["method"]
        coordinate = method.split("_")[0]
        model = study.Model(width)
        model.load_state_dict(state["model"])
        model.eval()
        repaired = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 5))
        repaired.load_state_dict(state["repair"])
        repaired.eval()
        train = study.generate(seed, study.PROTOCOL["train_episodes"])
        _, norm = study.prepare(train, coordinate)
        norm_error = max(float(np.max(np.abs(norm[k] - state["norm"][k]))) for k in norm)
        max_norm_error = max(norm_error, max_norm_error)
        forecasts = np.load(OUT / (checkpoint.stem + "_forecasts.npz"))
        local_forecast_error = local_score_error = 0.0
        with torch.no_grad():
            for world in study.WORLDS:
                data = study.generate(seed + 100000, study.PROTOCOL["test_episodes"], world)
                inputs, _ = study.prepare(data, coordinate, state["norm"])
                z = model.encoder(inputs["x"])
                for label, head in [("native", model.head), ("repaired", repaired)]:
                    mean, scale = study.law(head(z), inputs["u"])
                    mean, scale = mean.numpy(), scale.numpy()
                    error = max(float(np.max(np.abs(mean - forecasts[world + "_" + label + "_mean"]))),
                                float(np.max(np.abs(scale - forecasts[world + "_" + label + "_scale"]))))
                    local_forecast_error = max(local_forecast_error, error)
                    calculated = study.scores(mean, scale, data, 40)
                    saved = index[(seed, width, method, label, world)]
                    score_error = max(abs(v - float(saved[k])) for k, v in calculated.items())
                    local_score_error = max(local_score_error, score_error)
        max_forecast_error = max(max_forecast_error, local_forecast_error)
        max_score_error = max(max_score_error, local_score_error)
        audit.append({"checkpoint": checkpoint_name, "hash_matches": True,
                      "max_forecast_error": local_forecast_error,
                      "max_score_error": local_score_error, "normalization_error": norm_error})
    assert len(audit) == 60
    assert max_forecast_error == 0 and max_norm_error == 0 and max_score_error < 1e-12
    for seed in study.PROTOCOL["seeds"]:
        for world in study.WORLDS:
            data = study.generate(seed + 100000, study.PROTOCOL["test_episodes"], world)
            for method in ["ols_full", "ols_recent", "known_prior_static_bayes"]:
                mean, scale, df = study.classical(data, method)
                saved = index[(seed, 0, method, "analytic", world)]
                for metric, value in study.scores(mean, scale, data, df).items():
                    assert abs(value - float(saved[metric])) < 1e-12
    study.save_rows(OUT / "checkpoint_audit.csv", audit)
    paired = []
    for width in study.PROTOCOL["widths"]:
        for head in ["native", "repaired"]:
            for world in study.WORLDS:
                for coordinate in study.PROTOCOL["coordinates"]:
                    for objective in ["ema", "fixed_response"]:
                        differences = [float(index[(s, width, coordinate + "_direct", head, world)]["nll"])
                                       - float(index[(s, width, coordinate + "_" + objective, head, world)]["nll"])
                                       for s in study.PROTOCOL["seeds"]]
                        paired.append({"width": width, "head": head, "world": world,
                                       "coordinate": coordinate, "auxiliary": objective,
                                       "direct_minus_auxiliary_nll": float(np.mean(differences)),
                                       "seed_se": float(np.std(differences, ddof=1) / np.sqrt(len(differences))),
                                       "all_seed_differences": differences})
    study.save_json(OUT / "paired_differences.json", paired)
    coordinate_pairs = []
    for width in study.PROTOCOL["widths"]:
        for head in ["native", "repaired"]:
            for world in study.WORLDS:
                for objective in study.PROTOCOL["objectives"]:
                    differences = [float(index[(s, width, "moments_" + objective, head, world)]["nll"])
                                   - float(index[(s, width, "operator_" + objective, head, world)]["nll"])
                                   for s in study.PROTOCOL["seeds"]]
                    coordinate_pairs.append({"width": width, "head": head, "world": world, "objective": objective,
                                             "moments_minus_operator_nll": float(np.mean(differences)),
                                             "seed_se": float(np.std(differences, ddof=1) / np.sqrt(len(differences))),
                                             "all_seed_differences": differences})
    study.save_json(OUT / "coordinate_differences.json", coordinate_pairs)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4), sharex=True)
    labels = ["IID", "Past news\nshift", "Future news\nscale", "Irrelevant\nsignal shift", "Exposure\nchange"]
    styles = [("moments", "ema", "#2459A9", "Raw moments + EMA"),
              ("operator", "ema", "#009D9A", "Response coordinates + EMA"),
              ("moments", "fixed_response", "#B56423", "Raw moments + fixed target"),
              ("operator", "fixed_response", "#915DB5", "Response coordinates + fixed target")]
    for i, width in enumerate(study.PROTOCOL["widths"]):
        for j, head in enumerate(["native", "repaired"]):
            ax = axes[i, j]
            ax.axhline(0, color="#505967", linewidth=1)
            for k, (coordinate, objective, color, label) in enumerate(styles):
                subset = [next(r for r in paired if r["width"] == width and r["head"] == head and r["world"] == world
                               and r["coordinate"] == coordinate and r["auxiliary"] == objective) for world in study.WORLDS]
                ax.errorbar(np.arange(5) + (k - 1.5) * 0.14,
                            [r["direct_minus_auxiliary_nll"] for r in subset],
                            yerr=[r["seed_se"] for r in subset], fmt="o", markersize=5,
                            capsize=3, color=color, label=label)
            ax.set_title(f"State width {width} · {head} head", loc="left", fontweight="bold")
            ax.set_xticks(np.arange(5), labels)
            ax.grid(axis="y", alpha=0.17)
            if j == 0:
                ax.set_ylabel("Log-score improvement over matched direct\n(nats / outcome; positive is better)")
    fig.suptitle("Does the auxiliary target add value beyond equally informed direct training?", x=0.07, ha="left", fontsize=15, fontweight="bold")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.04), frameon=False)
    fig.text(0.07, 0.015, "Synthetic affine-response study · all five seeds · bars show seed standard errors, not market uncertainty · no model selection", fontsize=9, color="#525B66")
    fig.tight_layout(rect=[0.02, 0.12, 1, 0.94])
    fig.savefig(OUT / "auxiliary_comparison.png", dpi=180)
    fig.savefig(OUT / "auxiliary_comparison.pdf")
    plt.close(fig)
    verification = {"checkpoints_replayed": len(audit), "score_rows_verified": len(rows),
                    "max_forecast_error": max_forecast_error, "max_score_error": max_score_error,
                    "max_training_normalization_error": max_norm_error,
                    "protocol_and_source_hashes_match": True, "baseline_rows_verified": 75,
                    "all_seeds_and_arms_retained": True, "audit_source_sha256": study.sha(__file__)}
    study.save_json(OUT / "verification.json", verification)
    print(json.dumps(verification))


if __name__ == "__main__":
    main()
