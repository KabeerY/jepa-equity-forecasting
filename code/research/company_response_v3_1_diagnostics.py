"""No-training conditional-law, scenario and marginal-preserving dependence controls."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from worldline_models.company_response_v3_1.baselines import ARMS, Controls
from worldline_models.company_response_v3_1.campaign import load_model
from worldline_models.company_response_v3_1.data import CompanyData
from worldline_models.company_response_v3_1.evaluation import (
    crps,
    evaluate,
    json_finite,
    safe_mean,
)
from worldline_models.company_response_v3_1.forecast import issue
from worldline_models.company_response_v3_1.objectives import bank, tensor_batch
from worldline_models.company_response_v3_1.scenarios import sample
from worldline_models.company_response_v3_1.training import save_json, source_identity


@torch.no_grad()
def inspect(data, model, controls, origins, output):
    units = np.asarray(data.stats["metric_scale"])
    weights = bank(data, "validation")
    records, valid_records, conditional_records, conditional_valid = [], [], [], []
    is_neural = isinstance(model, torch.nn.Module)
    for t in origins:
        label = data.labels([t], training=False)
        actual = label["returns"][0]
        per_lead, per_valid, conds, cond_masks = [], [], [], []
        for lead in (0, 1):
            forecast = issue(data, model, int(t), lead, count=256)
            draws = forecast["terminal"]
            valid = label["horizon_valid"][0]
            shuffled = draws.copy()
            for j in range(len(data.asset_ids)):
                rng = np.random.default_rng([61114211, int(t) - lead, j])
                shuffled[:, j] = draws[rng.permutation(len(draws)), j]
            np.testing.assert_array_equal(
                np.sort(draws, axis=0), np.sort(shuffled, axis=0)
            )
            query_actual = np.einsum("nh,qn->qh", actual, weights)
            query_units = np.maximum(np.einsum("nh,qn->qh", units, abs(weights)), 1e-5)
            qvalid = (
                np.einsum("nh,qn->qh", (~valid).astype(int), (weights != 0).astype(int))
                == 0
            )
            outputs = []
            for values in (draws, shuffled):
                query = np.einsum("snh,qn->sqh", values, weights)
                score = crps(query, query_actual) / query_units
                coloss = np.zeros_like(score)
                for q, w in enumerate(weights):
                    legs = np.flatnonzero(w)
                    probability = (values[:, legs] < 0).all(1).mean(0)
                    realized = (actual[legs] < 0).all(0)
                    coloss[q] = (probability - realized) ** 2
                outputs.append(np.stack([score, coloss], -1))
            per_lead.append(np.stack(outputs))
            per_valid.append(qvalid)
            # Deliberately offline: realized factors belong only to this diagnostic.
            h = data.batch([t], lead)
            if getattr(model, "price_only", False):
                h["facts"][:] = 0
                h["facts_observed"][:] = False
                h["facts_age"][:] = 999
            _, noise = sample(data, [t], lead, count=256, seed=61113071)
            real = torch.as_tensor(label["factors"], dtype=torch.float32)[
                :, None
            ].expand(-1, 256, -1, -1)
            if is_neural:
                model.eval()
                state = model.encode(tensor_batch(h))
                daily = (
                    model.paths(state, real, noise[..., :20], conditional=True)[0]
                    .double()
                    .numpy()
                )
            elif model.arm in ("RIDGE", "PCA_RIDGE"):
                daily = None  # Endpoint controls do not define a conditional daily law.
            else:
                daily, _ = model.forecast(
                    data,
                    h,
                    int(t),
                    0,
                    real[0].numpy(),
                    noise[0, :, :, :20].numpy(),
                    61113071,
                )
            if daily is not None:
                conds.append(crps(daily, label["daily"][0]) / units[:, 0, None])
                cond_masks.append(label["daily_valid"][0] & data.fit_assets[:, None])
        records.append(per_lead)
        valid_records.append(per_valid)
        if conds:
            conditional_records.append(conds)
            conditional_valid.append(cond_masks)
    values = np.asarray(records)
    valid = np.asarray(valid_records)
    # T,lead,law(original/shuffled),query,horizon,metric.
    per_date = safe_mean(values, valid[:, :, None, :, :, None], axis=(1, 3, 4))
    result = {
        "joint_laws": {
            "original": {
                "normalized_crps": float(np.nanmean(per_date[:, 0, 0])),
                "co_loss_brier": float(np.nanmean(per_date[:, 0, 1])),
            },
            "marginal_preserving_shuffle": {
                "normalized_crps": float(np.nanmean(per_date[:, 1, 0])),
                "co_loss_brier": float(np.nanmean(per_date[:, 1, 1])),
            },
        },
        "exact_marginal_preservation_checked": True,
        "data_hash": data.version_hash,
        "source_hash": source_identity(),
        "dates": len(origins),
        "scope": "offline inspected-period diagnostic; realized factors never enter serving",
    }
    if conditional_records:
        conditional_records, conditional_valid = (
            np.asarray(conditional_records),
            np.asarray(conditional_valid),
        )
        cond = safe_mean(conditional_records, conditional_valid, axis=(1, 2, 3))
        result["conditional_daily_normalized_crps"] = float(np.nanmean(cond))
        result["conditional_outcomes_including_both_leads"] = int(
            conditional_valid.sum()
        )
    else:
        cond = np.full(len(origins), np.nan)
        result["conditional_daily_normalized_crps"] = None
        result["conditional_reason"] = "endpoint-only direct control"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        origins=origins,
        joint=values,
        joint_valid=valid,
        conditional_date_scores=cond,
    )
    result["npz_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    save_json(output.with_suffix(".json"), json_finite(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument(
        "--run",
        type=Path,
        default=Path("artifacts/research/company_response_v3_1_2026-11-13_v1"),
    )
    parser.add_argument("--first-seed-only", action="store_true")
    args = parser.parse_args()
    run = args.run if args.run.is_absolute() else args.project / args.run
    torch.set_num_threads(1)
    data = CompanyData(args.project, run / "inputs_final")
    controls = Controls(data)
    entries = [(a, controls.model(a), "fit-only classical control") for a in ARMS]
    for directory in sorted((run / "fits").glob("*/seed_*")):
        if not (directory / "fit_result.json").exists():
            continue
        if args.first_seed_only and directory.name != "seed_61111":
            continue
        if directory.parent.name == "K_PRICE_ONLY":
            continue
        m, sha = load_model(data, directory)
        entries.append((directory.parent.name + "/" + directory.name, m, sha))
    for name, m, sha in entries:
        output = run / "diagnostics" / name / "score.npz"
        if not output.exists():
            inspect(data, m, controls, data.stages["score"], output)
        if name.startswith(("K/", "EMA/")):
            for mode in ("volatility_scaled", "independent"):
                for stage in ("select", "score"):
                    path = run / "scenario_controls" / name / mode / f"{stage}.npz"
                    if not path.exists():
                        evaluate(
                            data,
                            m,
                            controls,
                            data.stages[stage],
                            path,
                            mode=mode,
                            identity=sha,
                        )


if __name__ == "__main__":
    main()
