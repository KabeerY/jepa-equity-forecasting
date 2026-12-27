"""Open later accounting outcomes once all model/selector fits are complete."""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import torch

from .baselines import add_fcf, raw_input
from .common import CONFIG, RUN, read, save, sha, utc
from .data import Cache, quarter_score
from .downstream import name, predict
from .learning import assert_contract, encode, load_encoder, ridge_predict, setup
from .model import Downstream


def scores(prediction, data):
    truth = add_fcf(data.arrays["target"])
    error = prediction - truth
    result = {}
    for role in np.unique(data.arrays["role"]):
        mask = data.arrays["role"] == role
        result[str(role)] = {
            "fcf_mae": quarter_score(abs(error[:, 2]), data.arrays["quarter"], mask),
            "fcf_mse": quarter_score(error[:, 2]**2, data.arrays["quarter"], mask),
            "ocf_mae": quarter_score(abs(error[:, 0]), data.arrays["quarter"], mask),
            "capex_mae": quarter_score(abs(error[:, 1]), data.arrays["quarter"], mask),
            "rows": int(mask.sum()), "quarters": len(set(data.arrays["quarter"][mask])),
        }
    return result, error


def store_prediction(folder, label, prediction, data):
    folder.mkdir(parents=True, exist_ok=True)
    assert np.isfinite(prediction).all() and prediction.shape == (len(data), 3)
    result, error = scores(prediction, data)
    path = folder / (label + ".npz")
    np.savez_compressed(path, prediction=prediction, absolute_error=abs(error), squared_error=error**2, issue=data.arrays["issue"], asset=data.arrays["asset"], role=data.arrays["role"], quarter=data.arrays["quarter"])
    return {"scores": result, "sha256": sha(path)}


def bundle_inputs(folder, model_name, data, fine, frozen):
    metadata = read(data.folder / "case_metadata.json")
    folder = folder / model_name
    folder.mkdir(parents=True, exist_ok=True)
    cases = []
    for role in ("fit", "issuer_holdout"):
        ids = np.flatnonzero(data.arrays["role"] == role)
        if not len(ids):
            continue
        row = int(ids[0])
        h = data.h([row])
        path = folder / (role + ".npz")
        payload = {"history_" + k: v.numpy() for k, v in h.items()}
        payload.update(business_context=np.asarray(data.arrays["business_context"][[row]]), baseline=np.asarray(data.arrays["baseline"][[row]]), expected_fine=fine[[row]], expected_frozen=frozen[[row]])
        np.savez_compressed(path, **payload)
        cases.append({k: metadata[row][k] for k in ("cik", "issue_date", "cutoff", "old_accession", "past_available")} | {"role": role, "file": path.name, "sha256": sha(path), "no_future_outcomes_or_views": True})
    save(folder / "manifest.json", cases)


def bootstrap(candidate, control, repetitions=5000, confidence=.9833333333333333):
    """Paired seed and contiguous two-quarter circular block resampling."""
    assert candidate.shape == control.shape
    nseed, nquarter = candidate.shape
    rng = np.random.default_rng(151185)
    values = []
    for _ in range(repetitions):
        seeds = rng.integers(0, nseed, nseed)
        starts = rng.integers(0, nquarter, int(np.ceil(nquarter / 2)))
        quarters = np.c_[starts, (starts + 1) % nquarter].reshape(-1)[:nquarter]
        a, b = candidate[np.ix_(seeds, quarters)].mean(), control[np.ix_(seeds, quarters)].mean()
        values.append(100 * (b - a) / max(b, 1e-15))
    alpha = (1 - confidence) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha])
    return {"relative_gain_percent": 100 * (control.mean() - candidate.mean()) / control.mean(), "interval_percent": [float(low), float(high)], "confidence": confidence, "seed_pairs": nseed, "calendar_quarters": nquarter, "block_quarters": 2, "bootstrap_repetitions": repetitions}


def quarter_errors(folder, labels, role="fit"):
    rows, quarters = [], None
    for label in labels:
        with np.load(folder / (label + ".npz")) as data:
            mask = data["role"] == role
            q = np.unique(data["quarter"][mask])
            if quarters is None:
                quarters = q
            np.testing.assert_array_equal(q, quarters)
            rows.append([data["absolute_error"][(data["quarter"] == day) & mask, 2].mean() for day in q])
    return np.asarray(rows)


def main():
    assert (RUN / "campaign_complete.json").exists()
    assert not read(RUN / "runtime_status.json")["running"]
    assert_contract()
    assert not (RUN / "results.json").exists(), "Scoring version is immutable"
    cfg = read(CONFIG)
    setup(151185)
    ledger = {}
    for fold in ("select", "calibrate", "development"):
        data = Cache(fold)
        folder = RUN / "predictions" / fold
        results = {}
        results["PREVIOUS"] = store_prediction(folder, "PREVIOUS", add_fcf(data.arrays["previous"]), data)
        results["SEASONAL"] = store_prediction(folder, "SEASONAL", add_fcf(data.arrays["baseline"]), data)
        for fraction in cfg["downstream_fractions"]:
            for seed in cfg["seeds"]:
                baseline_folder = RUN / "baselines" / f"{seed}_f{round(100*fraction):03d}"
                ridge_fit = read(baseline_folder / "ridge.json")["fit"]
                prediction = add_fcf(ridge_predict(ridge_fit, raw_input(data))) + add_fcf(data.arrays["baseline"])
                label = f"RAW_RIDGE_{seed}_f{round(100*fraction):03d}"
                results[label] = store_prediction(folder, label, prediction, data)
                trees = joblib.load(baseline_folder / "trees.joblib")
                prediction = np.stack([m.predict(raw_input(data)) for m in trees], -1) + add_fcf(data.arrays["baseline"])
                label = f"RAW_TREE_{seed}_f{round(100*fraction):03d}"
                results[label] = store_prediction(folder, label, prediction, data)
                for arm in cfg["arms"]:
                    model_name = name(arm, seed, fraction)
                    model_folder = RUN / "transfer" / model_name
                    checkpoint = torch.load(model_folder / "selected.pt", map_location="cpu", weights_only=False)
                    model = Downstream(cfg["width"])
                    model.load_state_dict(checkpoint["model"])
                    fine = add_fcf(predict(model, data, checkpoint["normal"]))
                    results[model_name + "_fine"] = store_prediction(folder, model_name + "_fine", fine, data)
                    encoder, _ = load_encoder(arm, seed)
                    states = encode(encoder, data)
                    fitted = read(model_folder / "frozen_ridge.json")["fit"]
                    frozen = add_fcf(ridge_predict(fitted, np.c_[states, data.arrays["business_context"]])) + add_fcf(data.arrays["baseline"])
                    results[model_name + "_frozen"] = store_prediction(folder, model_name + "_frozen", frozen, data)
                    if fold == "development":
                        bundle_inputs(RUN / "input_only_replay", model_name, data, fine, frozen)
        ledger[fold] = results
        print({"scored_fold": fold, "prediction_files": len(results)}, flush=True)
    tables = {}
    for fraction in cfg["downstream_fractions"]:
        tables[str(fraction)] = {}
        for role in ("fit", "issuer_holdout", "issuer_validation", "protected_original_cohort"):
            table = {}
            for arm in cfg["arms"]:
                for mode in ("fine", "frozen"):
                    labels = [name(arm, seed, fraction) + "_" + mode for seed in cfg["seeds"]]
                    table[arm + "_" + mode] = {metric: float(np.mean([ledger["development"][label]["scores"][role][metric] for label in labels])) for metric in ("fcf_mae", "fcf_mse", "ocf_mae", "capex_mae")}
            for control in ("RAW_RIDGE", "RAW_TREE"):
                labels = [f"{control}_{seed}_f{round(100*fraction):03d}" for seed in cfg["seeds"]]
                table[control] = {metric: float(np.mean([ledger["development"][label]["scores"][role][metric] for label in labels])) for metric in ("fcf_mae", "fcf_mse", "ocf_mae", "capex_mae")}
            for control in ("PREVIOUS", "SEASONAL"):
                table[control] = ledger["development"][control]["scores"][role]
            tables[str(fraction)][role] = table
    primary, frozen, heldout = {}, {}, {}
    folder = RUN / "predictions/development"
    for mode, destination, role in (("fine", primary, "fit"), ("frozen", frozen, "fit"), ("fine", heldout, "issuer_holdout")):
        a = quarter_errors(folder, [name("JEPA", s, 1.) + "_" + mode for s in cfg["seeds"]], role)
        for arm in ("RANDOM", "SUP", "MASK"):
            b = quarter_errors(folder, [name(arm, s, 1.) + "_" + mode for s in cfg["seeds"]], role)
            destination["JEPA_vs_" + arm] = bootstrap(a, b)
    validation = {arm: float(np.mean([ledger["select"][name(arm, seed, 1.) + "_fine"]["scores"]["fit"]["fcf_mae"] for seed in cfg["seeds"]])) for arm in cfg["arms"]}
    for control in ("RAW_RIDGE", "RAW_TREE"):
        validation[control] = float(np.mean([ledger["select"][f"{control}_{seed}_f100"]["scores"]["fit"]["fcf_mae"] for seed in cfg["seeds"]]))
    for control in ("PREVIOUS", "SEASONAL"):
        validation[control] = ledger["select"][control]["scores"]["fit"]["fcf_mae"]
    passed = all(v["relative_gain_percent"] >= 100 * cfg["minimum_practical_relative_improvement"] and v["interval_percent"][0] > 0 for v in primary.values())
    save(RUN / "results.json", {"at": utc(), "tables": tables, "primary_comparisons": primary, "frozen_state_comparisons": frozen, "heldout_issuer_comparisons": heldout, "2019_selection": validation, "2019_selected_research_procedure": min(validation, key=validation.get), "primary_JEPA_transfer_criterion_pass": passed, "measurements": ledger, "label": "exploratory next-quarter accounting transfer on current-constituent, modern-vintage admitted panel", "identity_migration_validated": False, "existing_serving_unchanged": True})
    print({"primary_JEPA_transfer_criterion_pass": passed, "primary_comparisons": primary, "full_label_fit_issuer_table": tables["1.0"]["fit"], "2019_selection": validation}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    main()
