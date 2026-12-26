"""Accounting persistence and same-information nonlinear statistical controls."""

from __future__ import annotations

import argparse
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .common import CONFIG, RUN, read, save, utc
from .data import Cache, quarter_score, subset
from .learning import assert_contract, quarter_weights, ridge, ridge_predict, setup


def raw_input(data, ids=None):
    ids = np.arange(len(data)) if ids is None else np.asarray(ids)
    return np.c_[data.arrays["summary"][ids], data.arrays["business_context"][ids]]


def add_fcf(flows):
    return np.c_[flows, flows[:, 0] - flows[:, 1]]


def fit(seed, fraction):
    started = time.monotonic()
    assert_contract()
    setup(seed)
    cfg = read(CONFIG)
    train, select = Cache("fit"), Cache("select")
    ids = subset(train, fraction, seed)
    x, val = raw_input(train, ids), raw_input(select)
    assert np.isfinite(x).all() and np.isfinite(val).all()
    y = add_fcf(train.arrays["target"][ids] - train.arrays["baseline"][ids])
    weights = quarter_weights(train.arrays["quarter"][ids])
    mask = select.arrays["role"] == "fit"
    truth = add_fcf(select.arrays["target"])
    baseline = add_fcf(select.arrays["baseline"])
    folder = RUN / "baselines" / f"{seed}_f{round(100 * fraction):03d}"
    folder.mkdir(parents=True, exist_ok=True)
    candidates = []
    for penalty in cfg["ridge_penalties"]:
        fitted = ridge(x, y[:, :2], penalty, weights)
        prediction = add_fcf(ridge_predict(fitted, val)) + baseline
        score = quarter_score(abs(prediction[:, 2] - truth[:, 2]), select.arrays["quarter"], mask)
        candidates.append((score, fitted))
    score, fitted = min(candidates, key=lambda v: v[0])
    save(folder / "ridge.json", {"fit": fitted, "selection_mae": score, "grid": [{"selection_mae": s, "penalty": m["penalty"]} for s, m in candidates]})
    tree_candidates = []
    for leaves in cfg["tree_leaf_options"]:
        models = []
        for j in range(3):
            model = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=.05, max_iter=cfg["tree_max_iter"], max_leaf_nodes=leaves, l2_regularization=cfg["tree_l2"], early_stopping=False, random_state=seed)
            model.fit(x, y[:, j], sample_weight=weights)
            models.append(model)
        prediction = np.stack([m.predict(val) for m in models], -1) + baseline
        score = quarter_score(abs(prediction[:, 2] - truth[:, 2]), select.arrays["quarter"], mask)
        joblib.dump(models, folder / f"trees_leaves_{leaves}.joblib")
        tree_candidates.append((score, leaves, models))
    score, leaves, models = min(tree_candidates, key=lambda v: v[0])
    joblib.dump(models, folder / "trees.joblib")
    save(folder / "tree.json", {"selection_mae": score, "leaves": leaves, "grid": [{"selection_mae": s, "leaves": k} for s, k, _ in tree_candidates], "primary_is_direct_FCF_regression": True})
    save(folder / "completion.json", {"seed": seed, "fraction": fraction, "rows": len(ids), "elapsed_s": time.monotonic() - started, "at": utc(), "neural_optimizer_updates": 0, "child_stopped": True})
    print({"statistical_controls_done": folder.name, "tree_selection_mae": score}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--fraction", required=True, type=float)
    args = parser.parse_args()
    fit(args.seed, args.fraction)
