"""Matched observable information controls; no neural candidate training."""

from __future__ import annotations

import json

import joblib
import numpy as np
from scipy.linalg import solve
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from .common import CONFIG, RUN, save, sha
from .dataset import TARGETS, View


def read_samples(population, fold):
    with np.load(RUN / population / f"{fold}_samples.npz", allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def date_weights(issues):
    _, inverse, count = np.unique(issues, return_inverse=True, return_counts=True)
    w = 1 / count[inverse]
    return w / w.sum()


def date_mean(values, issues):
    ok = np.isfinite(values)
    if not ok.any():
        return np.nan
    unique, inverse, count = np.unique(
        issues[ok], return_inverse=True, return_counts=True
    )
    return float(np.mean(np.bincount(inverse, weights=values[ok]) / count))


def features(data, mode):
    if mode in ("C", "R"):
        return data[mode].astype(float)
    x = data["C"].copy()
    # Only newly observable presence flags, not their values or publication ages.
    columns = [*range(20, 24), *range(36, 40), 63, 64, *range(115, 119)]
    x[:, columns] = data["R"][:, columns]
    return x.astype(float)


def design(train, others):
    center = np.median(train, 0)
    scale = 1.4826 * np.median(abs(train - center), 0)
    # Presence indicators usually have MAD zero despite genuine variation.
    # Retain those channels with a fit-only standard-deviation fallback.
    fallback = np.std(train, 0)
    scale = np.where(scale > 1e-8, scale, fallback)
    keep = np.isfinite(scale) & (scale > 1e-8)
    scale = scale[keep]

    def apply(x):
        return np.c_[
            np.ones(len(x)), ((x[:, keep] - center[keep]) / scale).clip(-10, 10)
        ]

    return (
        apply(train),
        [apply(x) for x in others],
        {"center": center, "keep": keep, "scale": scale},
    )


def ridge_target(
    x, y, issues, validation_x, validation_y, validation_issues, penalties
):
    train = np.isfinite(y)
    valid = np.isfinite(validation_y)
    if train.sum() < 100 or valid.sum() < 20:
        return None
    w = date_weights(issues[train])
    z = x[train]
    yy = y[train]
    gram = z.T @ (w[:, None] * z)
    rhs = z.T @ (w * yy)
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    best = None
    for alpha in penalties:
        coef = solve(gram + alpha * penalty, rhs, assume_a="pos")
        error = date_mean(
            (validation_x[valid] @ coef - validation_y[valid]) ** 2,
            validation_issues[valid],
        )
        if best is None or error < best[0]:
            best = (error, alpha, coef)
    return best


def normalized_targets(data):
    result = data["targets"].copy()
    anchor = np.nan_to_num(data["beta"])
    result[:, 5:] -= anchor
    return result


def score_predictions(prediction, data, mask, target_scale):
    out = {}
    for k, name in enumerate(TARGETS):
        good = mask & np.isfinite(data["targets"][:, k]) & np.isfinite(prediction[:, k])
        pred, truth = prediction[good, k], data["targets"][good, k]
        issue = data["issue"][good]
        error = pred - truth
        metrics = {
            "rows": int(good.sum()),
            "dates": int(len(np.unique(issue))),
            "normalized_mse": date_mean((error / target_scale[k]) ** 2, issue),
            "mae": date_mean(abs(error), issue),
        }
        ranks = []
        for date in np.unique(issue):
            take = issue == date
            if (
                take.sum() >= 10
                and np.std(pred[take]) > 1e-12
                and np.std(truth[take]) > 1e-12
            ):
                ranks.append(float(spearmanr(pred[take], truth[take]).statistic))
        metrics["cross_sectional_rankic"] = float(np.nanmean(ranks)) if ranks else None
        if k >= 5:
            prior = np.asarray(data["beta"][good, k - 5], float)
            values = []
            for date in np.unique(issue):
                take = (issue == date) & np.isfinite(prior)
                if (
                    take.sum() >= 10
                    and np.std(pred[take] - prior[take]) > 1e-12
                    and np.std(truth[take] - prior[take]) > 1e-12
                ):
                    values.append(
                        float(
                            spearmanr(
                                pred[take] - prior[take], truth[take] - prior[take]
                            ).statistic
                        )
                    )
            metrics["within_issuer_change_rankic_cross_sectionally_scored"] = (
                float(np.nanmean(values)) if values else None
            )
            metrics["change_evaluation_prior_observed_rows"] = int(
                np.isfinite(prior).sum()
            )
        out[name] = metrics
    return out


def conditional_score(beta, data, mask):
    f = data["future_factors"]
    r = data["future_returns"]
    sigma = data["risk"]
    mean = np.einsum("ntf,nf->nt", np.nan_to_num(f), beta)
    valid = np.isfinite(r) & np.isfinite(f).all(2)
    err = (r - mean) / sigma[:, None]
    n = valid.sum(1)
    mse = np.divide(
        np.where(valid, err * err, 0).sum(1),
        n,
        out=np.full(len(n), np.nan),
        where=n >= 16,
    )
    # Normalizing terms cancel in paired comparisons: retain standardized Student-7 log penalty.
    nll = np.divide(
        np.where(valid, 4 * np.log1p(err * err / 5) + np.log(sigma[:, None]), 0).sum(1),
        n,
        out=np.full(len(n), np.nan),
        where=n >= 16,
    )
    return {
        "rows": int((mask & np.isfinite(mse)).sum()),
        "normalized_squared_error": date_mean(mse[mask], data["issue"][mask]),
        "student_nll_without_shared_constant": date_mean(
            nll[mask], data["issue"][mask]
        ),
    }


def physical_baseline(data):
    p = np.zeros_like(data["targets"])
    p[:, 5:] = np.nan_to_num(data["beta"])
    return p


def dated_coefficients(view, data):
    result = {
        name: np.nan_to_num(data["beta"]).copy()
        for name in ("DISCOUNTED252", "RECENT_SHRINK25")
    }
    parts = {int(ids[-1]): int(ids[0]) for ids in view.parts}
    for issue in np.unique(data["issue"]):
        issue = int(issue)
        take = data["issue"] == issue
        assets = data["asset"][take]
        first = next(v for k, v in parts.items() if k >= issue)

        def estimate(length, half_life, minimum):
            start = max(first, issue - length)
            f = np.asarray(view.arrays["context"][start:issue, :3], float)
            r = np.asarray(view.arrays["stock"][start:issue, assets, 0], float)
            valid = np.isfinite(r) & np.isfinite(f).all(1)[:, None]
            raw_weights = (
                np.ones(len(f))
                if half_life is None
                else np.exp2(-np.arange(len(f) - 1, -1, -1) / half_life)
            )
            w = raw_weights[:, None] * valid
            sw = w.sum(0)
            x = np.nan_to_num(f)
            y = np.nan_to_num(r)
            mx = np.einsum("ln,lf->nf", w, x) / np.maximum(sw[:, None], 1e-15)
            my = (w * y).sum(0) / np.maximum(sw, 1e-15)
            gram = (
                np.einsum("ln,li,lj->nij", w, x, x)
                - sw[:, None, None] * mx[:, :, None] * mx[:, None, :]
            )
            rhs = np.einsum("ln,lf,ln->nf", w, x, y) - sw[:, None] * mx * my[:, None]
            diag = np.diagonal(gram, axis1=1, axis2=2)
            accepted = (valid.sum(0) >= minimum) & (diag.min(1) > 1e-12)
            answer = np.full((len(assets), 3), np.nan)
            if accepted.any():
                g = gram[accepted] + 0.05 * np.eye(3)[None] * diag[accepted, None]
                answer[accepted] = np.linalg.solve(g, rhs[accepted, ..., None])[..., 0]
            return answer

        discounted = estimate(252, 63, 80)
        recent = estimate(60, None, 48)
        old = np.nan_to_num(data["beta"][take])
        result["DISCOUNTED252"][take] = np.where(
            np.isfinite(discounted).all(1)[:, None], discounted, old
        )
        result["RECENT_SHRINK25"][take] = np.where(
            np.isfinite(recent).all(1)[:, None], old + 0.25 * (recent - old), old
        )
    return result


def run(population):
    view = View(population)
    view.normalization = json.loads((view.path / "normalization.json").read_text())
    config = json.loads(CONFIG.read_text())
    samples = {f: read_samples(population, f) for f in view.folds}
    fit = samples["fit"]
    selection = samples["select"]
    fit_mask = view.fit[fit["asset"]] & view.canonical[fit["asset"]]
    select_mask = view.fit[selection["asset"]] & view.canonical[selection["asset"]]
    fit_y = normalized_targets(fit)[fit_mask]
    selection_y = normalized_targets(selection)[select_mask]
    mean = np.nanmean(fit_y, axis=0)
    scale = np.nanstd(fit_y, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1)
    target_center = np.nanmean(fit["targets"][fit_mask], 0)
    target_scale = np.nanstd(fit["targets"][fit_mask], 0)
    target_scale = np.where(
        np.isfinite(target_scale) & (target_scale > 1e-8), target_scale, 1
    )
    save(
        f"{population}/target_normalization.json",
        {
            "center": mean,
            "scale": scale,
            "absolute_target_center": target_center,
            "absolute_target_scale": target_scale,
            "beta_training_target": "future level minus known current anchor; zero anchor when unavailable, with separate change-support reporting",
        },
    )
    output = {
        "population": population,
        "models": {},
        "selection_budget": "same fixed ridge grid per target; tree fixed in advance",
        "support": "same canonical issuer/date/target masks across C/R; missing richer fields imputed with flags",
        "fit_ciks": sorted(set(view.ciks[view.fit])),
    }
    artifacts = RUN / population / "control_models"
    artifacts.mkdir(exist_ok=True)
    all_predictions = {}
    for mode in ("C", "C_PLUS_R_MASKS", "R"):
        train_x = features(fit, mode)[fit_mask]
        other_folds = list(view.folds)
        train_x, all_x, transform = design(
            train_x, [features(samples[f], mode) for f in other_folds]
        )
        arrays = dict(zip(other_folds, all_x, strict=True))
        validation = arrays["select"][select_mask]
        predictions = {
            kind: {f: np.full_like(samples[f]["targets"], np.nan) for f in view.folds}
            for kind in ("ridge", "tree")
        }
        choices = {}
        models = {}
        for k, name in enumerate(TARGETS):
            y = (fit_y[:, k] - mean[k]) / scale[k]
            val_y = (selection_y[:, k] - mean[k]) / scale[k]
            ridge = ridge_target(
                train_x,
                y,
                fit["issue"][fit_mask],
                validation,
                val_y,
                selection["issue"][select_mask],
                config["ridge_penalties"],
            )
            if ridge is None:
                continue
            _, alpha, coefficient = ridge
            choices[name] = alpha
            good = np.isfinite(y)
            spec = config["tree"]
            tree = HistGradientBoostingRegressor(
                early_stopping=False,
                max_iter=spec["max_iter"],
                max_leaf_nodes=spec["max_leaf_nodes"],
                learning_rate=spec["learning_rate"],
                l2_regularization=spec["l2_regularization"],
                random_state=spec["seed"],
            )
            weights = date_weights(fit["issue"][fit_mask][good])
            weights *= len(weights)
            tree.fit(train_x[good, 1:], y[good], sample_weight=weights)
            models[name] = {"ridge": coefficient, "tree": tree}
            for fold in view.folds:
                predictions["ridge"][fold][:, k] = (arrays[fold] @ coefficient) * scale[
                    k
                ] + mean[k]
                predictions["tree"][fold][:, k] = (
                    tree.predict(arrays[fold][:, 1:]) * scale[k] + mean[k]
                )
                if k >= 5:
                    for kind in predictions:
                        predictions[kind][fold][:, k] += np.nan_to_num(
                            samples[fold]["beta"][:, k - 5]
                        )
        joblib.dump(
            {
                "input_transform": transform,
                "targets": models,
                "mean": mean,
                "scale": scale,
            },
            artifacts / f"{mode}.joblib",
        )
        for kind, pred in predictions.items():
            name = mode + "_" + kind
            all_predictions[name] = pred
            output["models"][name] = {
                "selected_penalties": choices if kind == "ridge" else None,
                "folds": {},
            }
            for fold in view.folds:
                data = samples[fold]
                output["models"][name]["folds"][fold] = {}
                for group in np.unique(view.split):
                    mask = (view.split[data["asset"]] == group) & view.canonical[
                        data["asset"]
                    ]
                    output["models"][name]["folds"][fold][group] = {
                        "observable": score_predictions(
                            pred[fold], data, mask, target_scale
                        ),
                        "conditional_response": conditional_score(
                            pred[fold][:, 5:], data, mask
                        ),
                    }
        print(
            {
                "observable_controls": population,
                "mode": mode,
                "fit_rows": int(fit_mask.sum()),
                "complete": True,
            },
            flush=True,
        )
    for fold, data in samples.items():
        baseline = physical_baseline(data)
        # Trailing observed risk is an explicit physical comparator, not a fitted risk head.
        last_std = (
            data["C"][:, 1] * view.normalization["stock"]["scale"][1]
            + view.normalization["stock"]["center"][1]
        )
        baseline[:, 3] = np.log(np.maximum(last_std, 1e-8))
        baseline[:, 4] = 0
        all_predictions.setdefault("PHYSICAL_CARRY", {})[fold] = baseline
        output.setdefault("physical_baseline", {})[fold] = {}
        for group in np.unique(view.split):
            mask = (view.split[data["asset"]] == group) & view.canonical[data["asset"]]
            output["physical_baseline"][fold][group] = {
                "observable": score_predictions(baseline, data, mask, target_scale),
                "conditional_response": conditional_score(baseline[:, 5:], data, mask),
            }
        for name, coefficients in dated_coefficients(view, data).items():
            pred = baseline.copy()
            pred[:, 5:] = coefficients
            all_predictions.setdefault(name, {})[fold] = pred
            output.setdefault("additional_physical_references", {}).setdefault(
                name, {}
            )[fold] = {}
            for group in np.unique(view.split):
                mask = (view.split[data["asset"]] == group) & view.canonical[
                    data["asset"]
                ]
                output["additional_physical_references"][name][fold][group] = {
                    "observable": score_predictions(pred, data, mask, target_scale),
                    "conditional_response": conditional_score(coefficients, data, mask),
                }
        np.savez_compressed(
            RUN / population / f"{fold}_control_predictions.npz",
            **{n: p[fold] for n, p in all_predictions.items()},
        )
    output["source_samples"] = {
        f: sha(RUN / population / f"{f}_samples.npz") for f in view.folds
    }
    save(f"{population}/observable_controls.json", output)


if __name__ == "__main__":
    for name in ("benchmark", "broad"):
        run(name)
