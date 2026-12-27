"""Declared same-source statistical, ridge/PCA and four-grid tree controls."""

from __future__ import annotations

import fcntl
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .assessment import auxiliary_from_readout, score
from .common import CONFIG, RUN, read, save, sha, utc
from .features import raw_cache, readout_parameters, targets
from .readouts import Design, predict_score, ridge_candidates, ridge_predict


def atomic_dump(value, path):
    temporary = path.with_suffix(".tmp.joblib")
    joblib.dump(value, temporary, compress=3)
    temporary.replace(path)


def zero_prediction(data, arithmetic_zero=False):
    normal = read(RUN / "target_normalization.json")
    sigma = np.asarray(data.data["sigma_daily"])
    scale = sigma[:, None] * np.sqrt([1, 5, 20])
    mean = -0.5 * scale**2 if arithmetic_zero else np.zeros_like(scale)
    condition = np.asarray(data.data["condition"][:, 2, :3])
    response = (
        np.asarray(data.data["beta"])
        * condition
        * np.asarray(data.data["factor_rms"])
        * np.sqrt(20)
    ).sum(-1)
    aux = np.column_stack(
        (
            response,
            np.log(sigma) + normal["risk"]["center"],
            np.full(len(data), normal["activity"]["center"]),
        )
    )
    return (
        np.ones((*mean.shape, 1), np.float32),
        mean[..., None].astype(np.float32),
        scale[..., None].astype(np.float32),
    ), aux


def factor_cache(source):
    folder = RUN / "classical/physical"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        return {
            name: np.load(folder / (name + ".npy"), mmap_mode="r")
            for name in ("discounted_beta", "discounted_residual", "factor_covariance")
        }
    raw = np.asarray(source.arrays["stock"][..., 0], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        returns = np.log1p(raw)
    drivers = np.asarray(source.arrays["log_drivers"], float)
    t_count, names = returns.shape
    beta = np.zeros((t_count, names, 3), np.float32)
    residual = np.full((t_count, names), 0.02, np.float32)
    covariance = np.zeros((t_count, 3, 3), np.float32)
    eye = np.eye(3)
    for part in source.parts:
        weight = np.zeros(names)
        sx, sxx, sxy = (
            np.zeros((names, 3)),
            np.zeros((names, 3, 3)),
            np.zeros((names, 3)),
        )
        sy, syy = np.zeros(names), np.zeros(names)
        fc, fw = np.eye(3) * 5 * 0.01**2, 5.0
        fm = np.zeros(3)
        for t in part:
            x = drivers[t]
            if not np.isfinite(x).all():
                continue
            fc, fm, fw = 0.97 * fc + np.outer(x, x), 0.97 * fm + x, 0.97 * fw + 1
            covariance[t] = fc / fw - np.outer(fm / fw, fm / fw)
            valid = np.isfinite(returns[t])
            y = np.where(valid, returns[t], 0)
            weight = 0.97 * weight + valid
            sx, sxx = (
                0.97 * sx + valid[:, None] * x,
                0.97 * sxx + valid[:, None, None] * np.outer(x, x),
            )
            sy, syy, sxy = (
                0.97 * sy + y,
                0.97 * syy + y * y,
                0.97 * sxy + y[:, None] * x,
            )
            w = np.maximum(weight, 1e-6)
            mx, my = sx / w[:, None], sy / w
            cxx = sxx / w[:, None, None] - mx[:, :, None] * mx[:, None, :]
            cxy = sxy / w[:, None] - mx * my[:, None]
            diagonal = np.maximum(np.diagonal(cxx, axis1=1, axis2=2), 1e-8)
            b = np.linalg.solve(
                cxx + 0.05 * diagonal[:, :, None] * eye, cxy[..., None]
            )[..., 0]
            b[weight < 15] = 0
            beta[t] = b
            variance = (
                syy / w
                - my * my
                - 2 * (b * cxy).sum(-1)
                + np.einsum("bi,bij,bj->b", b, cxx, b)
            )
            residual[t] = np.sqrt(np.maximum(variance, 1e-8))
    arrays = {
        "discounted_beta": beta,
        "discounted_residual": residual,
        "factor_covariance": covariance,
    }
    for name, array in arrays.items():
        np.save(folder / (name + ".npy"), array)
    save(
        folder / "complete.json",
        {
            "at": utc(),
            "forgetting": 0.97,
            "diagonal_ridge": 0.05,
            "causal": True,
            "reset_at_reserved_gap": True,
        },
    )
    return arrays


def factor_prediction(data, cache, kind):
    t, a = np.asarray(data.data["issue"]), np.asarray(data.data["asset"])
    rolling = np.asarray(data.data["beta"])
    discounted = np.asarray(cache["discounted_beta"][t, a])
    beta = (
        rolling
        if kind == "rolling"
        else discounted
        if kind == "discounted"
        else 0.5 * rolling + 0.5 * discounted
    )
    sigma = np.asarray(data.data["sigma_daily"])
    old_residual = np.exp(np.asarray(data.raw_prior[t, a, 1]))
    old_residual = np.where(np.isfinite(old_residual), old_residual, sigma)
    noise = (
        old_residual
        if kind == "rolling"
        else np.asarray(cache["discounted_residual"][t, a])
    )
    variance = (
        np.einsum("bi,bij,bj->b", beta, cache["factor_covariance"][t], beta) + noise**2
    )
    total = np.sqrt(np.maximum(variance, 1e-8))
    scale = np.clip(total[:, None] * np.sqrt([1, 5, 20]), 1e-5, 3)
    response = (
        beta
        * np.asarray(data.data["condition"][:, 2, :3])
        * np.asarray(data.data["factor_rms"])
        * np.sqrt(20)
    ).sum(-1)
    normal = read(RUN / "target_normalization.json")
    aux = np.column_stack(
        (response, np.log(total), np.full(len(data), normal["activity"]["center"]))
    )
    return (
        np.ones((*scale.shape, 1), np.float32),
        np.zeros((*scale.shape, 1), np.float32),
        scale[..., None].astype(np.float32),
    ), aux


def tree_fit(fit_data, selection, fit_raw, select_raw):
    cfg = read(CONFIG)
    folder = RUN / "classical/trees"
    folder.mkdir(parents=True, exist_ok=True)
    y, masks, weights = targets(fit_data)
    ids_fit = fit_data.data["role"] == "fit"
    models, records = [], []
    for k, config in enumerate(cfg["tree_configurations"]):
        tasks = []
        for task in range(6):
            path = folder / f"configuration_{k}_task_{task}.joblib"
            if path.exists():
                model = joblib.load(path)
            else:
                rows = np.flatnonzero(ids_fit & masks[:, task])
                x = np.asarray(fit_raw[rows])
                if task == 5:
                    x = np.column_stack((x, fit_data.data["condition"][rows, 2]))
                start = time.monotonic()
                model = HistGradientBoostingRegressor(
                    loss="squared_error",
                    max_iter=cfg["tree_iterations"],
                    learning_rate=cfg["tree_learning_rate"],
                    max_leaf_nodes=config["leaves"],
                    l2_regularization=config["l2"],
                    min_samples_leaf=100,
                    early_stopping=False,
                    random_state=161160,
                )
                model.fit(x, y[rows, task], sample_weight=weights[rows, task])
                atomic_dump(model, path)
                save(
                    path.with_suffix(".json"),
                    {
                        "at": utc(),
                        "configuration": config,
                        "task": task,
                        "fit_rows": len(rows),
                        "iterations": cfg["tree_iterations"],
                        "seconds": time.monotonic() - start,
                        "random_internal_validation": False,
                    },
                )
                print(
                    {
                        "classical_tree": k,
                        "task": task,
                        "rows": len(rows),
                        "complete": True,
                    },
                    flush=True,
                )
            tasks.append(model)
        prediction = tree_predict(tasks, selection, select_raw)
        report, _ = predict_score(prediction, selection)
        models.append(tasks)
        records.append(
            {"name": f"TREE_{k}", "configuration": config, "validation": report}
        )
    save(folder / "validation.json", records)
    return models, records


def tree_predict(models, data, raw):
    prediction = np.empty((len(data), 6), np.float32)
    for task, model in enumerate(models):
        for first in range(0, len(data), 8192):
            rows = np.arange(first, min(first + 8192, len(data)))
            x = np.asarray(raw[rows])
            if task == 5:
                x = np.column_stack((x, data.data["condition"][rows, 2]))
            prediction[rows, task] = model.predict(x)
    return prediction


def pca_fit(data, raw, rank=32):
    ids = np.flatnonzero(data.data["role"] == "fit")
    p = raw.shape[1] - 13
    sx, xx, total = np.zeros(p), np.zeros((p, p)), 0.0
    for first in range(0, len(ids), 4096):
        rows = ids[first : first + 4096]
        x = np.asarray(raw[rows, 13:], float)
        weights = np.asarray(data.data["date_weight"][rows], float)
        sx += (x * weights[:, None]).sum(0)
        xx += x.T @ (x * weights[:, None])
        total += weights.sum()
    mean = sx / total
    values, vectors = np.linalg.eigh(xx / total - np.outer(mean, mean))
    order = np.argsort(values)[::-1][:rank]
    return {
        "mean": mean.astype(np.float32),
        "components": vectors[:, order].astype(np.float32),
        "rank": rank,
    }


def pca_transform(model, raw):
    # Retain the physical prior block, identically exposed to every readout.
    return np.column_stack(
        (raw[:, :13], (raw[:, 13:] - model["mean"]) @ model["components"])
    ).astype(np.float32)


def fit_controls(fit_data, selection):
    folder = RUN / "classical"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "fit.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _fit_controls(fit_data, selection)


def _fit_controls(fit_data, selection):
    folder = RUN / "classical"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "controls.joblib"
    if path.exists():
        payload = joblib.load(path)
        assert payload["view"] == fit_data.view
        assert payload["data_manifest_sha256"] == sha(RUN / "data_manifest.json")
        return payload
    raw_fit, raw_select = raw_cache(fit_data), raw_cache(selection)
    cache = factor_cache(fit_data.source)
    records = []
    for name in (
        "ZERO_LOG_EWMA",
        "ZERO_ARITHMETIC_EWMA",
        "FACTOR_ROLLING",
        "FACTOR_DISCOUNTED",
        "FACTOR_SHRUNK",
    ):
        parameters, aux = (
            zero_prediction(selection, name == "ZERO_ARITHMETIC_EWMA")
            if name.startswith("ZERO")
            else factor_prediction(selection, cache, name.split("_")[1].lower())
        )
        report, _ = score(parameters, aux, selection, "issuer_validation")
        records.append({"name": name, "validation": report})
    pca_path = folder / "pca.joblib"
    if pca_path.exists():
        pca = joblib.load(pca_path)
    else:
        pca = pca_fit(fit_data, raw_fit)
        atomic_dump(pca, pca_path)
    pca_fit_x, pca_select_x = (
        pca_transform(pca, raw_fit),
        pca_transform(pca, raw_select),
    )
    ridges = {}
    for name, train_x, validation_x in (
        ("RIDGE", raw_fit, raw_select),
        ("PCA_RIDGE", pca_fit_x, pca_select_x),
    ):
        ridge_path = folder / (name + "_candidates.joblib")
        if ridge_path.exists():
            candidates = joblib.load(ridge_path)
        else:
            candidates = ridge_candidates(Design(train_x), fit_data)
            atomic_dump(candidates, ridge_path)
        ridges[name] = candidates
        for j, candidate in enumerate(candidates):
            prediction = ridge_predict(candidate, Design(validation_x), selection)
            report, _ = predict_score(prediction, selection)
            records.append(
                {
                    "name": f"{name}_{j}",
                    "penalty": candidate["penalty"],
                    "validation": report,
                }
            )
    trees, tree_records = tree_fit(fit_data, selection, raw_fit, raw_select)
    records.extend(tree_records)
    from .ipca import fit_controls as fit_ipca

    ipca, ipca_records = fit_ipca(fit_data, selection)
    records.extend(ipca_records)
    payload = {
        "records": records,
        "ridge": ridges,
        "pca": pca,
        "trees": trees,
        "ipca": ipca,
        "view": fit_data.view,
        "bounded_grids": True,
        "selection_fold": "2019 issuer_validation",
        "data_manifest_sha256": sha(RUN / "data_manifest.json"),
    }
    atomic_dump(payload, path)
    save(folder / "validation.json", records)
    return payload


def predict_control(payload, name, data):
    if name.startswith("ZERO"):
        return zero_prediction(data, name == "ZERO_ARITHMETIC_EWMA")
    if name.startswith("FACTOR"):
        return factor_prediction(
            data, factor_cache(data.source), name.split("_")[1].lower()
        )
    raw = raw_cache(data)
    if name.startswith("TREE"):
        prediction = tree_predict(payload["trees"][int(name.split("_")[-1])], data, raw)
    elif name.startswith("IPCA"):
        from .ipca import predict

        return predict(payload["ipca"][int(name.split("_")[-1])], data)
    else:
        family, index = name.rsplit("_", 1)
        x = pca_transform(payload["pca"], raw) if family == "PCA_RIDGE" else raw
        prediction = ridge_predict(
            payload["ridge"][family][int(index)], Design(x), data
        )
    return readout_parameters(prediction, data), auxiliary_from_readout(
        prediction, data
    )
