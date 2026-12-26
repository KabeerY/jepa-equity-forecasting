"""Shared historical marginal Student-t readout, separate from response-risk scoring."""

from __future__ import annotations

import argparse

import numpy as np
from scipy.special import betaln, digamma
from scipy.stats import t

from information_expansion.controls import date_mean, date_weights, read_samples

from .common import CONFIG, RUN, read, save, sha, utc
from .data import source_view

HORIZONS = (1, 5, 20)


def crps_student(y, mu, scale, df):
    """Closed form, scoringRules Student-t formula; scale is scipy's t scale."""
    z = (y - mu) / scale
    constant = (2 * np.sqrt(df) / (df - 1)) * np.exp(
        betaln(0.5, df - 0.5) - 2 * betaln(0.5, df / 2)
    )
    return scale * (
        z * (2 * t.cdf(z, df) - 1)
        + 2 * t.pdf(z, df) * (df + z * z) / (df - 1)
        - constant
    )


def weighted_quantile(values, weights, probability):
    good = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    order = np.argsort(values[good], kind="stable")
    x = values[good][order]
    w = weights[good][order]
    return float(
        x[
            min(
                np.searchsorted(np.cumsum(w), probability * w.sum(), side="left"),
                len(x) - 1,
            )
        ]
    )


def issue_total_rms(view, issue, assets):
    """Pure past-only inference helper; does not access target packets."""
    r = np.asarray(view.arrays["stock"][issue - 125 : issue, assets, 0], float)
    valid = np.isfinite(r)
    weights = np.exp2(-np.arange(124, -1, -1) / 20)[:, None] * valid
    prior = view.normalization["pooled_return_scale"] ** 2
    return np.sqrt(
        (20 * prior + np.where(valid, weights * r * r, 0).sum(0))
        / (20 + weights.sum(0))
    )


def fit_issuer_mask(view, data):
    return view.fit[data["asset"]] & view.canonical[data["asset"]]


def common_df(view, samples, offset):
    data = samples["fit"]
    mask = fit_issuer_mask(view, data)
    choices = {}
    for df in read(CONFIG)["probabilistic_readout"]["df_grid_fit_only"]:
        values = []
        for k, h in enumerate(HORIZONS):
            scale = offset["fit"] * np.sqrt(h) * np.sqrt((df - 2) / df)
            ok = mask & np.isfinite(data["targets"][:, k])
            loss = -t.logpdf(data["targets"][ok, k], df, scale=scale[ok])
            values.append(date_mean(loss, data["issue"][ok]))
        choices[str(df)] = float(np.mean(values))
    selected = min(choices, key=choices.get)
    return int(selected), choices


def calibrate(y, mu, scale, issue, mask, df):
    good = mask & np.isfinite(y) & np.isfinite(mu) & np.isfinite(scale) & (scale > 0)
    ratios = abs(y[good] - mu[good]) / scale[good]
    multiplier = weighted_quantile(ratios, date_weights(issue[good]), 0.8) / t.ppf(
        0.9, df
    )
    return float(np.clip(multiplier, 0.1, 10)), {
        "rows": int(good.sum()),
        "dates": len(np.unique(issue[good])),
        "raw_multiplier": multiplier,
        "clipped_for_numerical_stability": not 0.1 <= multiplier <= 10,
        "lineages": "fit CIKs only; heldouts/protected excluded",
    }


def fit_scale(design, samples, location, offset, view, df):
    result = {}
    scales = {
        fold: np.full((len(d["issue"]), 3), np.nan) for fold, d in samples.items()
    }
    fit, selection = samples["fit"], samples["select"]
    fm = fit_issuer_mask(view, fit)
    vm = fit_issuer_mask(view, selection)
    e_log_abs = 0.5 * (digamma(0.5) - digamma(df / 2) + np.log(df))
    for k, h in enumerate(HORIZONS):
        raw_offset = {
            fold: r * np.sqrt(h) * np.sqrt((df - 2) / df) for fold, r in offset.items()
        }
        residual = abs(fit["targets"][:, k] - location["fit"][:, k]) / raw_offset["fit"]
        target = np.log(np.maximum(residual, 1e-4)) - e_log_abs
        good = fm & np.isfinite(target)
        x = design["fit"][good]
        y = target[good]
        w = date_weights(fit["issue"][good])
        gram = x.T @ (w[:, None] * x)
        rhs = x.T @ (w * y)
        penalty = np.eye(x.shape[1])
        penalty[0, 0] = 0
        best = None
        for alpha in read(CONFIG)["ridge_penalties"]:
            coef = np.linalg.solve(gram + alpha * penalty, rhs)
            scale = raw_offset["select"] * np.exp(
                (design["select"] @ coef).clip(-np.log(10), np.log(10))
            )
            ok = (
                vm
                & np.isfinite(selection["targets"][:, k])
                & np.isfinite(location["select"][:, k])
            )
            score = date_mean(
                -t.logpdf(
                    selection["targets"][ok, k],
                    df,
                    loc=location["select"][ok, k],
                    scale=scale[ok],
                ),
                selection["issue"][ok],
            )
            if best is None or score < best[0]:
                best = (score, alpha, coef)
        score, alpha, coef = best
        for fold in samples:
            scales[fold][:, k] = raw_offset[fold] * np.exp(
                (design[fold] @ coef).clip(-np.log(10), np.log(10))
            )
        result[str(h)] = {
            "coefficient": coef,
            "alpha": alpha,
            "selection_raw_nll": score,
            "scale_adjustment_clip_log": float(np.log(10)),
            "log_abs_t_expectation": e_log_abs,
        }
    return scales, result


def score_rows(y, mu, scale, df):
    q = t.ppf(0.9, df)
    prob = t.cdf(mu / scale, df)
    return {
        "nll": -t.logpdf(y, df, loc=mu, scale=scale),
        "crps": crps_student(y, mu, scale, df),
        "coverage80": (abs(y - mu) <= q * scale).astype(float),
        "width80": 2 * q * scale,
        "direction_brier": (prob - (y > 0)) ** 2,
        "direction_accuracy": ((mu > 0) == (y > 0)).astype(float),
        "point_mae": abs(y - mu),
        "point_mse": (y - mu) ** 2,
    }


def score_folds(samples, locations, raw_scales, multiplier, df, view):
    output = {}
    for fold, data in samples.items():
        output[fold] = {}
        for group in np.unique(view.split):
            take = (view.split[data["asset"]] == group) & view.canonical[data["asset"]]
            output[fold][group] = {}
            for k, h in enumerate(HORIZONS):
                values = {}
                for label, scale in (
                    ("raw", raw_scales[fold][:, k]),
                    ("calibrated", raw_scales[fold][:, k] * multiplier[k]),
                ):
                    good = (
                        take
                        & np.isfinite(data["targets"][:, k])
                        & np.isfinite(locations[fold][:, k])
                        & np.isfinite(scale)
                    )
                    metrics = score_rows(
                        data["targets"][good, k],
                        locations[fold][good, k],
                        scale[good],
                        df,
                    )
                    values[label] = {
                        name: date_mean(val, data["issue"][good])
                        for name, val in metrics.items()
                    }
                    values[label]["rows"] = int(good.sum())
                    values[label]["dates"] = len(np.unique(data["issue"][good]))
                output[fold][group][str(h)] = values
    return output


def parent_readout(parent, view, samples, offset, df):
    path = RUN / "parents" / parent
    assert read(path / "complete.json")["status"] == "complete"
    destination = RUN / "probability" / parent
    destination.mkdir(parents=True, exist_ok=True)
    head = read(path / "head_repair.json")
    design = {}
    location = {}
    for fold in samples:
        with np.load(path / f"{fold}_outputs.npz", allow_pickle=False) as z:
            state = z["state"]
        design[fold] = np.c_[
            np.ones(len(state)),
            ((state - head["input_mean"]) / head["input_scale"]).clip(-10, 10),
        ]
        with np.load(path / f"{fold}_head_repair.npz", allow_pickle=False) as z:
            location[fold] = z["observable"][:, :3]
    scale, models = fit_scale(design, samples, location, offset, view, df)
    cal = samples["calibrate"]
    cm = fit_issuer_mask(view, cal)
    multipliers = []
    calibration = {}
    for k, h in enumerate(HORIZONS):
        value, details = calibrate(
            cal["targets"][:, k],
            location["calibrate"][:, k],
            scale["calibrate"][:, k],
            cal["issue"],
            cm,
            df,
        )
        multipliers.append(value)
        calibration[str(h)] = {"multiplier": value, **details}
    spec = {
        "parent": parent,
        "df": df,
        "location": "matched frozen-state ridge repair, targets return1/5/20",
        "scale_models": models,
        "calibration": calibration,
        "scale_offset": "issue-only total EWMA RMS times sqrt(h)*sqrt((df-2)/df)",
        "state_transform": {k: head[k] for k in ("input_mean", "input_scale")},
        "location_head_sha256": sha(path / "head_repair.json"),
        "checkpoint_receipt": read(path / "selected.json"),
        "unbounded_support_student_t_approximation": True,
        "joint_path_or_copula": False,
    }
    save(destination / "readout.json", spec)
    for fold in samples:
        np.savez_compressed(
            destination / f"{fold}_distributions.npz",
            location=location[fold],
            raw_scale=scale[fold],
            calibrated_scale=scale[fold] * np.asarray(multipliers),
            issue=samples[fold]["issue"],
            asset=samples[fold]["asset"],
        )
    scores = score_folds(samples, location, scale, multipliers, df, view)
    save(destination / "scores.json", scores)
    save(
        destination / "complete.json",
        {
            "status": "complete",
            "source_sha256": sha(__file__),
            "df": df,
            "neural_updates": 0,
            "at_utc": utc(),
        },
    )
    print({"probability_readout": parent, "complete": True}, flush=True)
    return scores


def reference_readout(name, view, samples, offset, df):
    destination = RUN / "probability" / name
    destination.mkdir(parents=True, exist_ok=True)
    location = {}
    for fold, data in samples.items():
        if name == "ZERO_EWMA":
            location[fold] = np.zeros((len(data["issue"]), 3))
        else:
            with np.load(
                RUN / "baselines" / f"{fold}_predictions.npz", allow_pickle=False
            ) as z:
                location[fold] = z["FACTOR_MEAN"][:, :3]
    design = {f: np.ones((len(d["issue"]), 1)) for f, d in samples.items()}
    scales, models = fit_scale(design, samples, location, offset, view, df)
    cm = fit_issuer_mask(view, samples["calibrate"])
    multipliers = []
    calibration = {}
    for k, h in enumerate(HORIZONS):
        value, details = calibrate(
            samples["calibrate"]["targets"][:, k],
            location["calibrate"][:, k],
            scales["calibrate"][:, k],
            samples["calibrate"]["issue"],
            cm,
            df,
        )
        multipliers.append(value)
        calibration[str(h)] = {"multiplier": value, **details}
    save(
        destination / "readout.json",
        {
            "reference": name,
            "df": df,
            "scale_models": models,
            "calibration": calibration,
        },
    )
    for fold in samples:
        np.savez_compressed(
            destination / f"{fold}_distributions.npz",
            location=location[fold],
            raw_scale=scales[fold],
            calibrated_scale=scales[fold] * np.asarray(multipliers),
            issue=samples[fold]["issue"],
            asset=samples[fold]["asset"],
        )
    scores = score_folds(samples, location, scales, multipliers, df, view)
    save(destination / "scores.json", scores)
    save(
        destination / "complete.json",
        {
            "status": "complete",
            "source_sha256": sha(__file__),
            "df": df,
            "at_utc": utc(),
        },
    )
    return scores


def main(only=None):
    path = RUN / "probability"
    path.mkdir(exist_ok=True)
    config = read(CONFIG)
    view = source_view()
    samples = {f: read_samples("broad", f) for f in view.folds}
    offset = {}
    for fold in samples:
        with np.load(RUN / "future" / f"{fold}.npz", allow_pickle=False) as z:
            offset[fold] = z["issue_total_ewma_rms"]
    if not (path / "stage_contract.json").exists():
        df, choices = common_df(view, samples, offset)
        save(
            path / "stage_contract.json",
            {
                "at_utc": utc(),
                "source_sha256": sha(__file__),
                "common_df": df,
                "df_fit_reference_nll": choices,
                "df_selected_on": "fit-only zero-return/EWMA reference; same value for every parent and horizon",
                "location_spec": "predeclared matched frozen-state ridge location",
                "scale_clip": "log adjustment +-log10",
                "calibration_fit_issuers_only": True,
                "neural_updates": 0,
                "crps_primary_reference": "https://scoringrules.readthedocs.io/en/latest/forecast_dists.html#student-s-t-distribution",
            },
        )
    contract = read(path / "stage_contract.json")
    assert contract["source_sha256"] == sha(__file__)
    df = contract["common_df"]
    names = (
        [only]
        if only
        else [f"{cell}_{seed}" for seed in config["seeds"] for cell in config["cells"]]
    )
    for name in names:
        if (path / name / "complete.json").exists():
            continue
        parent_readout(name, view, samples, offset, df)
    if not only:
        for name in ("ZERO_EWMA", "FACTOR_EWMA"):
            if not (path / name / "complete.json").exists():
                reference_readout(name, view, samples, offset, df)
        save(
            path / "complete.json",
            {
                "status": "complete",
                "parent_readouts": 30,
                "references": 2,
                "df": df,
                "at_utc": utc(),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent")
    args = parser.parse_args()
    main(args.parent)
