"""Small stronger same-clock risk/activity references, specified before fitting."""

from __future__ import annotations

import numpy as np

from information_expansion.common import RUN as BASE
from information_expansion.controls import design, read_samples, ridge_target

from .common import CONFIG, PROJECT, RUN, read, save, sha, utc
from .data import source_view


def summaries(view, data):
    rows = len(data["issue"])
    rms = np.full((rows, 4), np.nan)
    activity = np.full((rows, 6), np.nan)
    for issue in np.unique(data["issue"]):
        issue = int(issue)
        ids = np.flatnonzero(data["issue"] == issue)
        assets = data["asset"][ids]
        r = np.asarray(view.arrays["stock"][issue - 126 : issue, assets, 0], float)
        v = np.asarray(
            view.arrays["comparable_volume"][issue - 126 : issue, assets], float
        )
        for k, length in enumerate((1, 5, 20, 60)):
            sample = r[-length:]
            count = np.isfinite(sample).sum(0)
            val = np.sqrt(
                np.divide(
                    np.nansum(sample**2, 0),
                    count,
                    out=np.full(len(ids), np.nan),
                    where=count >= max(1, int(np.ceil(0.8 * length))),
                )
            )
            rms[ids, k] = np.log(np.maximum(val, 1e-8))
        means = {}
        for length in (5, 20, 60):
            sample = v[-length:]
            count = np.isfinite(sample).sum(0)
            means[length] = np.divide(
                np.nansum(sample, 0),
                count,
                out=np.full(len(ids), np.nan),
                where=count >= int(np.ceil(0.8 * length)),
            )
        last = v[-1]
        logvol = np.where(v[-20:] > 0, np.log(v[-20:]), np.nan)
        count = np.isfinite(logvol).sum(0)
        avg = np.divide(
            np.nansum(logvol, 0), count, out=np.zeros(len(ids)), where=count > 0
        )
        var = np.divide(
            np.nansum((logvol - avg) ** 2, 0),
            count,
            out=np.full(len(ids), np.nan),
            where=count >= 16,
        )
        ranges = np.asarray(view.arrays["stock"][issue - 20 : issue, assets, 2], float)
        range_count = np.isfinite(ranges).sum(0)
        range_mean = np.divide(
            np.nansum(ranges, 0),
            range_count,
            out=np.full(len(ids), np.nan),
            where=range_count >= 16,
        )
        activity[ids] = np.c_[
            np.log(last / means[20]),
            np.log(means[5] / means[20]),
            np.log(means[20] / means[60]),
            np.sqrt(var),
            rms[ids, 2],
            np.log1p(range_mean),
        ]
    har = np.c_[np.nan_to_num(rms), np.isfinite(rms).astype(float)]
    persistence = np.c_[np.nan_to_num(activity), np.isfinite(activity).astype(float)]
    return {"har": har, "activity": persistence, "log_rms20": rms[:, 2]}


def fit_scalar(name, k, features, samples, view):
    fit, select = samples["fit"], samples["select"]
    fm = view.fit[fit["asset"]] & view.canonical[fit["asset"]]
    vm = view.fit[select["asset"]] & view.canonical[select["asset"]]
    folds = list(samples)
    x, others, transform = design(
        features["fit"][name][fm], [features[f][name] for f in folds]
    )
    arrays = dict(zip(folds, others, strict=True))
    target = fit["targets"][fm, k]
    mean = np.nanmean(target)
    scale = max(np.nanstd(target), 1e-6)
    value = ridge_target(
        x,
        (target - mean) / scale,
        fit["issue"][fm],
        arrays["select"][vm],
        (select["targets"][vm, k] - mean) / scale,
        select["issue"][vm],
        read(CONFIG)["ridge_penalties"],
    )
    assert value is not None
    score, alpha, coef = value
    outputs = {f: (z @ coef) * scale + mean for f, z in arrays.items()}
    return outputs, {
        "input_transform": transform,
        "target_mean": mean,
        "target_scale": scale,
        "coefficient": coef,
        "alpha": alpha,
        "2019_selection_mse_normalized": score,
    }


def main():
    path = RUN / "baselines"
    path.mkdir(parents=True, exist_ok=True)
    save(
        path / "prefit_contract.json",
        {
            "at_utc": utc(),
            "source_sha256": sha(__file__),
            "protocol_sha256": sha(
                PROJECT / "docs/proposals/2026-11-14-behavior-completion/PROTOCOL.md"
            ),
            "specification": "RMS_EWMA20, RMS_CARRY20, HAR(1/5/20/60), six-feature activity persistence, zero and historical-beta times fit-only mean-factor returns",
            "fit_issuer_labels_only": True,
            "selection_2019_fit_issuers_only": True,
            "late_outcomes_do_not_tune": True,
        },
    )
    view = source_view()
    samples = {f: read_samples("broad", f) for f in view.folds}
    features = {f: summaries(view, d) for f, d in samples.items()}
    har, har_model = fit_scalar("har", 3, features, samples, view)
    activity, activity_model = fit_scalar("activity", 4, features, samples, view)
    start, end = view.folds["fit"]
    dates = (view.sessions >= start) & (view.sessions <= end)
    factor_mean = np.nanmean(view.arrays["context"][dates, :3], 0)
    save(
        path / "fitted_controls.json",
        {
            "har": har_model,
            "activity": activity_model,
            "factor_mean_fit_only": factor_mean,
            "factor_mean_market_dates_weighted_once": True,
            "activity_predictor_information": "R admitted histories",
            "risk_target": "future log RMS, not sample standard deviation",
        },
    )
    for fold, data in samples.items():
        with np.load(RUN / "future" / f"{fold}.npz", allow_pickle=False) as z:
            risk = z["issue_total_ewma_rms"]
        base = np.zeros_like(data["targets"])
        base[:, 3] = np.log(risk)
        base[:, 5:] = np.nan_to_num(data["beta"])
        rms = base.copy()
        rms[:, 3] = features[fold]["log_rms20"]
        combined = base.copy()
        combined[:, 3] = har[fold]
        combined[:, 4] = activity[fold]
        factor = base.copy()
        daily = np.einsum("nf,f->n", data["beta"], factor_mean)
        for k, h in enumerate((1, 5, 20)):
            factor[:, k] = np.where(
                np.isfinite(daily) & (daily > -1), np.expm1(h * np.log1p(daily)), np.nan
            )
        np.savez_compressed(
            path / f"{fold}_predictions.npz",
            RMS_EWMA=base,
            RMS_CARRY20=rms,
            HAR_PERSIST=combined,
            FACTOR_MEAN=factor,
        )
        np.savez_compressed(path / f"{fold}_features.npz", **features[fold])
    save(
        path / "complete.json",
        {
            "status": "complete",
            "source_sha256": sha(__file__),
            "neural_optimizer_updates": 0,
            "classical_scalar_heads": 2,
            "base_controls_retained": str(BASE / "broad"),
            "at_utc": utc(),
        },
    )
    print(
        {"stronger_controls": "complete", "scalar_heads": 2, "neural_updates": 0},
        flush=True,
    )


if __name__ == "__main__":
    main()
