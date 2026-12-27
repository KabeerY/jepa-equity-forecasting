"""Observed-outcome scores and paired seed/calendar uncertainty."""

from __future__ import annotations

import numpy as np

from .common import RUN, read
from .distributions import numpy_scores
from .metrics import chunks


def daily_mean(value, mask, dates, n):
    good = mask & np.isfinite(value)
    count = np.bincount(dates[good], minlength=n)
    total = np.bincount(dates[good], weights=value[good], minlength=n)
    return np.divide(total, count, out=np.full(n, np.nan), where=count > 0)


def masked_mean(values, axis):
    valid = np.isfinite(values)
    counts = valid.sum(axis=axis)
    total = np.where(valid, values, 0).sum(axis=axis)
    return np.divide(total, counts, out=np.full(total.shape, np.nan), where=counts > 0)


def task_means(daily):
    means = masked_mean(daily, axis=-2)
    forecast = np.mean(means[..., :3], axis=-1)
    response = 0.5 * means[..., 3] + 0.25 * means[..., 4] + 0.25 * means[..., 5]
    return np.stack((forecast, response, means[..., 4], means[..., 5]), axis=-1)


def score(parameters, aux, data, role="fit"):
    normal = read(RUN / "target_normalization.json")
    ids = np.flatnonzero(data.data["role"] == role)
    all_dates = np.asarray(data.data["date_index"])
    dates = all_dates[ids]
    n = int(all_dates.max()) + 1
    y, mask = (
        np.asarray(data.data["target"])[ids],
        np.asarray(data.data["target_mask"])[ids],
    )
    for array in parameters:
        if not np.isfinite(np.asarray(array)[ids][mask]).all():
            raise FloatingPointError(f"Nonfinite supported marginal parameters: {role}")
    w, m, s = (np.asarray(array)[ids] for array in parameters)
    assert (s[mask] > 0).all() and (w[mask] >= 0).all()
    np.testing.assert_allclose(w.sum(-1)[mask], 1, rtol=1e-5, atol=1e-6)
    aux = np.asarray(aux, dtype=np.float64)
    auxiliary_masks = [
        mask[:, 2] & np.asarray(data.data["condition_mask"])[ids, 2],
        np.asarray(data.data["risk_mask"])[ids],
        np.asarray(data.data["activity_mask"])[ids],
    ]
    for j, valid in enumerate(auxiliary_masks):
        if not np.isfinite(aux[ids[valid], j]).all():
            raise FloatingPointError(
                f"Nonfinite supported auxiliary prediction {j}: {role}"
            )
    result = {
        key: []
        for key in (
            "crps",
            "nll",
            "direction_probability",
            "mean_log_return",
            "mean_capital_return",
            "median_log_return",
            "lower80",
            "upper80",
        )
    }
    for rows in chunks(np.arange(len(ids)), 8192):
        block = numpy_scores(y[rows], tuple(p[ids[rows]] for p in parameters))
        for key in result:
            result[key].append(block[key])
    result = {key: np.concatenate(values) for key, values in result.items()}
    conditional_error = (
        (np.asarray(data.data["target"])[ids, 2] - aux[ids, 0])
        / (np.asarray(data.data["sigma_daily"])[ids] * np.sqrt(20))
    ) ** 2
    risk_error = (aux[ids, 1] - np.asarray(data.data["log_risk"])[ids]) ** 2
    activity_error = (aux[ids, 2] - np.asarray(data.data["activity"])[ids]) ** 2
    columns = [
        daily_mean(
            result["crps"][:, j] / normal["crps_reference"][j], mask[:, j], dates, n
        )
        for j in range(3)
    ]
    cmask = mask[:, 2] & np.asarray(data.data["condition_mask"])[ids, 2]
    columns.extend(
        (
            daily_mean(
                conditional_error / normal["conditional_reference_mse"], cmask, dates, n
            ),
            daily_mean(
                risk_error / normal["risk"]["reference_mse"],
                np.asarray(data.data["risk_mask"])[ids],
                dates,
                n,
            ),
            daily_mean(
                activity_error / normal["activity"]["reference_mse"],
                np.asarray(data.data["activity_mask"])[ids],
                dates,
                n,
            ),
        )
    )
    daily = np.column_stack(columns)
    metrics = task_means(daily)
    report = {
        "forecast_score": float(metrics[0]),
        "response_score": float(metrics[1]),
        "risk_scaled_mse": float(metrics[2]),
        "activity_scaled_mse": float(metrics[3]),
        "rows": len(ids),
        "dates": len(set(dates)),
        "issuer_role": role,
        "fold": data.fold,
        "horizons": {},
    }
    for j, h in enumerate((1, 5, 20)):

        def aggregate(value):
            return float(np.nanmean(daily_mean(value, mask[:, j], dates, n)))

        coverage = (y[:, j] >= result["lower80"][:, j]) & (
            y[:, j] <= result["upper80"][:, j]
        )
        report["horizons"][str(h)] = {
            "CRPS": aggregate(result["crps"][:, j]),
            "NLL": aggregate(result["nll"][:, j]),
            "MAE_log_return": aggregate(
                np.abs(result["median_log_return"][:, j] - y[:, j])
            ),
            "direction_Brier": aggregate(
                (result["direction_probability"][:, j] - (y[:, j] > 0)) ** 2
            ),
            "direction_accuracy": aggregate(
                (result["direction_probability"][:, j] >= 0.5) == (y[:, j] > 0)
            ),
            "coverage80": aggregate(coverage.astype(float)),
            "interval80_width": aggregate(
                result["upper80"][:, j] - result["lower80"][:, j]
            ),
            "eligible_outcomes": int(mask[:, j].sum()),
        }
    return report, daily


def auxiliary_from_readout(prediction, data):
    normal = read(RUN / "target_normalization.json")
    sigma = np.asarray(data.data["sigma_daily"])
    u = np.asarray(data.data["condition"][:, 2, :3])
    baseline = (
        np.asarray(data.data["beta"])
        * u
        * np.asarray(data.data["factor_rms"])
        * np.sqrt(20)
    ).sum(-1)
    return np.column_stack(
        (
            baseline + prediction[:, 5] * sigma * np.sqrt(20),
            np.log(sigma)
            + normal["risk"]["center"]
            + normal["risk"]["scale"] * prediction[:, 3],
            normal["activity"]["center"]
            + normal["activity"]["scale"] * prediction[:, 4],
        )
    )


def calendar_indices(sessions, block, rng):
    years = np.asarray([str(date)[:4] for date in sessions])
    dates = np.asarray(sessions, dtype="datetime64[D]")
    split = (
        np.flatnonzero((years[1:] != years[:-1]) | (np.diff(dates).astype(int) > 7)) + 1
    )
    groups = np.split(np.arange(len(sessions)), split)
    pieces = []
    for group in groups:
        length = min(block, len(group))
        blocks = int(np.ceil(len(group) / length))
        starts = rng.integers(0, len(group) - length + 1, size=blocks)
        pieces.append(
            np.concatenate([group[s : s + length] for s in starts])[: len(group)]
        )
    return np.concatenate(pieces)


def paired_uncertainty(
    candidate, controls, sessions, repetitions=5000, block=63, seed=161166
):
    """Arrays are [paired_seed, calendar_date, six elementary losses]."""
    candidate = np.asarray(candidate, dtype=float)
    controls = {
        name: np.asarray(array, dtype=float) for name, array in controls.items()
    }
    assert all(array.shape == candidate.shape for array in controls.values())
    assert all(
        np.array_equal(np.isfinite(array), np.isfinite(candidate))
        for array in controls.values()
    ), "Compared methods have different scoring support"
    assert len(sessions) == candidate.shape[1]
    point = task_means(masked_mean(candidate, axis=0))
    point_controls = {
        name: task_means(masked_mean(array, axis=0)) for name, array in controls.items()
    }
    draws = {name: [] for name in controls}
    rng = np.random.default_rng(seed)
    for first in range(0, repetitions, 64):
        count = min(64, repetitions - first)
        date_draw = np.stack(
            [calendar_indices(sessions, block, rng) for _ in range(count)]
        )
        seed_draw = rng.integers(0, len(candidate), size=(count, len(candidate)))

        def sample(array):
            values = array[seed_draw[:, :, None], date_draw[:, None, :], :]
            return task_means(masked_mean(values, axis=1))

        candidate_draw = sample(candidate)
        for name, array in controls.items():
            control_draw = sample(array)
            draws[name].append(
                (control_draw - candidate_draw) / np.maximum(control_draw, 1e-12)
            )
    result = {}
    for name, chunks_ in draws.items():
        values = np.concatenate(chunks_)
        effect = (point_controls[name] - point) / np.maximum(
            point_controls[name], 1e-12
        )
        result[name] = {
            task: {
                "relative_gain": float(effect[j]),
                "CI95": np.quantile(values[:, j], [0.025, 0.975]).tolist(),
                "CI99_375_eight_contrasts": np.quantile(
                    values[:, j], [0.003125, 0.996875]
                ).tolist(),
                "minimum_1pct_and_positive_adjusted_interval": bool(
                    effect[j] >= 0.01 and np.quantile(values[:, j], 0.003125) > 0
                ),
            }
            for j, task in enumerate(("forecast", "response", "risk", "activity"))
        }
    return {
        "block_sessions": block,
        "draws": repetitions,
        "paired_seeds": len(candidate),
        "method": "paired seed bootstrap and moving calendar blocks within year/segment; short segments retained",
        "evidence_scope": "already-inspected development, exploratory dependent-data uncertainty",
        "contrasts": result,
    }
