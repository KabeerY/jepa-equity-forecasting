"""Apply the admitted response-label overlay to unchanged physical controls."""

from __future__ import annotations

import numpy as np

from response_function_v2.controls import obs, obs_mask
from response_function_v2.common import RUN as TEACHER_BASE
from response_function_v3.geometry import qr_fit

from .common import RUN, read, save, setup
from .data import Dataset
from .quote_repair import REPAIRED
from .statistics import score_one
from .teachers import Teacher


def main():
    setup()
    datasets = {f: Dataset(f) for f in ("fit", "select", "calibrate", "development")}
    datasets["development"].data["y"] = np.load(
        REPAIRED / "development_y.npy", mmap_mode="r"
    )
    predictions, zero_errors, historical = {}, {}, {}
    for fold, data in datasets.items():
        raw = data.data
        p = np.zeros((len(raw["issue"]), 8))
        p[:, 3], p[:, 5:] = np.log(raw["ewma_rms"]), np.nan_to_num(raw["beta"])
        predictions[fold] = p
        variance = (raw["ewma_rms"] / raw["return_scale"]) ** 2
        expected = np.stack(
            (
                np.zeros(len(p)),
                (variance - 1) / 2,
                (0.5 * variance - 0.5) / 1.5,
                np.zeros(len(p)),
            ),
            -1,
        )
        mask = obs_mask(raw["mask"])
        error = (
            (obs(raw["y"]) - expected[:, None]) / data.norm["conditional_scale"]
        ) ** 2
        count = mask.sum(1)
        zero_errors[fold] = np.divide(
            (error * mask).sum(1),
            count,
            out=np.full(count.shape, np.nan),
            where=count > 0,
        )
        with np.load(RUN / f"references/{fold}_historical_quadratic.npz") as z:
            historical[fold] = z["conditional_mse"].copy()
    teacher = Teacher("F")
    normal = read(TEACHER_BASE / "data/normalization.json")
    data = datasets["development"]
    raw, view = data.data, data.view
    rows = np.load(REPAIRED / "changed_rows.npy")
    for row in rows:
        origin, asset = int(raw["issue"][row]), int(raw["asset"][row])
        f = np.asarray(view.arrays["context"][origin - 125 : origin, :3], float)
        good = np.isfinite(f).all(1)
        f = np.where(
            good[:, None], (f - normal["factor_center"]) / normal["factor_scale"], 0
        )
        y = np.stack(
            (
                np.asarray(view.arrays["stock"][origin - 125 : origin, asset, 0], float)
                / raw["return_scale"][row],
                np.log(
                    np.asarray(
                        view.arrays["comparable_volume"][origin - 125 : origin, asset],
                        float,
                    )
                    / raw["volume_mean"][row]
                ),
            ),
            -1,
        )
        valid = np.isfinite(y) & good[:, None]
        y = np.where(valid, y, 0)
        gamma = qr_fit(
            (teacher.basis(f) @ teacher.white)[None],
            obs(y)[None],
            obs_mask(valid)[None],
            teacher.penalty,
            teacher.prior[:, :4],
        )[0]
        predicted = (teacher.basis(np.asarray(raw["f"][[row]])) @ teacher.white) @ gamma
        error = (
            (predicted - obs(raw["y"][[row]])) / data.norm["conditional_scale"]
        ) ** 2
        mask = obs_mask(raw["mask"][[row]])
        count = mask.sum(1)
        historical["development"][row] = np.divide(
            (error * mask).sum(1),
            count,
            out=np.full(count.shape, np.nan),
            where=count > 0,
        )[0]
    scores, primary = {}, {}
    for name, errors in (
        ("ZERO_EWMA", zero_errors),
        ("HISTORICAL_QUADRATIC", historical),
    ):
        scores[name] = score_one(
            name + "_units_repaired",
            predictions,
            errors,
            datasets,
            read(RUN / "results.json")["df"],
            primary,
        )["folds"]["development"]["fit"]["years"]["all"]["conditional_mse_composite"]
    save(
        REPAIRED / "reference_results.json",
        {
            "conditional_mse": scores,
            "new_optimizer_updates": 0,
            "same_histories_and_forecasts": True,
        },
    )
    print(scores, flush=True)


if __name__ == "__main__":
    main()
