"""Zero-update, inspected-history diagnostics of the frozen annual forecasts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, ndtr

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "artifacts/research/worldline_final_build_2026-11-17_v1"
OUT = Path(__file__).with_name("forecast_diagnostics.json")


def read(path):
    return json.loads(path.read_text())


def load_data(folder):
    names = ("issue", "role", "target", "target_mask")
    return {k: np.load(folder / (k + ".npy"), allow_pickle=False) for k in names}


def parameters(path):
    with np.load(path, allow_pickle=False) as a:
        return tuple(np.asarray(a[k], float) for k in ("weights", "location", "scale"))


def normal_abs(delta, scale):
    z = delta / scale
    return scale * math.sqrt(2 / math.pi) * np.exp(-0.5 * z * z) + delta * (
        2 * ndtr(z) - 1
    )


def metrics(y, params, with_width):
    w, mu, sd = params
    first = (w * normal_abs(y[..., None] - mu, sd)).sum(-1)
    delta = mu[..., :, None] - mu[..., None, :]
    pair_sd = np.sqrt(sd[..., :, None] ** 2 + sd[..., None, :] ** 2)
    second = (w[..., :, None] * w[..., None, :] * normal_abs(delta, pair_sd)).sum(
        (-1, -2)
    )
    cdf = (w * ndtr((y[..., None] - mu) / sd)).sum(-1)
    nll = -logsumexp(
        np.log(w)
        - np.log(sd)
        - 0.5 * math.log(2 * math.pi)
        - 0.5 * ((y[..., None] - mu) / sd) ** 2,
        axis=-1,
    )
    up = 1 - (w * ndtr(-mu / sd)).sum(-1)
    value = {
        "crps": first - 0.5 * second,
        "nll": nll,
        "coverage80": ((cdf >= 0.1) & (cdf <= 0.9)).astype(float),
        "Brier": (up - (y > 0)) ** 2,
    }
    if with_width:
        quantiles = []
        for p in (0.1, 0.9):
            lo, hi = (mu - 12 * sd).min(-1), (mu + 12 * sd).max(-1)
            for _ in range(44):
                mid = (lo + hi) / 2
                below = (w * ndtr((mid[..., None] - mu) / sd)).sum(-1) < p
                lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
            quantiles.append((lo + hi) / 2)
        value["width80_log_return"] = quantiles[1] - quantiles[0]
    return value


def reduce_metrics(data, values, reference):
    dates, inverse = np.unique(data["issue"], return_inverse=True)
    out, daily_store = {}, {}
    for role in np.unique(data["role"]):
        role_rows = data["role"] == role
        result, daily = {}, []
        for j, h in enumerate((1, 5, 20)):
            ids = np.flatnonzero(role_rows & data["target_mask"][:, j])
            counts = np.bincount(inverse[ids], minlength=len(dates))
            report = {}
            for key, value in values.items():
                assert np.isfinite(value[ids, j]).all(), (role, h, key)
                sums = np.bincount(
                    inverse[ids], weights=value[ids, j], minlength=len(dates)
                )
                avg = np.divide(
                    sums, counts, out=np.full(len(dates), np.nan), where=counts > 0
                )
                report[key] = float(np.nanmean(avg))
                if key == "crps":
                    daily.append(avg / reference[j])
            report["outcomes"] = len(ids)
            result[str(h)] = report
        per_day = np.column_stack(daily)
        out[str(role)] = {
            "forecast_score": float(np.mean(np.nanmean(per_day, axis=0))),
            "horizons": result,
        }
        daily_store[str(role)] = per_day
    return out, daily_store


def monthly(data, previous, params, old_params, sessions, original):
    joined = {k: np.concatenate((previous[k], data[k])) for k in previous}
    all_params = tuple(
        np.concatenate((a, b)) for a, b in zip(old_params, params, strict=True)
    )
    lawful = np.isin(joined["role"], ["fit", "issuer_validation"])
    issues = data["issue"]
    months = (
        np.char.substr(sessions[issues], 0, 7)
        if hasattr(np.char, "substr")
        else np.array([x[:7] for x in sessions[issues]])
    )
    factors = np.ones((len(issues), 3))
    receipts = []
    for month in np.unique(months):
        issue = int(issues[months == month].min())
        multipliers = []
        for j, h in enumerate((1, 5, 20)):
            # Session-index maturity is lawful because labels already exclude gaps.
            admissible = (
                lawful & joined["target_mask"][:, j] & (joined["issue"] + h <= issue)
            )
            recent = np.unique(joined["issue"][admissible])[-126:]
            ids = np.flatnonzero(admissible & np.isin(joined["issue"], recent))
            if len(recent) < 63:
                multiplier = float(original[j])
            else:
                _, inv, count = np.unique(
                    joined["issue"][ids], return_inverse=True, return_counts=True
                )
                weight = 1 / (len(recent) * count[inv])
                w, mu, sd = (p[ids, j] for p in all_params)
                target = joined["target"][ids, j, None]

                def loss(a):
                    scale = sd * a
                    density = logsumexp(
                        np.log(w)
                        - np.log(scale)
                        - 0.5 * math.log(2 * math.pi)
                        - 0.5 * ((target - mu) / scale) ** 2,
                        axis=-1,
                    )
                    return float(weight @ (-density))

                optimum = minimize_scalar(
                    loss, bounds=(0.5, 3), method="bounded", options={"xatol": 1e-7}
                )
                multiplier = float(min([0.5, 1.0, 3.0, float(optimum.x)], key=loss))
            multipliers.append(multiplier)
            receipts.append(
                {
                    "month": str(month),
                    "horizon": h,
                    "issued": str(sessions[issue]),
                    "distinct_calibration_dates": len(recent),
                    "rows": len(ids),
                    "last_label_maturity": str(
                        sessions[int((joined["issue"][ids] + h).max())]
                    )
                    if len(ids)
                    else None,
                    "multiplier": multiplier,
                    "heldout_rows_used": int((~lawful[ids]).sum()),
                    "unmatured_rows_used": int(
                        (joined["issue"][ids] + h > issue).sum()
                    ),
                    "fallback": len(recent) < 63,
                }
            )
        factors[months == month] = multipliers
    return factors, receipts


def main():
    if OUT.exists():
        raise SystemExit("Use a new diagnostic version; output already exists")
    started = time.monotonic()
    sessions = np.asarray(
        read(
            ROOT
            / "artifacts/research/worldline_final_source_2026-11-16_v1/manifest.json"
        )["sessions"]
    )
    all_results = {}
    daily_output = {}
    maximum_reduction_error = 0.0
    for year in (2024, 2025, 2026):
        folder = RUN / "folds" / f"annual_{year}"
        data = load_data(folder / "data/development")
        cal = load_data(folder / "data/calibrate")
        normal = np.asarray(
            read(folder / "target_normalization.json")["crps_reference"]
        )
        pca = parameters(folder / "assessment/PCA_RIDGE/development_predictions.npz")
        result = {}
        for method in ("MARKET_JEPA", "PCA_RIDGE"):
            p = parameters(
                folder / "assessment" / method / "development_predictions.npz"
            )
            previous = parameters(
                folder / "assessment" / method / "calibrate_predictions.npz"
            )
            scale = np.asarray(
                read(folder / "assessment" / method / "calibration.json")[
                    "scale_multipliers"
                ]
            )
            factor, receipts = monthly(data, cal, p, previous, sessions, scale)
            scenarios = {
                "raw": p,
                "annual": (p[0], p[1], p[2] * scale[None, :, None]),
                "monthly126": (p[0], p[1], p[2] * factor[..., None]),
            }
            if method == "MARKET_JEPA":
                location = (p[0] * p[1]).sum(-1, keepdims=True)
                scenarios["zero_center_annual"] = (
                    p[0],
                    p[1] - location,
                    p[2] * scale[None, :, None],
                )
                scenarios["pca_center_annual"] = (
                    p[0],
                    p[1] - location + pca[1],
                    p[2] * scale[None, :, None],
                )
            summaries = {}
            for label, values in scenarios.items():
                computed = metrics(
                    data["target"], values, label in ("raw", "annual", "monthly126")
                )
                reduced, daily = reduce_metrics(data, computed, normal)
                summaries[label] = reduced
                for role, a in daily.items():
                    daily_output[f"{year}__{method}__{label}__{role}"] = a
                if label in ("raw", "annual"):
                    saved_label = "raw" if label == "raw" else "calibrated"
                    for role, r in reduced.items():
                        saved = read(
                            folder
                            / "assessment"
                            / method
                            / saved_label
                            / role
                            / "scorecard.json"
                        )
                        error = abs(saved["forecast_score"] - r["forecast_score"])
                        maximum_reduction_error = max(maximum_reduction_error, error)
                        assert error < 2e-7, (year, method, label, role, error)
                        for h, v in r["horizons"].items():
                            assert abs(saved["horizons"][h]["CRPS"] - v["crps"]) < 1e-9
                            assert (
                                abs(
                                    saved["horizons"][h]["coverage80"] - v["coverage80"]
                                )
                                < 1e-9
                            )
            result[method] = {"calibration_receipts": receipts, "scores": summaries}
            print(
                json.dumps({"year": year, "method": method, "done": True}), flush=True
            )
        all_results[str(year)] = result
    np.savez_compressed(OUT.with_suffix(".npz"), **daily_output)
    result = {
        "scope": "post-hoc diagnostics on inspected annual history; no model retraining or promotion",
        "new_optimizer_updates": 0,
        "protocol_sha256": hashlib.sha256(
            OUT.with_name("PROTOCOL.md").read_bytes()
        ).hexdigest(),
        "maximum_independent_forecast_reduction_error": maximum_reduction_error,
        "years": all_results,
        "elapsed_seconds": time.monotonic() - started,
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "complete": True,
                "seconds": result["elapsed_seconds"],
                "max_score_error": maximum_reduction_error,
            }
        )
    )


if __name__ == "__main__":
    main()
