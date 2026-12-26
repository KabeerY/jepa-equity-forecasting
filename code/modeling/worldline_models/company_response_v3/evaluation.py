"""Common-support date-weighted diagnostics and paired calendar-block uncertainty."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .forecast import issue
from .objectives import bank
from .training import save_json, source_identity

METRICS = (
    "normalized_crps",
    "raw_crps",
    "median_absolute_error",
    "mean_squared_error",
    "sign_brier",
    "sign_base_brier",
    "direction_hit",
    "cover50",
    "width50",
    "cover80",
    "width80",
    "cover95",
    "width95",
    "no_change_absolute_error",
)


def crps(samples, actual):
    """Fair finite-ensemble CRPS with the sample axis first."""
    count = len(samples)
    ordered = np.sort(samples, axis=0)
    weights = (2 * np.arange(count) - count + 1).reshape((-1,) + (1,) * actual.ndim)
    return abs(samples - actual).mean(0) - (ordered * weights).sum(0) / (count * (count - 1))


def metrics(draws, actual, unit, sign_base):
    score = crps(draws, actual)
    median, mean = np.median(draws, 0), draws.mean(0)
    p = (draws > 0).mean(0)
    values = [
        score / unit,
        score,
        abs(median - actual),
        (mean - actual) ** 2,
        (p - (actual > 0)) ** 2,
        (sign_base - (actual > 0)) ** 2,
        ((median > 0) == (actual > 0)).astype(float),
    ]
    for level in (0.5, 0.8, 0.95):
        lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=0)
        values.extend([((actual >= lo) & (actual <= hi)).astype(float), hi - lo])
    values.append(abs(actual))
    return np.stack(values, -1)


def safe_mean(values, mask, axis):
    mask = np.broadcast_to(mask, values.shape)
    count = mask.sum(axis=axis)
    return np.divide(
        np.where(mask, values, 0).sum(axis=axis),
        count,
        out=np.full_like(count, np.nan, dtype=float),
        where=count > 0,
    )


def date_scores(values, valid, fit_assets, *, heldout=False):
    allowed = valid & ((~fit_assets) if heldout else fit_assets)[None, None, :, None]
    # Equal issuers within each horizon/lead, then equal supported horizons/leads.
    marginal = safe_mean(values[..., 0], allowed, axis=2)
    return safe_mean(marginal, np.isfinite(marginal), axis=(1, 2))


def summarize(values, valid, joint, joint_valid, fit_assets):
    output = {}
    for name, assets in (("fit_issuers", fit_assets), ("heldout_issuers", ~fit_assets)):
        mask = valid & assets[None, None, :, None]
        h = {}
        for k, horizon in enumerate((1, 5, 20)):
            count = int(mask[..., k].sum())
            per_date = safe_mean(values[..., k, :], mask[..., k, None], axis=(1, 2))
            h[str(horizon)] = dict(zip(METRICS, np.nanmean(per_date, 0).tolist(), strict=True))
            h[str(horizon)]["outcomes_including_both_leads"] = count
        ds = date_scores(values, valid, fit_assets, heldout=name == "heldout_issuers")
        output[name] = {
            "F": float(np.nanmean(ds)),
            "horizons": h,
            "dates": int(np.isfinite(ds).sum()),
        }
    # Fixed basket and held-out spread questions are reported separately.
    query_scores = safe_mean(joint[..., 0], joint_valid, axis=(1, 2, 3))
    output["heldout_joint_F"] = float(np.nanmean(query_scores))
    output["joint_outcomes"] = int(joint_valid.sum())
    output["query_F"] = [
        float(np.nanmean(safe_mean(joint[:, :, q, :, 0], joint_valid[:, :, q], axis=(1, 2))))
        for q in range(joint.shape[2])
    ]
    return output


def json_finite(value):
    if isinstance(value, dict):
        return {k: json_finite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_finite(v) for v in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def evaluate(
    data,
    forecaster,
    controls,
    origins,
    output,
    *,
    count=256,
    seed=61113071,
    mode="historical",
    identity=None,
):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    origins = np.asarray(origins)
    shape = (len(origins), 2, len(data.asset_ids), 3)
    values, valid = np.zeros((*shape, len(METRICS))), np.zeros(shape, bool)
    weights = bank(data, "validation")
    joint = np.zeros((len(origins), 2, len(weights), 3, len(METRICS)))
    joint_valid = np.zeros(joint.shape[:-1], bool)
    units = np.asarray(data.stats["metric_scale"])
    hashes = []
    for d, origin in enumerate(origins):
        labels = data.labels([int(origin)], training=False)
        actual, supported = labels["returns"][0], labels["horizon_valid"][0]
        for lead in (0, 1):
            prediction = issue(
                data, forecaster, int(origin), lead, count=count, seed=seed, mode=mode
            )
            draws = prediction["terminal"]
            valid[d, lead] = supported & prediction["present"][:, None]
            values[d, lead] = metrics(draws, actual, units, controls.sign_base)
            hashes.append(hashlib.sha256(np.ascontiguousarray(draws).tobytes()).hexdigest())
            joint_draws = np.einsum("snh,qn->sqh", draws, weights)
            joint_actual = np.einsum("nh,qn->qh", actual, weights)
            joint_units = np.maximum(np.einsum("nh,qn->qh", units, abs(weights)), 1e-5)
            joint_valid[d, lead] = (
                np.einsum("nh,qn->qh", (~valid[d, lead]).astype(int), (weights != 0).astype(int))
                == 0
            )
            # Sign for a signed query has no stock base-rate interpretation.
            joint[d, lead] = metrics(joint_draws, joint_actual, joint_units, 0.5)
        if d % 100 == 0:
            print(
                json.dumps(
                    {
                        "scoring": str(output),
                        "date": data.sessions[int(origin)],
                        "completed": d + 1,
                        "total": len(origins),
                    }
                ),
                flush=True,
            )
    np.savez_compressed(
        output,
        origins=origins,
        values=values,
        valid=valid,
        joint=joint,
        joint_valid=joint_valid,
        forecast_sha256=np.asarray(hashes),
    )
    summary = summarize(values, valid, joint, joint_valid, data.fit_assets)
    save_json(
        output.with_suffix(".json"),
        json_finite(
            {
                "summary": summary,
                "metrics": METRICS,
                "data_hash": data.version_hash,
                "code_hash": source_identity(),
                "scenario_count": count,
                "scenario_seed": seed,
                "scenario_mode": mode,
                "forecaster": identity,
                "score_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "scope": (
                    "inspected development dates; paired issues share targets, "
                    "not independent samples"
                ),
            }
        ),
    )
    return summary


def paired_blocks(delta, origins, *, block=60, count=10000, seed=61113091):
    """Resample blocks within contiguous calendar segments; never cross a missing session."""
    delta, origins = np.asarray(delta), np.asarray(origins)
    good = np.isfinite(delta)
    delta, origins = delta[good], origins[good]
    segments = np.split(np.arange(len(delta)), np.flatnonzero(np.diff(origins) != 1) + 1)
    segments = [s for s in segments if len(s)]
    if not segments:
        return {"mean": None, "interval": None, "dates": 0}
    rng = np.random.default_rng(seed)
    totals = np.zeros(count)
    for segment in segments:
        length = min(block, len(segment))
        blocks = [segment[start : start + length] for start in range(len(segment) - length + 1)]
        draws = rng.integers(0, len(blocks), (count, int(np.ceil(len(segment) / length))))
        indices = np.asarray(blocks)[draws].reshape(count, -1)[:, : len(segment)]
        totals += delta[indices].sum(-1)
    return {
        "mean": float(delta.mean()),
        "interval": np.quantile(totals / len(delta), [0.025, 0.975]).tolist(),
        "dates": len(delta),
        "block_sessions": block,
        "resamples": count,
        "segments": [len(s) for s in segments],
        "descriptive_only": bool(sum(len(s) // block for s in segments) < 8),
    }
