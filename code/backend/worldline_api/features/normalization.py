from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from worldline_api.features.types import FeatureSpec

EPSILON = 1e-8


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    values: pd.DataFrame
    missing: pd.DataFrame
    statistics: dict[str, dict[str, Any]]


def _finite(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").astype("float64")
    return numeric.where(np.isfinite(numeric)).dropna()


def _robust_scale(values: pd.Series) -> tuple[float, float, str]:
    observed = _finite(values)
    if observed.empty:
        return 0.0, 1.0, "empty_identity"
    center = float(observed.median())
    mad = float((observed - center).abs().median()) * 1.4826
    q25, q75 = observed.quantile([0.25, 0.75]).tolist()
    iqr_scale = float(q75 - q25) / 1.349
    lower, upper = observed.quantile([0.005, 0.995]).tolist()
    winsorized_std = float(observed.clip(lower, upper).std(ddof=0))
    candidates = [
        scale
        for scale in (mad, iqr_scale, winsorized_std)
        if np.isfinite(scale) and scale > EPSILON
    ]
    if candidates:
        return center, max(candidates), "median_max_mad_iqr_winsorized_std"
    return center, 1.0, "constant_identity"


def normalize_features(
    frame: pd.DataFrame,
    specs: list[FeatureSpec],
    *,
    train_rows: pd.Series,
    clip: float,
    event_rows: pd.Series | None = None,
) -> NormalizationResult:
    """Fit robust statistics on the training split and retain explicit masks.

    Missing values become zero only after scaling. The corresponding mask is
    always true, so zero is never interpreted as an observed missing input.
    """

    feature_names = [spec.name for spec in specs]
    value_columns: dict[str, pd.Series] = {}
    missing = frame[feature_names].isna().copy()
    statistics: dict[str, dict[str, Any]] = {}

    for spec in specs:
        raw = pd.to_numeric(frame[spec.name], errors="coerce").astype("float64")
        raw = raw.where(np.isfinite(raw))
        fit_rows = train_rows & raw.notna()
        if spec.fit_population == "event_rows":
            if event_rows is None:
                raise ValueError(f"{spec.name} requires an event-row fit mask")
            fit_rows &= event_rows
        fit_values = raw.loc[fit_rows]

        if spec.binary:
            center, scale, method = 0.0, 1.0, "binary_identity"
            normalized = raw
        else:
            center, scale, method = _robust_scale(fit_values)
            normalized = ((raw - center) / scale).clip(-clip, clip)
            if spec.fit_population == "event_rows":
                # A non-event is an observed structural zero, not a value that
                # should be centered using the event-day distribution.
                normalized = normalized.where(event_rows, 0.0)
        value_columns[spec.name] = normalized.fillna(0.0).astype("float32")
        finite_fit = _finite(fit_values)
        statistics[spec.name] = {
            "center": center,
            "scale": scale,
            "method": method,
            "clip": None if spec.binary else clip,
            "fit_population": spec.fit_population,
            "train_observations": int(len(finite_fit)),
            "train_missing": int((train_rows & raw.isna()).sum()),
            "train_min": None if finite_fit.empty else float(finite_fit.min()),
            "train_max": None if finite_fit.empty else float(finite_fit.max()),
        }

    return NormalizationResult(
        values=pd.DataFrame(value_columns, index=frame.index),
        missing=missing.astype("bool"),
        statistics=statistics,
    )
