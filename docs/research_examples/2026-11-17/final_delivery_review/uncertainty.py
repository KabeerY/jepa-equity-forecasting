"""Descriptive paired calendar uncertainty for the frozen-head diagnostics."""

import json
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent


def main():
    output = FOLDER / "diagnostic_uncertainty.json"
    if output.exists():
        raise FileExistsError("Preserve the result; use a new review version")
    comparisons = [
        (
            "JEPA_zero_mean",
            "MARKET_JEPA",
            "zero_center_annual",
            "MARKET_JEPA",
            "annual",
        ),
        ("JEPA_PCA_mean", "MARKET_JEPA", "pca_center_annual", "MARKET_JEPA", "annual"),
        (
            "JEPA_PCA_mean_vs_PCA",
            "MARKET_JEPA",
            "pca_center_annual",
            "PCA_RIDGE",
            "annual",
        ),
        ("JEPA_monthly", "MARKET_JEPA", "monthly126", "MARKET_JEPA", "annual"),
        ("PCA_monthly", "PCA_RIDGE", "monthly126", "PCA_RIDGE", "annual"),
    ]
    results = {}
    with np.load(FOLDER / "forecast_diagnostics.npz") as arrays:
        for role in (
            "fit",
            "issuer_validation",
            "issuer_holdout",
            "protected_original_cohort",
        ):
            years = (2024, 2025, 2026)
            lengths = [len(arrays[f"{y}__MARKET_JEPA__annual__{role}"]) for y in years]
            offsets = np.r_[0, np.cumsum(lengths)[:-1]]
            rng = np.random.default_rng(171174)
            draws = []
            for _ in range(5000):
                chunks = []
                for length, offset in zip(lengths, offsets, strict=True):
                    width = min(63, length)
                    starts = rng.integers(
                        0, length - width + 1, size=int(np.ceil(length / width))
                    )
                    chunks.append(
                        np.concatenate(
                            [np.arange(s, s + width) + offset for s in starts]
                        )[:length]
                    )
                draws.append(np.concatenate(chunks))
            draws = np.asarray(draws)
            results[role] = {}
            for label, kind, arm, control, control_arm in comparisons:
                candidate = np.concatenate(
                    [arrays[f"{y}__{kind}__{arm}__{role}"] for y in years]
                )
                baseline = np.concatenate(
                    [arrays[f"{y}__{control}__{control_arm}__{role}"] for y in years]
                )
                assert np.array_equal(np.isfinite(candidate), np.isfinite(baseline))
                cp, bp = [
                    np.mean(np.nanmean(value, axis=0))
                    for value in (candidate, baseline)
                ]
                values = []
                for first in range(0, len(draws), 64):
                    ids = draws[first : first + 64]
                    c, b = [
                        np.mean(np.nanmean(value[ids], axis=1), axis=1)
                        for value in (candidate, baseline)
                    ]
                    values.extend((b - c) / b)
                results[role][label] = {
                    "candidate_score": float(cp),
                    "control_score": float(bp),
                    "relative_gain": float((bp - cp) / bp),
                    "calendar_CI95": np.quantile(values, [0.025, 0.975]).tolist(),
                    "calendar_CI99_375": np.quantile(
                        values, [0.003125, 0.996875]
                    ).tolist(),
                }
    output.write_text(
        json.dumps(
            {
                "scope": "post-hoc descriptive single-seed calendar uncertainty, not confirmation or selection",
                "repetitions": 5000,
                "block": 63,
                "seed": 171174,
                "year_stratified": True,
                "roles": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
