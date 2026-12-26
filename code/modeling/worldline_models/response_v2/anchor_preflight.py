"""Fixed-target control under separate simulated factor, slope and noise changes."""

from __future__ import annotations

import numpy as np

from .targets import fit_anchor_bank, local_affine, neighborhood


def run_anchor_controls(packets: int = 256) -> dict:
    reference_rng = np.random.default_rng(61111031)
    bank = fit_anchor_bank(reference_rng.normal(size=(512, 3)), "synthetic_training_prefix")
    evaluation_rng = np.random.default_rng(61111032)
    factors = evaluation_rng.normal(size=(packets, 20, 3))
    noise = evaluation_rng.normal(size=(packets, 20))
    beta = np.array([0.8, -0.4, 0.25])
    worlds = {
        "stable": (factors, beta, 0.2),
        "factor_variance_only": (factors * [2, 1, 1], beta, 0.2),
        "slope_only": (factors, beta + [0.5, 0, 0], 0.2),
        "noise_only": (factors, beta, 0.4),
    }
    output = {}
    for name, (x, slope, sigma) in worlds.items():
        raw_errors, linear_errors, offset_errors = [], [], []
        counts, ranks, conditions = [], [], []
        for index, packet in enumerate(x):
            y = packet @ slope + sigma * noise[index]
            stats = neighborhood(packet, bank)
            raw = stats["weights"] @ y
            at_anchor = (bank.anchors * bank.scale + bank.center) @ slope
            fit = local_affine(packet, y, bank)
            common = stats["supported"] & np.asarray(fit["supported"])
            counts.append(int(stats["supported"].sum()))
            ranks.extend(fit["rank"])
            conditions.extend(value for value in fit["condition"] if value is not None)
            if common.any():
                local = np.array([np.nan if v is None else v for v in fit["at_anchor"]])
                raw_errors.extend((raw[common] - at_anchor[common]).tolist())
                linear_errors.extend((local[common] - at_anchor[common]).tolist())
            noiseless = stats["weights"] @ (packet @ slope)
            expected_bias = stats["centroid_offset"] @ (slope * bank.scale)
            offset_errors.append(float(np.max(np.abs(noiseless - at_anchor - expected_bias))))
        output[name] = {
            "packets": packets,
            "all_origin_denominator": packets,
            "supported_anchor_count_histogram": np.bincount(counts, minlength=9).tolist(),
            "common_supported_estimates_for_error_comparison": len(raw_errors),
            "raw_moment_rmse_on_common_support": float(np.sqrt(np.mean(np.square(raw_errors)))),
            "local_affine_rmse_on_same_support": float(np.sqrt(np.mean(np.square(linear_errors)))),
            "maximum_noiseless_centroid_identity_error": max(offset_errors),
            "local_design_min_rank": min(ranks),
            "local_design_max_condition": max(conditions),
        }
    return {
        "scope": "synthetic_fixed_targets_only_not_market_validation",
        "reference_seed": 61111031,
        "evaluation_seed": 61111032,
        "bandwidth": bank.bandwidth,
        "reference_hash": bank.input_hash,
        "no_neural_arm_or_hyperparameter_selected": True,
        "worlds": output,
    }
