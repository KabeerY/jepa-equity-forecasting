"""Restore common observable units before any future cross-period comparison."""

from __future__ import annotations

import numpy as np

from .common import RUN, save, sha


def restore_observable_moments(
    mean, mean_variance, return_scale, volume_mean, reference_volume
):
    """Decode the four fixed features; this supplies no identity/change label."""
    mean = np.asarray(mean, float)
    scale = np.asarray(return_scale, float)
    while scale.ndim < mean.ndim - 1:
        scale = scale[..., None]
    multiplier = np.stack(
        np.broadcast_arrays(scale, 2 * scale**2, 1.5 * scale**2, np.ones_like(scale)),
        -1,
    )
    offset = np.stack(
        np.broadcast_arrays(
            np.zeros_like(scale), scale**2, 0.5 * scale**2, np.zeros_like(scale)
        ),
        -1,
    )
    volume = np.asarray(volume_mean, float) / np.asarray(reference_volume, float)
    while volume.ndim < mean.ndim - 1:
        volume = volume[..., None]
    restored = mean * multiplier + offset
    restored[..., 3] += np.log(volume)
    return restored, np.asarray(mean_variance, float) * multiplier**2


def main():
    f = np.linspace(-2, 2, 101)
    physical = np.stack((f, f * f + 0.25, 0.5 * f * f, np.log(100) + 0.1 * f), -1)
    results = []
    for scale, volume in [(1.0, 100.0), (2.0, 200.0)]:
        encoded = np.stack(
            (
                physical[:, 0] / scale,
                (physical[:, 1] / scale**2 - 1) / 2,
                (physical[:, 2] / scale**2 - 0.5) / 1.5,
                physical[:, 3] - np.log(volume),
            ),
            -1,
        )
        multiplier = np.array([scale, 2 * scale**2, 1.5 * scale**2, 1])
        variance = np.ones_like(encoded) * 0.1 / multiplier**2
        restored, restored_variance = restore_observable_moments(
            encoded, variance, scale, volume, 1.0
        )
        np.testing.assert_allclose(restored, physical, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(restored_variance, 0.1, atol=1e-12, rtol=1e-12)
        results.append(encoded)
    save(
        RUN / "unit_frame_verification.json",
        {
            "status": "passed",
            "source_sha256": sha(__file__),
            "same_raw_law_can_change_in_rolling_issue_units": True,
            "raw_mean_max_discrepancy_before_restore": float(
                abs(results[0][:, 0] - results[1][:, 0]).max()
            ),
            "observable_means_and_mean_variances_restore_exactly": True,
            "financial_cross_period_detector_implemented": False,
            "neural_optimizer_updates": 0,
        },
    )
    print({"unit_frame_checks": "passed", "neural_optimizer_updates": 0})


if __name__ == "__main__":
    main()
