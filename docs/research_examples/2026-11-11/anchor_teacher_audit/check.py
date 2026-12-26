"""Reproduce the November 11 A3 target audit on synthetic data only."""

import json

import numpy as np
from scipy.integrate import quad
from scipy.spatial.distance import cdist

N_ANCHORS = 8
N_PACKETS = 4096
N_DAYS = 20
REFERENCE_SEED = 2026111101
PACKET_SEED = 2026111102


def gaussian_weights_squared_distance(squared_distances, bandwidth):
    log_weights = -squared_distances / (2 * bandwidth**2)
    weights = np.exp(log_weights - log_weights.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def check_scalar_targets():
    checks = []
    for scale in (1.0, 2.0):

        def integrand(factor):
            return np.exp(-0.5 * ((factor - 1.0) ** 2 + (factor / scale) ** 2))

        mass = quad(integrand, -np.inf, np.inf)[0]
        mean = (
            quad(lambda factor: factor * integrand(factor), -np.inf, np.inf)[0] / mass
        )
        closed_form = scale**2 / (1 + scale**2)
        np.testing.assert_allclose(mean, closed_form, rtol=0, atol=1e-12)

        factors = np.repeat([-scale, scale], N_DAYS // 2)
        weights = gaussian_weights_squared_distance((factors - 1) ** 2, 1.0)
        target = weights @ factors
        opposite_weights = gaussian_weights_squared_distance((factors + 1) ** 2, 1.0)
        np.testing.assert_allclose(
            [target, opposite_weights @ factors],
            [scale * np.tanh(scale), -target],
            atol=1e-12,
            rtol=0,
        )
        ess = 1 / np.sum(weights**2)
        nearest = np.min(np.abs(factors - 1))
        assert ess >= 4 and nearest <= 1 and len(factors) >= 12

        design = np.column_stack([np.ones_like(factors), factors - 1])
        roots = np.sqrt(weights)
        coefficients, _, rank, _ = np.linalg.lstsq(
            design * roots[:, None], factors * roots, rcond=None
        )
        assert rank == 2
        np.testing.assert_allclose(coefficients, [1.0, 1.0], atol=1e-12, rtol=0)
        checks.append(
            dict(
                market_sd=scale,
                true_response_at_anchor=1.0,
                population_target=closed_form,
                quadrature_target=float(mean),
                packet_target=float(target),
                packet_effective_size=float(ess),
                nearest_distance=float(nearest),
                n_complete=len(factors),
                local_linear_target=float(coefficients[0]),
            )
        )
    return checks


def fit_anchor_bank(reference, rng):
    distances = cdist(reference, reference)
    medoids = [int(rng.integers(len(reference)))]
    while len(medoids) < N_ANCHORS:
        medoids.append(int(distances[:, medoids].min(axis=1).argmax()))
    for _ in range(100):
        assignments = distances[:, medoids].argmin(axis=1)
        updated = []
        for anchor_id in range(N_ANCHORS):
            members = np.flatnonzero(assignments == anchor_id)
            within = distances[np.ix_(members, members)]
            updated.append(int(members[within.sum(axis=1).argmin()]))
        if medoids == updated:
            break
        medoids = updated
    else:
        raise AssertionError("Medoids failed to converge on the frozen reference")
    nearest = distances[:, medoids].min(axis=1)
    bandwidth = max(0.25, np.median(nearest[nearest > 0]))
    return reference[medoids], medoids, float(bandwidth)


def packet_teacher(factors, anchors, bandwidth, slopes):
    # Axes are packet, anchor, day. Synthetic packets have all 20 observed pairs.
    diff = factors[:, None, :, :] - anchors[None, :, None, :]
    squared = np.einsum("...c,...c->...", diff, diff)
    weights = gaussian_weights_squared_distance(squared, bandwidth)
    effective_size = 1 / np.sum(weights**2, axis=-1)
    supported = (effective_size >= 4) & (squared.min(axis=-1) <= bandwidth**2)
    responses = factors @ slopes
    targets = np.einsum("pad,pd->pa", weights, responses)
    return targets, supported


def summarize_support(mask):
    counts = mask.sum(axis=1)
    return dict(
        n_packets=len(mask),
        count_by_number_of_supported_anchors=np.bincount(
            counts, minlength=N_ANCHORS + 1
        ).tolist(),
        packets_with_four_or_more=int((counts >= 4).sum()),
        fraction_with_four_or_more=float((counts >= 4).mean()),
        per_anchor_coverage=mask.mean(axis=0).tolist(),
    )


def centered_distances(first, second, mask):
    eligible = mask.sum(axis=1) >= 4
    assert eligible.any()
    common = mask[eligible]
    # Center both curves in the identical uniform distribution on common anchors.
    delta = (second - first)[eligible]
    counts = common.sum(axis=1)
    center = (delta * common).sum(axis=1) / counts
    return np.sqrt(((delta - center[:, None]) ** 2 * common).sum(axis=1) / counts)


def run():
    reference_rng = np.random.default_rng(REFERENCE_SEED)
    covariance = np.full((3, 3), 0.25)
    np.fill_diagonal(covariance, 1.0)
    transform = np.linalg.cholesky(covariance).T
    reference = reference_rng.standard_normal((1024, 3)) @ transform
    center, scale = reference.mean(axis=0), reference.std(axis=0)
    anchors, medoids, bandwidth = fit_anchor_bank(
        (reference - center) / scale, reference_rng
    )

    packet_rng = np.random.default_rng(PACKET_SEED)
    raw = packet_rng.standard_normal((N_PACKETS, N_DAYS, 3)) @ transform
    usual = (raw - center) / scale
    stressed = (raw * np.array([2.0, 1.0, 1.0]) - center) / scale
    slopes = np.array([0.8, -0.4, 0.25])
    changed_slopes = slopes + np.array([0.5, 0.0, 0.0])
    baseline, usual_mask = packet_teacher(usual, anchors, bandwidth, slopes)
    market_only, stressed_mask = packet_teacher(stressed, anchors, bandwidth, slopes)
    changed, control_mask = packet_teacher(usual, anchors, bandwidth, changed_slopes)
    np.testing.assert_array_equal(usual_mask, control_mask)
    common = usual_mask & stressed_mask
    null_distance = centered_distances(baseline, market_only, common)
    change_distance = centered_distances(baseline, changed, common)
    assert len(null_distance) == len(change_distance) and np.median(change_distance) > 0

    true_before = np.broadcast_to(anchors @ slopes, baseline.shape)
    true_after_change = np.broadcast_to(anchors @ changed_slopes, baseline.shape)
    # The volatility intervention preserves the generating law at every fixed anchor.
    oracle_null = centered_distances(true_before, true_before, common)
    oracle_change = centered_distances(true_before, true_after_change, common)
    return dict(
        scope="synthetic identity-valued response coordinate",
        reference_seed=REFERENCE_SEED,
        packet_seed=PACKET_SEED,
        scalar=check_scalar_targets(),
        n_reference=len(reference),
        n_days=N_DAYS,
        reference_medoid_indices=medoids,
        bandwidth=bandwidth,
        usual_support=summarize_support(usual_mask),
        volatility_shift_support=summarize_support(stressed_mask),
        common_support=summarize_support(common),
        paired_common_centered_rms_medians=dict(
            teacher_factor_volatility_change_only=float(np.median(null_distance)),
            teacher_planted_slope_change_only=float(np.median(change_distance)),
            true_response_factor_volatility_change_only=float(np.median(oracle_null)),
            true_response_planted_slope_change_only=float(np.median(oracle_change)),
        ),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
