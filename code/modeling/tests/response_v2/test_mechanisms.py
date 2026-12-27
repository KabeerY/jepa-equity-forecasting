from dataclasses import replace

import numpy as np
import pytest
import torch

from worldline_models.response_v2.experiment import FitConfig, fit
from worldline_models.response_v2.mechanisms import (
    EpisodeCases,
    EpisodeOutcomes,
    analytic_distances,
    calibrated_detection,
    episode_correlations,
    exact_invariance,
    fit_episode_transforms,
    generate_episodes,
    learned_distances,
)
from worldline_models.response_v2.objectives import paired_loss
from worldline_models.response_v2.system import ForecastSystem


@pytest.fixture(scope="module")
def episodes():
    torch.set_num_threads(1)
    data = generate_episodes(8, namespace=61112201)
    transforms = fit_episode_transforms(data)
    cases = EpisodeCases(data, transforms)
    return data, transforms, cases, episode_correlations(cases)


def test_counterfactual_worlds_share_innovations_and_isolate_the_planted_change():
    stable = generate_episodes(8, namespace=61112211, world="stable")
    rotation = generate_episodes(8, namespace=61112211, world="beta_rotation")
    mixture = generate_episodes(8, namespace=61112211, world="factor_variance")
    np.testing.assert_array_equal(stable.factors, rotation.factors)
    np.testing.assert_array_equal(stable.returns[:, :64], rotation.returns[:, :64])
    np.testing.assert_array_equal(stable.returns[:, :, 8:], rotation.returns[:, :, 8:])
    np.testing.assert_array_equal(stable.before, mixture.after)
    np.testing.assert_array_equal(stable.factors[:, :64], mixture.factors[:, :64])
    np.testing.assert_allclose(mixture.factors[:, 64:, 0], 2 * stable.factors[:, 64:, 0])


def test_exact_common_question_invariance_and_oracle_positive_control():
    result = exact_invariance()
    assert result["common_Q_slope_max_distance_under_factor_variance"] <= 1e-12
    assert result["raw_cross_covariance_distance_under_factor_variance"] > 0
    assert result["oracle_response_distance_under_rotation"] > 0


def test_shared_optimization_path_consumes_actual_episode_features(episodes, tmp_path):
    data, transforms, cases, correlations = episodes
    outcomes = EpisodeOutcomes(cases)
    origins = np.asarray([83, 103, 211, 231])
    model = ForecastSystem(transforms, "A3")
    proper, aux, record = paired_loss(
        model,
        cases,
        outcomes,
        origins[:2],
        correlations,
        step=1,
        seed=61111,
        through=transforms.fit_through,
        count=8,
    )
    (proper + 0.1 * aux).backward()
    assert torch.isfinite(proper) and torch.isfinite(aux)
    assert model.core.asset.project.weight.grad.norm() > 0
    assert any(v["supported_assets"] for v in record["leads"])
    result = fit(
        cases,
        outcomes,
        origins,
        correlations,
        FitConfig(
            "A3",
            steps=3,
            warmup=1,
            batch_dates=2,
            scenarios=8,
            calibration_batches=1,
            through=transforms.fit_through,
        ),
        tmp_path,
        data_contract={"evidence": "synthetic_fixture", "generator_data_hash": data.content_hash},
    )
    assert result["completed_steps"] == 3


def test_episode_inference_cannot_read_future_or_private_coefficients(episodes):
    data, transforms, cases, correlations = episodes
    changed_r, changed_f = data.returns.copy(), data.factors.copy()
    changed_r[:, 84:] *= 2
    changed_f[:, 84:] *= 2
    changed = replace(
        data, returns=changed_r, factors=changed_f, before=data.before + 100, after=data.after - 100
    )
    other = EpisodeCases(changed, transforms)
    first, issues, names = cases.batch([83], lead=0, training=False)
    second, _, _ = other.batch([83], lead=0, training=False)
    for field in ("values", "mask", "context", "context_mask", "past_responses", "factor_history"):
        torch.testing.assert_close(getattr(first, field), getattr(second, field), rtol=0, atol=0)
    first_draws = cases.scenario_inputs(
        issues, names, np.asarray(correlations["residual"]), count=8, seed=1
    )
    second_draws = other.scenario_inputs(
        issues, names, np.asarray(correlations["residual"]), count=8, seed=1
    )
    for a, b in zip(first_draws, second_draws, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_fit_units_and_peer_channels_ignore_heldout_episode_values(episodes):
    data, transforms, cases, _ = episodes
    changed = data.returns.copy()
    changed[:, :, ~cases.fit_assets] *= 2
    second = fit_episode_transforms(replace(data, returns=changed))
    assert transforms.to_dict() == second.to_dict()


def test_weak_support_abstains_and_random_state_fails_oracle_detection():
    null = analytic_distances(generate_episodes(32, namespace=61112221, world="stable"))
    weak = analytic_distances(generate_episodes(32, namespace=61112231, world="weak_support"))
    assert not weak["supported"].any()
    changed = analytic_distances(generate_episodes(32, namespace=61112231, world="beta_rotation"))
    oracle = calibrated_detection(
        null["distances"]["oracle"],
        changed["distances"]["oracle"],
        changed["supported"],
        world="beta_rotation",
        namespace=61112231,
    )
    random = calibrated_detection(
        null["distances"]["randomized_state"],
        changed["distances"]["randomized_state"],
        changed["supported"],
        world="beta_rotation",
        namespace=61112231,
    )
    assert oracle["planted_beta_detection_rate"] == 1
    assert random["planted_beta_detection_rate"] < 0.15


def test_learned_curve_queries_keep_valid_state_and_anchor_shapes(episodes):
    _, transforms, cases, _ = episodes
    model = ForecastSystem(transforms, "A3")
    packet, slopes = learned_distances(model, cases)
    assert packet.shape == slopes.shape == (8, 32, 4)
    assert np.isfinite(packet).all() and np.isfinite(slopes).all()
