from dataclasses import replace

import numpy as np
import pytest
import torch

from worldline_models.response_v2.cases import CaseBook, OutcomeBook
from worldline_models.response_v2.experiment import FitConfig, fit, reload_model
from worldline_models.response_v2.features import compile_features, panel_from_frame
from worldline_models.response_v2.fixtures import fixture_frame
from worldline_models.response_v2.objectives import paired_loss, query_weights
from worldline_models.response_v2.system import ARMS, ForecastSystem, fit_correlations
from worldline_models.response_v2.transforms import fit_transforms
from worldline_models.response_v2.windows import SessionClock


@pytest.fixture(scope="module")
def system_data():
    torch.set_num_threads(1)
    frame, meta = fixture_frame(assets=8, start="2017-01-03", end="2019-12-31")
    clock = SessionClock()
    ids = tuple(meta["asset_ids"] + meta["factor_ids"])
    panel = panel_from_frame(
        frame, ids, tuple(meta["issuer_ids"]), clock, evidence="synthetic_fixture"
    )
    allowed = np.asarray([name not in meta["heldout_issuer_ids"] for name in panel.issuer_ids[:8]])
    features = compile_features(
        panel, tuple(meta["asset_ids"]), tuple(meta["factor_ids"]), allowed, clock
    )
    transforms = fit_transforms(features, allowed, clock, formation="2017-01-03")
    cases = CaseBook(features, transforms, allowed, formation="2017-01-03")
    outcomes = OutcomeBook(cases)
    origins, _ = outcomes.origins("2017-01-03", "2018-12-31", fit_only=True)
    return cases, outcomes, origins, fit_correlations(cases), meta


def test_training_excludes_heldout_and_both_leads_share_target(system_data):
    cases, outcomes, origins, _, _ = system_data
    selected = origins[100:102]
    first, issues1, names = cases.batch(selected, lead=1, training=True)
    revised, issues0, names0 = cases.batch(selected, lead=0, training=True)
    np.testing.assert_array_equal(issues1 + 1, issues0)
    np.testing.assert_array_equal(names0, names)
    assert cases.fit_assets[names].all()
    assert first.values.shape == revised.values.shape
    labels = outcomes.batch(selected, names, through="2018-12-31")
    assert labels.daily.shape == (2, len(names), 21)
    assert labels.valid.all()
    assert all(
        cases.clock.shift(cases.features.panel.sessions[t], 21) <= "2018-12-31" for t in origins
    )


@pytest.mark.parametrize("arm", ARMS)
def test_all_objectives_have_finite_shared_gradients_and_detached_teachers(system_data, arm):
    cases, outcomes, origins, correlations, _ = system_data
    torch.manual_seed(61111)
    model = ForecastSystem(cases.transforms, arm)
    proper, aux, support = paired_loss(
        model,
        cases,
        outcomes,
        origins[100:102],
        correlations,
        step=10,
        seed=61111,
        through="2018-12-31",
        count=8,
    )
    (proper + 0.1 * aux).backward()
    assert torch.isfinite(proper) and torch.isfinite(aux)
    assert model.core.asset.project.weight.grad.norm() > 0
    assert all(p.grad is None for p in model.core.teacher.parameters())
    if arm not in ("D0", "A0"):
        assert sum(item["supported_assets"] for item in support["leads"]) > 0


def test_direct_operational_paths_do_not_receive_realized_factor_labels(system_data):
    cases, _, origins, correlations, _ = system_data
    history, issues, names = cases.batch(origins[100:102], lead=1, training=True)
    factors, noise = cases.scenario_inputs(
        issues, names, np.asarray(correlations["direct"]), count=8, seed=9
    )
    model = ForecastSystem(cases.transforms, "D0")
    state = model.encode(history)
    first = model.paths(state, factors, noise, lead=1)
    second = model.paths(state, factors + 1, noise, lead=1)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert not torch.equal(
        model.paths(state, factors, noise, lead=1, conditional=True),
        model.paths(state, factors + 1, noise, lead=1, conditional=True),
    )
    expected = (
        state.direct_intercept[:, None, :, None] + state.direct_scale[:, None, :, None] * noise
    )[..., 1:21]
    torch.testing.assert_close(first, (expected * model.return_unit).clamp_min(-1))


def test_serving_and_prior_never_read_the_outcome_store(system_data, monkeypatch):
    cases, _, origins, correlations, _ = system_data
    issue = int(origins[110])

    def forbidden(*args, **kwargs):
        raise AssertionError("Serving opened future outcome storage")

    monkeypatch.setattr(cases.features.panel, "realization", forbidden)
    monkeypatch.setattr(OutcomeBook, "packet", forbidden)
    local = CaseBook(cases.features, cases.transforms, cases.fit_assets, formation=cases.formation)
    history, issues, names = local.batch(np.array([issue]), lead=0, training=False)
    prior = torch.from_numpy(local.prior(issue)[None])
    model = ForecastSystem(cases.transforms, "A4")
    state = model.encode(history, prior)
    factors, noise = local.scenario_inputs(
        issues, names, np.asarray(correlations["residual"]), count=8, seed=19
    )
    assert torch.isfinite(model.paths(state, factors, noise, lead=0)).all()


def test_oof_prior_and_fit_dependence_ignore_heldout_and_future(system_data):
    cases, _, origins, correlations, meta = system_data
    f = cases.features
    issue = int(origins[150])
    changed = f.panel.prices.copy()
    changed[issue + 1 :] *= 19
    for n in np.flatnonzero(~cases.fit_assets):
        changed[:, f.asset_indices[n], :4] *= np.exp(np.arange(len(changed))[:, None] * 0.003)
    altered = compile_features(
        replace(f.panel, prices=changed),
        tuple(meta["asset_ids"]),
        tuple(meta["factor_ids"]),
        cases.fit_assets,
        cases.clock,
    )
    second = CaseBook(altered, cases.transforms, cases.fit_assets, formation=cases.formation)
    # Own held-out features may change that issuer's prediction; no held-out row
    # may change a prior weight or another fit issuer's forecast.
    np.testing.assert_array_equal(
        cases.prior(issue)[cases.fit_assets], second.prior(issue)[cases.fit_assets]
    )
    assert cases.prior_fit_hash(issue) == second.prior_fit_hash(issue)
    assert not np.array_equal(cases.history(issue)["values"], second.history(issue)["values"])
    # Future mutation is deliberately before the fixed fit end here, so it CAN
    # alter a full-fit law; verify the held-out-only version separately.
    changed = f.panel.prices.copy()
    for n in np.flatnonzero(~cases.fit_assets):
        changed[:, f.asset_indices[n], :4] *= np.exp(np.arange(len(changed))[:, None] * 0.003)
    heldout_features = compile_features(
        replace(f.panel, prices=changed),
        tuple(meta["asset_ids"]),
        tuple(meta["factor_ids"]),
        cases.fit_assets,
        cases.clock,
    )
    third = CaseBook(
        heldout_features, cases.transforms, cases.fit_assets, formation=cases.formation
    )
    assert fit_correlations(third) == correlations


def test_checkpoint_resume_reproduces_optimizer_ema_next_steps_and_draws(system_data, tmp_path):
    cases, outcomes, origins, correlations, _ = system_data
    selected = origins[100:112]
    config = FitConfig(
        "A3",
        steps=6,
        warmup=2,
        batch_dates=2,
        scenarios=8,
        calibration_batches=2,
        checkpoint_every=2,
    )
    contract = {"evidence": "synthetic_fixture", "fixture_id": "resume_test"}
    fit(cases, outcomes, selected, correlations, config, tmp_path / "whole", data_contract=contract)
    partial = fit(
        cases,
        outcomes,
        selected,
        correlations,
        config,
        tmp_path / "resumed",
        data_contract=contract,
        stop_after=3,
    )
    assert partial["completed_steps"] == 3
    fit(
        cases,
        outcomes,
        selected,
        correlations,
        config,
        tmp_path / "resumed",
        data_contract=contract,
    )
    first, first_saved = reload_model(tmp_path / "whole/last.pt", cases)
    second, second_saved = reload_model(tmp_path / "resumed/last.pt", cases)
    assert first_saved["records"] == second_saved["records"]
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)
    for key, state in first_saved["optimizer"]["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(
                value, second_saved["optimizer"]["state"][key][name], rtol=0, atol=0
            )
    batch, issues, names = cases.batch(selected[:2], lead=1, training=True)
    factors, noise = cases.scenario_inputs(
        issues, names, np.asarray(correlations["residual"]), count=16, seed=771
    )
    torch.testing.assert_close(
        first.paths(first.encode(batch), factors, noise, lead=1),
        second.paths(second.encode(batch), factors, noise, lead=1),
        rtol=0,
        atol=0,
    )


def test_forged_financial_authorization_flag_does_not_enable_fitting(system_data, tmp_path):
    cases, outcomes, origins, correlations, _ = system_data
    with pytest.raises(ValueError, match="verified historical manifest"):
        fit(
            cases,
            outcomes,
            origins[:2],
            correlations,
            FitConfig("A0", steps=2, warmup=1),
            tmp_path,
            data_contract={"evidence": "retrospective", "financial_training_authorized": True},
        )
    assert not (tmp_path / "last.pt").exists()


def test_checkpoint_rejects_changed_experiment(system_data, tmp_path):
    cases, outcomes, origins, correlations, _ = system_data
    config = FitConfig("A0", steps=3, warmup=1, batch_dates=2, scenarios=8, calibration_batches=1)
    data = {"evidence": "synthetic_fixture"}
    fit(
        cases,
        outcomes,
        origins[:3],
        correlations,
        config,
        tmp_path,
        data_contract=data,
        stop_after=1,
    )
    with pytest.raises(ValueError, match="immutable scientific contract"):
        fit(
            cases,
            outcomes,
            origins[:3],
            correlations,
            replace(config, seed=61112),
            tmp_path,
            data_contract=data,
        )


def test_fixed_queries_have_gross_one_and_disjoint_training_validation_pairs():
    queries = query_weights(tuple(f"FIXTURE_{i}" for i in range(8)))
    for values in queries.values():
        assert all(np.isclose(np.abs(v["weights"]).sum(), 1) for v in values)
    assert not {q["id"] for q in queries["train"]} & {q["id"] for q in queries["validation"]}


@pytest.fixture(scope="module")
def classical_data(system_data):
    from worldline_models.response_v2.classical import fit_classical
    from worldline_models.response_v2.evaluation import fit_metric_reference

    cases, outcomes, origins, correlations, _ = system_data
    model = fit_classical(cases, outcomes, origins, correlations, through="2018-12-31")
    reference = fit_metric_reference(cases, outcomes, origins, through="2018-12-31")
    return model, reference


def test_classical_controls_use_history_without_opening_outcomes(
    system_data, classical_data, monkeypatch
):
    from worldline_models.response_v2.classical import CLASSICAL, classical_forecast

    cases, outcomes, _, _, _ = system_data
    model, _ = classical_data
    origins, _ = outcomes.origins("2019-01-01", "2019-12-31")

    def forbidden(*args, **kwargs):
        raise AssertionError("Forecast opened outcome storage")

    monkeypatch.setattr(cases.features.panel, "realization", forbidden)
    for arm in CLASSICAL:
        first = classical_forecast(model, arm, cases, int(origins[30]), count=32)
        second = classical_forecast(model, arm, cases, int(origins[30]), count=32)
        assert first.paths.shape == (32, len(cases.asset_ids), 20)
        np.testing.assert_array_equal(first.paths, second.paths)
        assert first.supported.any()


def test_scores_keep_denominators_and_fixed_queries_do_not_reweight(system_data, classical_data):
    import pandas as pd

    from worldline_models.response_v2.classical import classical_forecast
    from worldline_models.response_v2.evaluation import aggregate, score_panel

    cases, outcomes, _, _, _ = system_data
    model, reference = classical_data
    origins, _ = outcomes.origins("2019-01-01", "2019-12-31")
    forecast = classical_forecast(model, "FACTOR", cases, int(origins[20]), count=32)
    n = int(np.flatnonzero(cases.fit_assets)[0])
    forecast.supported[n] = False
    forecast.reasons[n] = "explicit_missing_input"
    rows, joint = score_panel(cases, outcomes, forecast, reference, through="2019-12-31")
    frame = pd.DataFrame(rows)
    assert len(frame) == 3 * len(cases.asset_ids)
    assert not frame.loc[frame.security_id == cases.asset_ids[n], "supported"].any()
    assert all(
        not row["supported"] for row in joint if row["query_id"] == "equal_weight_all_declared_legs"
    )
    assert aggregate(frame)["supported_asset_horizons"] == int(frame.supported.sum())


def test_named_replay_has_shared_paths_immutable_summary_and_unknown_lead_reference(
    system_data, classical_data, tmp_path
):
    from worldline_models.response_v2.classical import classical_forecast
    from worldline_models.response_v2.forecasts import make_receipts

    cases, outcomes, _, _, _ = system_data
    model, _ = classical_data
    origins, _ = outcomes.origins("2019-01-01", "2019-12-31")
    forecast = classical_forecast(model, "FACTOR", cases, int(origins[30]), lead=1, count=32)
    name = cases.asset_ids[int(np.flatnonzero(forecast.supported & cases.fit_assets)[0])]
    first = make_receipts(cases, forecast, tmp_path, security_id=name)
    second = make_receipts(cases, forecast, tmp_path, security_id=name)
    assert first == second and len(first) == 3
    assert all(row["equivalent_value"] is None for row in first)
    assert all(row["case"]["evidence"] == "synthetic_fixture" for row in first)
    path = next(tmp_path.glob("*.npy"))
    np.testing.assert_array_equal(np.load(path), forecast.paths)


def test_late_labels_do_not_cross_the_fit_boundary(system_data):
    cases, _, origins, _, _ = system_data
    t = int(origins[-2])
    times = cases.features.panel.available_at.copy()
    n = int(np.flatnonzero(cases.fit_assets)[0])
    times[t + 1, int(cases.features.asset_indices[n])] = np.datetime64(
        "2019-01-10T23:00:00", "ns"
    ).astype(np.int64)
    altered = replace(cases.features, panel=replace(cases.features.panel, available_at=times))
    second = CaseBook(altered, cases.transforms, cases.fit_assets, formation=cases.formation)
    names = np.flatnonzero(cases.fit_assets)
    labels = OutcomeBook(second).batch(np.asarray([t]), names, through="2018-12-31")
    assert not labels.valid[0, np.flatnonzero(names == n)[0]]
    assert labels.valid.sum() == len(names) - 1


def test_display_calibration_does_not_mutate_raw_law_or_use_heldout_labels(
    system_data, classical_data
):
    import pandas as pd

    from worldline_models.response_v2.calibration import (
        apply_display_calibration,
        fit_display_calibration,
    )
    from worldline_models.response_v2.classical import classical_forecast
    from worldline_models.response_v2.evaluation import score_panel

    cases, outcomes, _, _, _ = system_data
    model, reference = classical_data
    origins, _ = outcomes.origins("2019-01-01", "2019-12-31")
    rows = []
    for t in origins[:42]:
        forecast = classical_forecast(model, "NO_CHANGE", cases, int(t), count=16)
        individual, _ = score_panel(cases, outcomes, forecast, reference, through="2019-12-31")
        rows.extend(individual)
    frame = pd.DataFrame(rows)
    original = frame.copy(deep=True)
    calibration = fit_display_calibration(frame, start="2019-01-01", end="2019-12-31")
    assert all(v["dates"] == 42 for v in calibration["horizons"].values())
    assert all(v["sign_status"] == "available" for v in calibration["horizons"].values())
    changed = frame.copy(deep=True)
    changed.loc[changed.issuer_fold == "heldout", "target_return"] = 99
    assert fit_display_calibration(changed, start="2019-01-01", end="2019-12-31") == calibration
    calibrated = apply_display_calibration(frame, calibration)
    pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_frame_equal(calibrated[frame.columns], frame)
    assert "display_sign_probability" in calibrated


def test_financial_gate_rejects_an_authorized_flag_without_evidence(tmp_path):
    import json

    from worldline_models.response_v2.qualification import (
        DataGateError,
        validate_financial_manifest,
    )

    path = tmp_path / "forged_manifest.json"
    path.write_text(json.dumps({"financial_training_authorized": True}))
    with pytest.raises(DataGateError, match="Missing verified-manifest fields"):
        validate_financial_manifest(tmp_path, path)


def test_signed_cash_spread_is_not_floored_at_minus_one():
    from worldline_models.response_v2.objectives import joint_crps

    draws = torch.tensor([[[-1.0, -1.0, -1.0], [9.0, 9.0, 9.0]]])
    actual = torch.tensor([[-1.0, 9.0]])
    value = joint_crps(
        draws, actual, torch.tensor([[True, True]]), [{"weights": [0.5, -0.5]}], torch.tensor(1.0)
    )
    assert value == 0


def test_both_evaluation_issue_times_follow_the_fit_boundary(system_data):
    cases, outcomes, _, _, _ = system_data
    origins, support = outcomes.origins("2019-01-01", "2019-12-31", evaluation=True)
    assert support["purged_issue_boundary_dates"] == 1
    assert all(cases.features.panel.sessions[t - 1] > cases.transforms.fit_through for t in origins)


def test_prior_parameters_freeze_at_fit_and_only_inputs_change_later(system_data):
    cases, _, _, _, _ = system_data
    end_fit = max(t for t, day in enumerate(cases.features.panel.sessions) if day <= "2018-12-31")
    end_eval = len(cases.features.panel.sessions) - 1
    assert cases.prior_fit_hash(end_fit) == cases.prior_fit_hash(end_eval)
    assert cases.prior_manifest()["updates_after_fit_boundary"] is False


@pytest.mark.parametrize("kind", ("state_only", "raw_history_summary", "full_reencode"))
def test_readout_controls_freeze_the_declared_computation(system_data, kind):
    from worldline_models.response_v2.repairs import RepairSystem

    cases, outcomes, origins, correlations, _ = system_data
    torch.manual_seed(61111)
    parent = {
        "contract": {"config": {"arm": "A3"}},
        "model": ForecastSystem(cases.transforms, "A3").state_dict(),
    }
    model = RepairSystem(cases.transforms, parent, kind)
    proper, aux, _ = paired_loss(
        model,
        cases,
        outcomes,
        origins[100:102],
        correlations,
        step=0,
        seed=61111,
        through="2018-12-31",
        count=8,
    )
    (proper + aux).backward()
    assert aux == 0
    assert model.core.head[0].weight.grad.norm() > 0
    if kind == "full_reencode":
        assert model.core.asset.project.weight.grad.norm() > 0
    else:
        assert model.core.asset.project.weight.grad is None
        assert len(model.frozen_states) > 0
    assert (model.raw_projection[0].weight.grad is not None) == (kind == "raw_history_summary")


def test_frozen_readout_resume_is_exact_with_a_cold_input_cache(system_data, tmp_path):
    from worldline_models.response_v2.repairs import RepairSystem

    cases, outcomes, origins, correlations, _ = system_data
    torch.manual_seed(61111)
    parent = {
        "contract": {"config": {"arm": "A3"}},
        "model": ForecastSystem(cases.transforms, "A3").state_dict(),
    }

    def factory():
        return RepairSystem(cases.transforms, parent, "raw_history_summary")

    config = FitConfig(
        "A0",
        steps=6,
        warmup=2,
        batch_dates=2,
        scenarios=8,
        calibration_batches=1,
        checkpoint_every=2,
    )
    data = {"evidence": "synthetic_fixture"}
    extra = {
        "factory": "RepairSystem_v1",
        "parent": "test_frozen_state",
        "kind": "raw_history_summary",
    }
    fit(
        cases,
        outcomes,
        origins[100:112],
        correlations,
        config,
        tmp_path / "whole",
        data_contract=data,
        model_factory=factory,
        extra_contract=extra,
    )
    fit(
        cases,
        outcomes,
        origins[100:112],
        correlations,
        config,
        tmp_path / "resumed",
        data_contract=data,
        model_factory=factory,
        extra_contract=extra,
        stop_after=3,
    )
    fit(
        cases,
        outcomes,
        origins[100:112],
        correlations,
        config,
        tmp_path / "resumed",
        data_contract=data,
        model_factory=factory,
        extra_contract=extra,
    )
    first, saved1 = reload_model(tmp_path / "whole/last.pt", cases, model_factory=factory)
    second, saved2 = reload_model(tmp_path / "resumed/last.pt", cases, model_factory=factory)
    assert saved1["records"] == saved2["records"]
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize("kind", ("D0_PLAIN", "D0_RANDOM", "D0_GRU"))
def test_direct_controls_share_heads_and_obey_encoder_gradient_rules(system_data, kind):
    from worldline_models.response_v2.temporal_controls import DirectControl

    cases, outcomes, origins, correlations, _ = system_data
    torch.manual_seed(61111)
    original = ForecastSystem(cases.transforms, "D0")
    torch.manual_seed(61111)
    model = DirectControl(cases.transforms, kind)
    for name, value in original.direct_head.state_dict().items():
        torch.testing.assert_close(value, model.direct_head.state_dict()[name], rtol=0, atol=0)
    proper, aux, _ = paired_loss(
        model,
        cases,
        outcomes,
        origins[100:102],
        correlations,
        step=0,
        seed=61111,
        through="2018-12-31",
        count=8,
        conditional_weight=0 if kind == "D0_PLAIN" else 0.5,
    )
    (proper + aux).backward()
    assert torch.isfinite(proper)
    encoder = model.core.asset
    if kind == "D0_RANDOM":
        assert all(p.grad is None for p in encoder.parameters())
    else:
        assert any(p.grad is not None and p.grad.norm() > 0 for p in encoder.parameters())


def test_a4_frozen_prior_serves_without_reopening_training_labels(system_data, monkeypatch):
    from worldline_models.response_v2.forecasts import neural_forecast

    cases, _, _, correlations, _ = system_data
    manifest = cases.prior_manifest()
    issue = next(
        t for t, day in enumerate(cases.features.panel.sessions) if day == "2019-06-03"
    )
    expected = cases.prior(issue)

    def forbidden(*args, **kwargs):
        raise AssertionError("Inference reconstructed a training outcome")

    monkeypatch.setattr(CaseBook, "prior", forbidden)
    monkeypatch.setattr(cases.features.panel, "step", forbidden)
    monkeypatch.setattr(cases.features.panel, "outcome_available_at", forbidden)
    local = CaseBook(cases.features, cases.transforms, cases.fit_assets, formation=cases.formation)
    np.testing.assert_array_equal(local.frozen_prior(issue, manifest), expected)
    model = ForecastSystem(cases.transforms, "A4")
    model.fitted_prior_manifest = manifest
    prediction = neural_forecast(model, local, issue, correlations, model_hash="test", count=8)
    assert prediction.supported.all() and np.isfinite(prediction.paths).all()


@pytest.mark.parametrize("changed", ("coefficients", "fit_issuer_ids", "fit_through"))
def test_a4_frozen_prior_rejects_mismatched_saved_weights(system_data, changed):
    import copy

    cases, _, _, _, _ = system_data
    manifest = copy.deepcopy(cases.prior_manifest())
    if changed == "coefficients":
        manifest[changed][0][0] += 1
    elif changed == "fit_issuer_ids":
        manifest[changed] = ["OTHER_ISSUER"]
    else:
        manifest[changed] = "2019-12-31"
    with pytest.raises(ValueError, match="model contract"):
        cases.frozen_prior(len(cases.features.panel.sessions) - 1, manifest)


def test_frozen_a4_prior_cannot_replace_prequential_fit_targets(system_data):
    cases, _, origins, _, _ = system_data
    with pytest.raises(ValueError, match="OOF training"):
        cases.frozen_prior(int(origins[100]), cases.prior_manifest())


def test_a4_checkpoint_restores_prior_for_a_cold_inference_object(
    system_data, tmp_path, monkeypatch
):
    from worldline_models.response_v2.forecasts import neural_forecast

    cases, outcomes, origins, correlations, _ = system_data
    config = FitConfig(
        "A4", steps=3, warmup=1, batch_dates=2, scenarios=8, calibration_batches=1
    )
    fit(cases, outcomes, origins[100:104], correlations, config, tmp_path,
        data_contract={"evidence": "synthetic_fixture"})
    local = CaseBook(cases.features, cases.transforms, cases.fit_assets, formation=cases.formation)

    def forbidden(*args, **kwargs):
        raise AssertionError("Restored A4 reopened training outcomes")

    monkeypatch.setattr(CaseBook, "prior", forbidden)
    monkeypatch.setattr(cases.features.panel, "step", forbidden)
    model, saved = reload_model(tmp_path / "last.pt", local)
    assert model.fitted_prior_manifest == saved["contract"]["prior_model"]
    issue = next(t for t, day in enumerate(local.features.panel.sessions) if day == "2019-06-03")
    prediction = neural_forecast(model, local, issue, correlations,
                                 model_hash=saved["contract_hash"], count=8)
    assert prediction.supported.all() and not local._prior_rows
