"""Delivery-path dry runs use synthetic data or a temporary fit-era fixture."""

import json
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
import pytest

from worldline_final import change, economic
from worldline_final.assessment import paired_uncertainty, score
from worldline_final.common import RUN
from worldline_final.data import Dataset


def test_entire_statistical_change_pipeline_finishes_and_reuses_outputs(
    tmp_path, monkeypatch
):
    for name in ("normalization.json", "target_normalization.json"):
        (tmp_path / name).write_text((RUN / name).read_text())
    monkeypatch.setattr(change, "RUN", tmp_path)
    first = change.run({}, calibration_repetitions=1, test_repetitions=1)
    threshold = (tmp_path / "M6/thresholds.json").read_bytes()
    second = change.run({}, calibration_repetitions=1, test_repetitions=1)
    assert first["summary"] == second["summary"]
    assert threshold == (tmp_path / "M6/thresholds.json").read_bytes()
    assert len(first["summary"]) == 4
    assert all(len(worlds) == 11 for worlds in first["summary"].values())
    assert all(
        not gates["economic_identity_qualified"]
        for gates in first["qualification"].values()
    )


def test_registered_case_pipeline_keeps_unknown_comparators_unknown(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(161160)
    days, names = 1000, 2
    dates = (
        pd.bdate_range("2010-01-04", periods=days)
        .to_numpy()
        .astype("datetime64[D]")
        .astype(str)
    )
    factors = rng.normal(size=(days, 3)) * [0.01, 0.006, 0.005]
    returns = factors[:, 0, None] + rng.normal(scale=0.012, size=(days, names))
    (tmp_path / "physical").mkdir()
    np.save(tmp_path / "physical/log_returns.npy", returns)
    register = tmp_path / "registered_cases.json"
    register.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "symbol": "ACQUIRER",
                        "control": "COMPARATOR",
                        "completion_date": str(dates[650]),
                        "event": "synthetic test only",
                    }
                ]
            }
        )
    )
    source = SimpleNamespace(
        sessions=dates,
        roles=np.array(["fit", "issuer_holdout"]),
        arrays={"log_drivers": factors},
    )
    prior = np.zeros((days, names, 13), np.float32)
    prior[..., 1] = np.log(0.012)
    model = SimpleNamespace(
        source=source,
        names=np.array(["ACQUIRER", "COMPARATOR"]),
        prior=prior,
        eligibility=lambda *args: (True, None),
    )
    monkeypatch.setattr(economic, "RUN", tmp_path)
    monkeypatch.setattr(economic, "REGISTER", register)
    monkeypatch.setattr(
        economic, "reserved_relationships", lambda _: (["XLK", "XLF", "XLE"], factors)
    )
    monkeypatch.setattr(
        economic,
        "physical_profiles",
        lambda _, times, assets: {"beta": np.tile([1.0, 0, 0], (len(times), 1))},
    )
    result = economic.run({"fixture": model})
    assessments = result["cases"][0]["financial_assessments"]
    assert (
        len(assessments) == 2 and assessments[1]["economic_change_label"] == "unknown"
    )
    assert not result["economic_identity_qualified"]
    for item in assessments:
        for row in item["models"]["fixture"]["frozen_physical_response"]:
            assert len(row["comparisons"]) == 2
            for comparison in row["comparisons"]:
                assert (
                    comparison["old_exposure_MSE"] == comparison["recent_exposure_MSE"]
                )


def test_immature_tails_do_not_warn_or_change_paired_gain():
    dates = pd.bdate_range("2023-01-03", periods=100).to_numpy().astype("datetime64[D]")
    control = np.ones((5, 100, 6))
    candidate = control * 0.9
    control[:, -19:, 2:] = np.nan
    candidate[:, -19:, 2:] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = paired_uncertainty(
            candidate, {"SUP": control}, dates, repetitions=32, block=21
        )
    for item in result["contrasts"]["SUP"].values():
        np.testing.assert_allclose(item["CI95"], [0.1, 0.1], atol=1e-12)


def test_supported_nonfinite_predictions_fail_instead_of_disappearing():
    data = Dataset("fit", "R")
    rows = np.flatnonzero((data.data["role"] == "fit") & data.data["teacher_mask"])[
        1000:1016
    ]

    fixture = SimpleNamespace(
        data={k: np.asarray(v[rows]).copy() for k, v in data.data.items()},
        fold="fit_fixture",
    )
    fixture.data["date_index"][:] = 0
    count = len(rows)
    shape = (count, 3, 1)
    parameters = (np.ones(shape), np.zeros(shape), np.full(shape, 0.02))
    aux = np.column_stack(
        (np.zeros(count), fixture.data["log_risk"], fixture.data["activity"])
    )
    parameters[1][0, 0] = np.nan
    with pytest.raises(FloatingPointError, match="marginal"):
        score(parameters, aux, fixture, "fit")
    parameters[1][0, 0] = 0
    aux[0, 0] = np.nan
    with pytest.raises(FloatingPointError, match="auxiliary"):
        score(parameters, aux, fixture, "fit")
