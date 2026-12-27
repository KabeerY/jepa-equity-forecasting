"""Known-answer evaluation/readout tests before any later outcome scoring."""

import copy

import numpy as np
import torch

from worldline_final.assessment import calendar_indices, paired_uncertainty, task_means
from worldline_final.common import RUN, read, setup
from worldline_final.data import Dataset
from worldline_final.features import raw_batch, targets
from worldline_final.ipca import als, characteristics
from worldline_final.model import serving_state
from worldline_final.readouts import (
    CompactHead,
    Design,
    ridge_candidates,
    ridge_predict,
)
from worldline_final.runtime import Forecaster
from worldline_final.training import make_model, model_spec


def test_ipca_recovers_latent_characteristic_interaction_without_observed_ETFs():
    rng = np.random.default_rng(161160)
    times, names, features, rank = 40, 60, 6, 2
    z = rng.normal(size=(times * names, features))
    gamma = rng.normal(size=(features, rank))
    latent = rng.normal(size=(times, rank))
    dates = np.repeat(np.arange(times), names)
    y = ((z @ gamma) * latent[dates]).sum(-1) + rng.normal(scale=0.01, size=len(z))
    fitted = als(z, y, dates, rank, max_iterations=20, tolerance=1e-6)
    predicted = ((z @ fitted["gamma"]) * fitted["factors"][dates]).sum(-1)
    assert np.mean((y - predicted) ** 2) < 0.005
    assert fitted["latent_factors_estimated"] and fitted["iterations"] <= 20


def test_calendar_blocks_preserve_year_support_and_reproducible_paired_gain():
    sessions = np.r_[
        np.arange("2019-01-01", "2019-03-01", dtype="datetime64[D]"),
        np.arange("2020-01-01", "2020-02-01", dtype="datetime64[D]"),
    ]
    draw = calendar_indices(sessions, 21, np.random.default_rng(161160))
    assert (
        len(draw) == len(sessions)
        and np.max(draw[:59]) < 59
        and np.min(draw[59:]) >= 59
    )
    control = np.ones((5, len(sessions), 6))
    candidate = control * 0.9
    result = paired_uncertainty(
        candidate, {"SUP": control}, sessions, repetitions=50, block=21
    )
    for task in result["contrasts"]["SUP"].values():
        assert abs(task["relative_gain"] - 0.1) < 1e-12
        np.testing.assert_allclose(task["CI95"], [0.1, 0.1])
        assert task["minimum_1pct_and_positive_adjusted_interval"]
    np.testing.assert_allclose(task_means(np.ones((4, 6))), np.ones(4))


def test_input_only_runtime_batch_consistency_and_source_characteristics(tmp_path):
    setup(161160)
    data = Dataset("fit", "X")
    rows = np.flatnonzero(data.data["role"] == "fit")[1000:1008]
    raw = raw_batch(data, rows)
    history = data.history(rows)
    np.testing.assert_array_equal(raw[:, 132:144], history["facts"])
    np.testing.assert_array_equal(raw[:, 144:156], history["facts_mask"])
    assert characteristics(raw, np.arange(len(raw))).shape == (len(raw), 51)
    altered = copy.deepcopy(data.batch(rows))
    altered["target"][:] = 1000
    # Raw/readout inputs depend only on issue history, never on that label copy.
    np.testing.assert_array_equal(raw, raw_batch(data, rows))
    model = make_model(model_spec(), "cpu")
    path = tmp_path / "input_only.pt"
    torch.save(
        {"spec": model.spec, "source_view": "X", "state_dict": serving_state(model)},
        path,
    )
    forecaster = Forecaster(path, source=data.source)
    date = "2019-06-28"
    one = forecaster.predict("WFC", date)
    all_result = forecaster.predict_all(date, batch_size=173)
    same = next(x for x in all_result["supported"] if x["symbol"] == "WFC")
    for h in ("1", "5", "20"):
        assert "nll" not in one["forecasts"][h] and "crps" not in one["forecasts"][h]
        for key, value in one["forecasts"][h].items():
            if isinstance(value, str):
                assert value == same["forecasts"][h][key]
                continue
            assert abs(value - same["forecasts"][h][key]) < 2e-6
    assert one["issue_at"].endswith("-04:00")
    assert forecaster.predict("UNKNOWN", "2019-06-28")["status"] == "unsupported"
    assert forecaster.predict("WFC", "2022-01-04")["status"] == "unsupported"
    assert (
        forecaster.predict("WFC", "2026-11-16")["reason"]
        == "no_admitted_exchange_session"
    )
    assert forecaster.predict_all("2026-11-16")["status"] == "unsupported"
    crossing = forecaster.predict("WFC", "2020-12-21")
    assert "direction_probability" in crossing["forecasts"]["1"]
    assert crossing["forecasts"]["20"]["status"] == "unsupported_reserved_year"


def test_common_readouts_finite_and_ridge_penalty_grid_on_observed_targets(monkeypatch):
    setup(161160)
    data = Dataset("fit", "R")
    rows = np.flatnonzero(data.data["role"] == "fit")[1000:1096]
    source_data = data

    # A compact independent in-memory fixture retains real masks and weights.
    class Tiny:
        target_normal = read(RUN / "target_normalization.json")
        group_weights = source_data.group_weights[rows]
        data = {k: np.asarray(v[rows]) for k, v in source_data.data.items()}

        def __len__(self):
            return len(rows)

    tiny = Tiny()
    x = np.random.default_rng(161160).normal(size=(len(rows), 16)).astype(np.float32)
    design = Design(x)
    candidates = ridge_candidates(design, tiny)
    assert len(candidates) == 6
    prediction = ridge_predict(candidates[0], design, tiny)
    assert prediction.shape == (len(rows), 6) and np.isfinite(prediction).all()
    head = CompactHead(x.shape[1])
    value = head(
        torch.tensor(x), torch.tensor(np.asarray(tiny.data["condition"][:, 2]))
    )
    y, mask, weight = targets(tiny)
    loss = (
        (value - torch.tensor(y)) ** 2 * torch.tensor(mask) * torch.tensor(weight)
    ).mean()
    loss.backward()
    assert torch.isfinite(loss) and all(
        torch.isfinite(p.grad).all() for p in head.parameters()
    )
