"""Mechanism and information-boundary tests for the separate transfer study."""

import numpy as np
import torch

from company_transfer.common import CONFIG, read
from company_transfer.data import Cache, quarter_score, subset
from company_transfer.learning import ridge, ridge_predict, setup
from company_transfer.model import Pretrainer, whole_lineage_mask
from worldline_models.regularizers import SIGReg


def actual_batch():
    data = Cache("pretrain")
    ids = np.flatnonzero(data.arrays["role"] == "fit")
    rng = np.random.default_rng(153)
    rows = rng.choice(ids, 32, replace=False)
    return data, rows, data.h(rows)


def test_both_temporal_views_receive_real_gradients():
    setup(153)
    data, rows, history = actual_batch()
    model = Pretrainer(read(CONFIG))
    loss, values = model.jepa(history, data.future(rows, 60), 1, keep_gradients=True)
    loss.backward()
    assert torch.isfinite(loss)
    assert values["z"].grad.abs().sum() > 0
    assert values["u"].grad.abs().sum() > 0
    assert model.encoder.patch.weight.grad.abs().sum() > 0
    assert not any("teacher" in name for name, _ in model.named_parameters())


def test_whole_price_lineage_and_metadata_are_hidden():
    _, _, history = actual_batch()
    masked, hidden = whole_lineage_mask(history, 0)
    fields = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11]
    assert not masked["stock_mask"][..., fields].any()
    assert not masked["stock"][..., fields].any()
    assert not masked["counts"].any()
    assert hidden["stock"][..., fields].any()
    np.testing.assert_array_equal(masked["stock"][..., 8].numpy(), history["stock"][..., 8].numpy())
    filings, _ = whole_lineage_mask(history, 3)
    for key in ("facts", "facts_mask", "facts_known", "facts_age", "facts_period_age"):
        assert not filings[key].any()


def test_sigreg_penalizes_constant_codes_and_has_gradient():
    setup(153)
    gaussian = torch.randn(1024, 128, requires_grad=True)
    constant = torch.ones(1024, 128)
    a, b = SIGReg(128)(gaussian), SIGReg(128)(constant)
    assert a < b
    a.backward()
    assert gaussian.grad.abs().sum() > 0


def test_target_views_are_disjoint_and_do_not_carry_long_history():
    data, rows, _ = actual_batch()
    for horizon in (20, 60, 120):
        future = data.future(rows, horizon)
        assert future["stock"].shape == (len(rows), horizon, 12)
        assert not future["stock_mask"][..., 4:8].any()
        assert not future["stock_mask"][:, :19, 1].any()
        assert not future["facts_mask"].any()
        assert not future["counts"].any()


def test_frozen_ridge_can_recover_information_in_a_state():
    rng = np.random.default_rng(153)
    x = rng.normal(size=(400, 8))
    y = x[:, 0] - 2 * x[:, 3] + .02 * rng.normal(size=400)
    fit = ridge(x[:300], y[:300], .1)
    prediction = ridge_predict(fit, x[300:])[:, 0]
    assert np.mean((prediction - y[300:])**2) < .002


def test_scarcity_is_nested_and_does_not_use_outcome():
    data = Cache("fit")
    a, b, c = (set(subset(data, f, 153)) for f in (.25, .5, 1))
    assert a < b < c and len(c) == len(data)


def test_calendar_balance_and_missing_groups():
    value = quarter_score(np.array([1., 1., 1., 5.]), np.array(["a", "a", "a", "b"]))
    assert value == 3
    value = quarter_score(np.array([1., 100., 5.]), np.array(["a", "a", "b"]), np.array([True, False, True]))
    assert value == 3
