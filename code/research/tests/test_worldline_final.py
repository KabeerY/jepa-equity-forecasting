"""Final-run construct, information, distribution and actual gradient checks."""

import copy

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.stats import norm

from worldline_final.common import CONFIG, read, setup
from worldline_final.data import Dataset
from worldline_final.distributions import cdf, crps, log_prob, numpy_scores, quantile
from worldline_final.facts import extract
from worldline_final.model import ForecastModel, serving_state
from worldline_final.training import (
    epoch_order,
    make_model,
    model_spec,
)


@pytest.fixture(scope="module")
def sample():
    setup(161160)
    data = Dataset("fit", "X")
    ids = np.flatnonzero(data.data["role"] == "fit")
    good = ids[
        np.asarray(data.data["teacher_mask"][ids])
        & np.asarray(data.data["condition_mask"][ids, 2])
    ]
    rows = np.random.default_rng(161160).choice(good, 16, replace=False)
    return data, rows


def test_density_cdf_crps_moments_against_independent_integrals():
    w = torch.tensor([[0.3, 0.7]], dtype=torch.float64)
    m = torch.tensor([[-0.02, 0.03]], dtype=torch.float64)
    s = torch.tensor([[0.01, 0.08]], dtype=torch.float64)
    y = torch.tensor([0.015], dtype=torch.float64)

    def pdf(x):
        return 0.3 * norm.pdf(x, -0.02, 0.01) + 0.7 * norm.pdf(x, 0.03, 0.08)

    def independent_cdf(x):
        return 0.3 * norm.cdf(x, -0.02, 0.01) + 0.7 * norm.cdf(x, 0.03, 0.08)

    assert quad(pdf, -2, 2, epsabs=1e-12)[0] == pytest.approx(1, abs=1e-10)
    assert log_prob(y, w, m, s).item() == pytest.approx(np.log(pdf(0.015)), abs=1e-10)
    integrated = (
        quad(lambda x: independent_cdf(x) ** 2, -2, 0.015, epsabs=1e-12)[0]
        + quad(lambda x: (1 - independent_cdf(x)) ** 2, 0.015, 2, epsabs=1e-12)[0]
    )
    assert crps(y, w, m, s).item() == pytest.approx(integrated, abs=1e-10)
    values = [quantile(p, w, m, s).item() for p in [0.01, 0.1, 0.5, 0.9, 0.99]]
    assert np.diff(values).min() > 0
    for p, q in zip([0.01, 0.1, 0.5, 0.9, 0.99], values, strict=True):
        assert independent_cdf(q) == pytest.approx(p, abs=1e-10)
    score = numpy_scores(y.numpy(), [w.numpy(), m.numpy(), s.numpy()])
    expected = quad(lambda x: np.expm1(x) * pdf(x), -2, 2, epsabs=1e-12)[0]
    assert score["mean_capital_return"][0] == pytest.approx(expected, abs=1e-10)
    assert (1 - cdf(torch.zeros_like(y), w, m, s)).item() == pytest.approx(
        quad(pdf, 0, 2)[0], abs=1e-10
    )


def test_shared_layout_and_R_masks_every_expanded_value_age_flag(sample):
    data, rows = sample
    rich = data.batch(rows)
    core_data = Dataset("fit", "R", source=data.source)
    core = core_data.batch(rows)
    assert core["history"]["stock"].shape == rich["history"]["stock"].shape
    h = core["history"]
    for key, sl in (
        ("stock", slice(12, None)),
        ("stock_mask", slice(12, None)),
        ("stock_age", slice(12, None)),
        ("context", slice(8, None)),
        ("context_mask", slice(8, None)),
        ("context_age", slice(8, None)),
        ("facts", slice(8, None)),
        ("facts_mask", slice(8, None)),
        ("facts_known", slice(8, None)),
        ("facts_age", slice(8, None)),
        ("facts_period_age", slice(8, None)),
    ):
        assert not h[key][..., sl].any()
    for key in [k for k in h if k.startswith("filing_")]:
        assert not h[key].any()
    np.testing.assert_array_equal(core["target"].numpy(), rich["target"].numpy())


def test_issued_forecast_ignores_targets_realized_conditions_and_teacher(sample):
    setup(161160)
    data, rows = sample
    model = make_model(model_spec(), "cpu").eval()
    batch = data.batch(rows)
    before = model(batch)
    poisoned = copy.deepcopy(batch)
    for name in ("target", "condition", "fixed", "log_risk", "activity"):
        poisoned[name].fill_(999999)
    with torch.no_grad():
        for p in model.teacher.parameters():
            p.add_(100)
    after = model(poisoned)
    for key in ("weights", "location", "scale", "risk_delta", "activity"):
        assert torch.equal(before[key], after[key])


def test_masked_numeric_poison_cannot_change_encoder(sample):
    setup(161160)
    data, rows = sample
    model = make_model(model_spec(), "cpu").eval()
    batch = data.batch(rows)
    before = model(batch)
    for key in ("stock", "context", "facts"):
        mask = batch["history"][key + "_mask"]
        batch["history"][key][~mask] = float("nan")
    mask = batch["history"]["filing_mask"]
    batch["history"]["filing_values"][~mask] = float("nan")
    batch["prior"][~batch["prior_mask"]] = float("nan")
    after = model(batch)
    assert torch.equal(before["location"], after["location"])


def test_prior_revision_actual_gradient_cannot_redefine_anchor(sample):
    setup(161160)
    data, rows = sample
    model = make_model(model_spec(), "cpu")
    batch = data.batch(rows)
    _, stats = model.loss(batch, data.future(rows), "PRIOR_JEPA", 0.1)
    anchor = list(model.anchor.parameters())
    gradients = torch.autograd.grad(
        stats["revision_auxiliary"], anchor, allow_unused=True, retain_graph=True
    )
    assert all(value is None or not value.any() for value in gradients)
    actual = torch.autograd.grad(stats["anchor_auxiliary"], anchor, retain_graph=True)
    assert sum(value.abs().sum() for value in actual) > 0
    stats["auxiliary"].backward()
    assert model.encoder.patch.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.teacher.parameters())


def test_market_condition_routes_through_loading_but_is_detached(sample):
    setup(161160)
    data, rows = sample
    model = make_model(model_spec(), "cpu")
    batch = data.batch(rows)
    batch["condition"].requires_grad_(True)
    _, stats = model.loss(batch, data.future(rows), "MARKET_JEPA", 0.1)
    gradient = torch.autograd.grad(
        stats["auxiliary"], batch["condition"], allow_unused=True, retain_graph=True
    )
    assert gradient[0] is None or not gradient[0].any()
    stats["auxiliary"].backward()
    assert model.market_loading.weight.grad.abs().sum() > 0
    assert model.encoder.patch.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.teacher.parameters())


def test_future_view_only_return_activity_and_teacher_uses_values(sample):
    setup(161160)
    data, rows = sample
    model = make_model(model_spec(), "cpu").eval()
    future = data.future(rows)
    fields = [j for j in range(future["stock"].shape[-1]) if j not in (0, 8)]
    assert not future["stock_mask"][..., fields].any()
    for key in (
        "context_mask",
        "facts_known",
        "facts_mask",
        "filing_available",
        "filing_mask",
        "counts",
    ):
        assert not future[key].any()
    values = model.teacher(future)
    control = copy.deepcopy(future)
    control["stock"].zero_()
    without_values = model.teacher(control)
    assert (values - without_values).abs().max() > 1e-4


def test_widening_marginal_scale_does_not_improve_conditional_error(sample):
    setup(161160)
    data, rows = sample
    model = make_model(model_spec(), "cpu")
    batch = data.batch(rows)
    _, a = model.loss(batch)
    with torch.no_grad():
        model.decoder[-1].bias[4:6].add_(2)
    _, b = model.loss(batch)
    assert torch.equal(a["conditional"], b["conditional"])


def test_missing_activity_retains_return_and_risk_supervision(sample):
    setup(161160)
    data, rows = sample
    model = make_model(model_spec(), "cpu")
    batch = data.batch(rows)
    batch["activity_mask"].zero_()
    future = data.future(rows)
    future["stock_mask"][..., 8] = False
    future["stock"][..., 8] = 0
    loss, stats = model.loss(batch, future, "MARKET_JEPA", 0.01)
    assert torch.isfinite(loss) and torch.isfinite(stats["marginal"])
    assert stats["activity"] == 0
    assert stats["auxiliary"] > 0


def test_serving_export_has_no_future_encoder_statistics_or_optimizer(sample):
    setup(161160)
    data, rows = sample
    training = make_model(model_spec(), "cpu").eval()
    exported = serving_state(training)
    assert not any(
        k.startswith("teacher.") or "target_" in k or "optimizer" in k for k in exported
    )
    serving = ForecastModel(model_spec()).eval()
    serving.load_state_dict(exported)
    batch = data.batch(rows, with_targets=False)
    a, b = training(batch), serving(batch)
    assert torch.equal(a["location"], b["location"])
    assert torch.equal(a["scale"], b["scale"])


def test_batch_membership_invariance(sample):
    setup(161160)
    data, rows = sample
    model = make_model(model_spec(), "cpu").eval()
    batch = model(data.batch(rows, with_targets=False))
    one = model(data.batch(rows[:1], with_targets=False))
    torch.testing.assert_close(
        one["location"], batch["location"][:1], rtol=1e-5, atol=1e-7
    )
    torch.testing.assert_close(one["scale"], batch["scale"][:1], rtol=1e-5, atol=1e-7)


def test_full_epoch_remainders_and_equal_date_weights(sample):
    data, _ = sample
    ids = np.flatnonzero(data.data["role"] == "fit")
    order = epoch_order(ids, np.random.default_rng(161160), read(CONFIG)["batch_size"])
    merged = np.concatenate(order)
    np.testing.assert_array_equal(np.sort(merged), ids)
    assert len(set(merged)) == len(ids)
    dates = data.data["date_index"][ids]
    totals = np.bincount(dates, weights=data.data["date_weight"][ids])
    assert totals[totals > 0].max() / totals[totals > 0].min() < 1.000001
    for j in range(data.group_weights.shape[1]):
        sums = np.bincount(dates, weights=data.group_weights[ids, j])
        assert sums[sums > 0].max() / sums[sums > 0].min() < 1.000001
        assert abs(sums.sum() / len(ids) - 1) < 1e-6


def test_masked_target_nan_cannot_poison_loss_or_gradients(sample):
    setup(161160)
    data, rows = sample
    model = make_model(model_spec(), "cpu")
    batch = data.batch(rows)
    for value, mask in (
        ("target", "target_mask"),
        ("condition", "condition_mask"),
        ("log_risk", "risk_mask"),
        ("activity", "activity_mask"),
        ("fixed", "fixed_mask"),
    ):
        batch[mask][0] = False
        batch[value][0] = float("nan")
    loss, _ = model.loss(batch, data.future(rows), "FIXED", 0.1)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )


def test_reserved_numeric_records_are_rejected_before_decode():
    blob = b'{"facts":{"us-gaap":{"Liabilities":{"units":{"USD":[{"val":THIS_IS_NOT_A_NUMBER,"end":"2021-12-31","filed":"2022-02-01","fy":2021,"form":"10-K","accn":"bad"},{"val":3.0,"end":"2020-12-31","filed":"2020-12-31","fy":2020,"form":"10-K","accn":"good"}]}}}}}'
    rows = extract(blob, "0000000001")
    assert len(rows) == 1 and rows[0]["value"] == 3.0


@pytest.mark.parametrize("backbone", ["attention", "gru", "tcn"])
def test_registered_backbones_share_heads_and_produce_finite_laws(sample, backbone):
    setup(161160)
    data, rows = sample
    model = make_model(model_spec(backbone=backbone), "cpu")
    batch = data.batch(rows)
    result = model(batch, batch["condition"])
    assert result["location"].shape == (len(rows), 3, 2)
    torch.testing.assert_close(result["weights"].sum(-1), torch.ones(len(rows), 3))
    assert torch.isfinite(result["location"]).all() and (result["scale"] > 0).all()


def test_fixed_and_je_pa_eligible_auxiliary_episode_support_match(sample):
    setup(161160)
    data, rows = sample
    model = make_model(model_spec(), "cpu")
    batch = data.batch(rows)
    batch["teacher_mask"].zero_()
    for objective in ("FIXED", "MARKET_JEPA", "PRIOR_JEPA"):
        _, stats = model.loss(batch, data.future(rows), objective, 0.1)
        assert stats["auxiliary"] == 0


def test_teacher_statistics_use_prior_batches_and_skip_missing_packets(sample):
    setup(161160)
    data, rows = sample
    model = make_model(model_spec(), "cpu")
    batch = data.batch(rows)
    before = model.target_mean.clone()
    _, stats = model.loss(batch, data.future(rows), "MARKET_JEPA", 0.1)
    assert torch.equal(before, model.target_mean)
    batch["teacher_mask"].zero_()
    model.after_step(stats, batch)
    assert torch.equal(before, model.target_mean)
    assert model.target_updates == 0
