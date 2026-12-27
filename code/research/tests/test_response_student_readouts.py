from __future__ import annotations

import numpy as np
import torch
from scipy.integrate import quad
from scipy.stats import t

from behavior_completion.probability import crps_student
from response_student.readouts import Heads, conditional_error
from response_student.statistics import forecast_measures, paired


def test_fresh_head_real_update_and_masked_conditional_reduction():
    torch.manual_seed(151150)
    head = Heads()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    state, f = torch.randn(3, 64), torch.randn(3, 60, 3)
    target = torch.randn(3, 60, 4)
    mask = torch.ones_like(target, dtype=torch.bool)
    mask[:, :30, 3] = False
    forecast, prediction = head(state, f)
    before = head.forecast.weight.detach().clone()
    loss = (
        forecast.square().mean()
        + ((prediction - target) ** 2 * mask).sum() / mask.sum()
    )
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()
    )
    optimizer.step()
    assert not torch.equal(before, head.forecast.weight)
    observed = conditional_error(
        prediction.detach(), {"conditional": target, "conditional_mask": mask}
    )
    for i in range(3):
        for k in range(4):
            valid = mask[i, :, k]
            expected = (
                ((prediction.detach()[i, valid, k] - target[i, valid, k]) ** 2)
                .mean()
                .item()
            )
            np.testing.assert_allclose(observed[i, k], expected, rtol=1e-6)


def test_missing_forecast_outcomes_never_count_as_coverage_or_direction():
    result = forecast_measures(
        np.array([np.nan, 0.01]), np.zeros(2), np.full(2, 0.02), 5
    )
    assert all(np.isnan(v[0]) and np.isfinite(v[1]) for v in result.values())


def test_student_crps_matches_independent_distribution_integral():
    y, mu, scale, df = 0.013, 0.004, 0.025, 5
    distribution = t(df, loc=mu, scale=scale)
    left = quad(lambda x: distribution.cdf(x) ** 2, -np.inf, y, epsabs=1e-10)[0]
    right = quad(lambda x: (1 - distribution.cdf(x)) ** 2, y, np.inf, epsabs=1e-10)[0]
    np.testing.assert_allclose(
        crps_student(y, mu, scale, df), left + right, rtol=1e-7, atol=1e-9
    )


def test_paired_bootstrap_preserves_seed_date_ratio():
    baseline = np.ones((3, 17))
    dates = np.arange(17) * 10
    result = paired(0.9 * baseline, baseline, dates, 60, 0.975, 100)
    np.testing.assert_allclose(result["gain_percent"], 10.0)
    np.testing.assert_allclose(result["interval_percent"], [10.0, 10.0])
