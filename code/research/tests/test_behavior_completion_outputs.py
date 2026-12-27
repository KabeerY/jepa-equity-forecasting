"""Independent checks for probabilistic scoring and issued-time uncertainty."""

import numpy as np
from scipy.integrate import quad
from scipy.stats import t

from behavior_completion.probability import (
    calibrate,
    crps_student,
    issue_total_rms,
    weighted_quantile,
)
from information_expansion.controls import date_weights


def test_student_crps_matches_independent_quantile_integral():
    for df, mu, scale, y in [
        (5, 0.01, 0.02, -0.03),
        (7, 0.0, 0.1, 0.0),
        (20, 0.03, 0.04, 0.2),
    ]:
        cut = float(t.cdf((y - mu) / scale, df))

        def integrand(p):
            error = y - (mu + scale * t.ppf(p, df))
            return 2 * error * (p - float(error < 0))

        independent = quad(integrand, 0, 1, points=[cut], epsabs=1e-10, limit=150)[0]
        assert abs(crps_student(y, mu, scale, df) - independent) < 1e-8


def test_calibration_quantile_preserves_equal_date_weight_with_unequal_counts():
    issues = np.r_[np.zeros(100, dtype=int), np.ones(1, dtype=int)]
    values = np.r_[np.ones(100), 10.0]
    assert weighted_quantile(values, date_weights(issues), 0.8) == 10.0


def test_calibration_does_not_fit_heldout_labels():
    y = np.array([0.01, 0.02, 0.03, 0.04, 10.0])
    mask = np.array([True, True, True, True, False])
    issue = np.arange(5)
    before, _ = calibrate(y, np.zeros(5), np.ones(5) * 0.02, issue, mask, 7)
    y[-1] = -1000
    after, _ = calibrate(y, np.zeros(5), np.ones(5) * 0.02, issue, mask, 7)
    assert before == after


def test_issued_total_rms_has_no_current_or_future_price_dependency():
    class View:
        pass

    view = View()
    rng = np.random.default_rng(141154)
    view.arrays = {"stock": rng.normal(0, 0.01, (500, 3, 12))}
    view.normalization = {"pooled_return_scale": 0.02}
    before = issue_total_rms(view, 400, np.array([0, 2]))
    view.arrays["stock"][400:] = 1e8
    np.testing.assert_array_equal(before, issue_total_rms(view, 400, np.array([0, 2])))
    view.arrays["stock"][390:399, :, 0] *= 10
    assert not np.array_equal(before, issue_total_rms(view, 400, np.array([0, 2])))
