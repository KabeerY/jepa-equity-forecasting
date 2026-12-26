"""Full-estimator geometry and changed observation-map tests."""

import numpy as np
import torch

from response_function_v2.evaluate import load_model
from response_function_v2.train import load_data
from response_function_v3.common import BASE
from response_function_v3.estimator import Estimator
from response_function_v3.geometry import qr_fit, torch_fit, torch_whiten


def test_complete_estimator_is_invariant_on_reference_and_independent_queries():
    ref = load_data("synthetic_reference")
    data = {
        k: v[:8]
        for k, v in load_data("synthetic_validation").items()
        if k in ("f", "y", "mask")
    }
    rng = np.random.default_rng(152151)
    maxima = []
    for size in (8, 16):
        model, _ = load_model(BASE / f"coders/b{size}_151151", "financial")
        original = Estimator(ref, model)
        transforms = []
        for scale in (0.5, 2.0):
            diagonal = np.ones(size)
            diagonal[4:] = scale
            transforms.append(np.diag(diagonal))
        transforms.append(np.eye(size)[:, rng.permutation(size)])
        transforms.append(np.linalg.qr(rng.normal(size=(size, size)))[0])
        query = np.concatenate((ref["queries"], rng.normal(size=(32, 3))))
        for debias in (False, True):
            baseline = original.estimate(data, 1.0, debias, query)["prediction"]
            for transform in transforms:
                changed = Estimator(ref, model, transform=transform).estimate(
                    data, 1.0, debias, query
                )["prediction"]
                error = np.max(abs(changed - baseline))
                maxima.append(error)
                assert error <= 1e-7 * max(1, abs(baseline).max())
    assert np.isfinite(maxima).all()


def test_bias_reduction_and_changed_linear_map_are_exact():
    rng = np.random.default_rng(152152)
    x = rng.normal(size=(2, 40, 4))
    truth = rng.normal(size=(4, 2))
    prior = np.zeros((4, 2))
    y = x @ truth
    mask = np.ones_like(y, bool)
    ridge, map0, c0 = qr_fit(x, y, mask, 10.0, prior, False)
    reduced, map1, c1 = qr_fit(x, y, mask, 10.0, prior, True)
    np.testing.assert_allclose(
        ridge - truth, -np.einsum("ndij,jd->nid", c0, truth), atol=1e-12
    )
    np.testing.assert_allclose(
        reduced - truth, -np.einsum("ndij,jd->nid", c1, truth), atol=1e-12
    )
    for n in range(2):
        v = x[n].T @ x[n] + 10 * np.eye(4)
        expected = (np.eye(4) + 10 * np.linalg.inv(v)) @ np.linalg.solve(v, x[n].T)
        np.testing.assert_allclose(map1[n, 0], expected, atol=1e-12)
    assert not np.allclose(map0, map1)


def test_masked_volume_preserves_returns_and_unsupported_rank_abstains():
    ref = load_data("synthetic_reference")
    data = {
        k: v[:4].copy()
        for k, v in load_data("synthetic_validation").items()
        if k in ("f", "y", "mask")
    }
    model, _ = load_model(BASE / "coders/b16_151151", "synthetic")
    estimator = Estimator(ref, model)
    a = estimator.estimate(data, 1.0, True)
    data["mask"][..., 1] = False
    data["y"][..., 1] = 0
    b = estimator.estimate(data, 1.0, True)
    np.testing.assert_allclose(
        a["prediction"][..., :3], b["prediction"][..., :3], atol=1e-12
    )
    assert not b["supported"][..., 3].any()

    class Duplicate(Estimator):
        def basis(self, f):
            return np.stack((np.ones(f.shape[:-1]), f[..., 0], f[..., 0]), -1)

    duplicate = Duplicate(ref, kind="duplicate")
    assert duplicate.rank["rank"] == 2
    assert not duplicate.estimate(data)["supported"].any()


def test_qr_autograd_matches_finite_differences_through_whitening():
    torch.manual_seed(152153)
    q = torch.randn(12, 4, dtype=torch.float64, requires_grad=True)
    b = torch.randn(2, 10, 4, dtype=torch.float64, requires_grad=True)
    y = torch.randn(2, 10, 2, dtype=torch.float64)
    mask = torch.ones_like(y, dtype=torch.bool)

    def function(q, b):
        w = torch_whiten(q)
        fitted = torch_fit(b @ w, y, mask, 1.0, debias=True)
        return (q @ w) @ fitted

    assert torch.autograd.gradcheck(
        function, (q, b), eps=1e-6, atol=2e-5, rtol=2e-4, fast_mode=True
    )


def test_qr_matches_independent_augmented_svd_and_query_poisoning():
    rng = np.random.default_rng(152154)
    x = rng.normal(size=(3, 30, 5))
    y = rng.normal(size=(3, 30, 4))
    mask = rng.random(y.shape) > 0.2
    prior = rng.normal(size=(5, 4))
    actual, _, _ = qr_fit(x, y, mask, 0.1, prior)
    for n in range(3):
        for d in range(4):
            use = mask[n, :, d]
            a = np.r_[x[n, use], np.sqrt(0.1) * np.eye(5)]
            b = np.r_[y[n, use, d], np.sqrt(0.1) * prior[:, d]]
            np.testing.assert_allclose(
                actual[n, :, d], np.linalg.lstsq(a, b, rcond=None)[0], atol=1e-12
            )
    ref = load_data("synthetic_reference")
    data = {
        k: v[:3].copy()
        for k, v in load_data("synthetic_validation").items()
        if k in ("f", "y", "mask")
    }
    est = Estimator(ref, kind="QUADRATIC")
    before = est.estimate(data)["prediction"]
    query = (np.arange(60) // 10) % 3 == 1
    data["y"][:, query] = 1e6
    np.testing.assert_allclose(before, est.estimate(data)["prediction"], atol=0, rtol=0)
