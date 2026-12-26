"""Frozen function estimator, propagated covariance and explicit bias bounds."""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import t as student_t

from response_function_v2.controls import basis as analytic_basis, obs, obs_mask
from response_function_v2.model import blocked_support, tensor_batch

from .geometry import qr_fit, whiten


class Estimator:
    def __init__(
        self, reference, model=None, kind="NEURAL", tolerance=1e-10, transform=None
    ):
        self.reference = reference
        self.model = model
        self.kind = kind
        self.transform = transform
        self.queries = np.asarray(reference["queries"], float)
        self.w, self.rank = whiten(self.basis(self.queries), tolerance)
        self.psi_reference = self.basis(reference["f"]) @ self.w
        self.phi_reference = self.features(reference["y"])
        self.mask_reference = obs_mask(reference["mask"])
        self.prior = qr_fit(
            self.psi_reference[None],
            self.phi_reference[None],
            self.mask_reference[None],
            0.1,
        )[0][0]

    def basis(self, f):
        if self.model is not None:
            with torch.no_grad():
                b = self.model.basis(torch.as_tensor(f, dtype=torch.float64)).numpy()
        elif self.kind == "QUADRATIC":
            shape = f.shape
            b = analytic_basis(np.asarray(f).reshape(-1, 3)).reshape(*shape[:-1], 10)
        elif self.kind == "KERNEL32":
            b = np.exp(
                -np.sum((np.asarray(f)[..., None, :] - self.queries) ** 2, -1) / 6
            )
        else:
            raise ValueError(self.kind)
        return b if self.transform is None else b @ self.transform

    @staticmethod
    def features(y):
        return obs(np.asarray(y, float))

    def estimate(
        self, data, penalty=1.0, debias=False, queries=None, oracle_features=None
    ):
        length = data["f"].shape[1]
        support = blocked_support(length).numpy()
        f = np.asarray(data["f"][:, support], float)
        y = np.asarray(data["y"][:, support], float)
        mask = obs_mask(data["mask"][:, support])
        features = (
            self.features(y)
            if oracle_features is None
            else np.asarray(oracle_features[:, support], float)
        )
        psi = self.basis(f) @ self.w
        gamma, mapping, shrink = qr_fit(
            psi, features, mask, penalty, self.prior, debias
        )
        query = np.asarray(self.queries if queries is None else queries, float)
        pq = self.basis(query) @ self.w
        pq = np.broadcast_to(pq, (len(f), *pq.shape)) if pq.ndim == 2 else pq
        prediction = pq @ gamma
        residual = (features - psi @ gamma) * mask
        h = np.einsum("nqr,ndrl->ndql", pq, mapping)
        influence = h * residual.transpose(0, 2, 1)[:, :, None]
        clusters = np.stack(
            [influence[..., i : i + 5].sum(-1) for i in range(0, len(f[0]), 5)], -1
        )
        count = mask.sum(1)
        edf = np.einsum("nlr,ndrl->nd", psi, mapping)
        correction = count / np.maximum(count - edf, 1)
        variance = (clusters**2).sum(-1).transpose(0, 2, 1) * correction[:, None]
        if clusters.shape[-1] > 1:
            variance *= clusters.shape[-1] / (clusters.shape[-1] - 1)
        qshrink = np.einsum("nqr,ndrs->ndqs", pq, shrink)
        bias_unit = np.sqrt((qshrink**2).sum(-1)).transpose(0, 2, 1)
        denominator = np.einsum("nqr,ndqr->ndq", pq, qshrink)
        prior_fraction = (
            np.sum(qshrink**2, -1) / np.maximum(denominator, 1e-12)
        ).transpose(0, 2, 1)
        centered = f - f.mean(1, keepdims=True)
        covariance = (
            np.einsum("nli,nlj->nij", centered, centered) / max(len(f[0]) - 1, 1)
            + 0.02 * np.eye(3)[None]
        )
        delta = (
            query[None] - f.mean(1)[:, None]
            if query.ndim == 2
            else query - f.mean(1)[:, None]
        )
        distance = np.einsum("nqi,nij,nqj->nq", delta, np.linalg.inv(covariance), delta)
        supported = (
            (count[:, None] >= 12)
            & (distance[..., None] <= 12)
            & (prior_fraction <= 0.6)
            & self.rank["full_rank"]
        )
        noise = (residual**2).sum(1) / np.maximum(count - edf, 1)
        critical = float(student_t.ppf(0.9, max(1, clusters.shape[-1] - 1)))
        return {
            "prediction": prediction,
            "variance": variance,
            "bias_unit": bias_unit,
            "supported": supported,
            "prior_fraction": prior_fraction,
            "outcome_noise": noise,
            "critical": critical,
            "rank": self.rank["rank"],
            "full_rank": self.rank["full_rank"],
        }


def intervals(out, radius):
    half = (
        out["critical"] * np.sqrt(np.maximum(out["variance"], 0))
        + radius * out["bias_unit"]
    )
    return out["prediction"] - half, out["prediction"] + half


def comparison(left, right, radius):
    valid = left["supported"][..., 0] & right["supported"][..., 0]
    variance = left["variance"][..., 0] + right["variance"][..., 0]
    scale = (
        np.sqrt(variance)
        + radius * (left["bias_unit"][..., 0] + right["bias_unit"][..., 0])
        + 0.001
    )
    contrast = (left["prediction"][..., 0] - right["prediction"][..., 0]) / scale
    n = valid.sum(1)
    statistic = np.sqrt(((contrast**2) * valid).sum(1) / np.maximum(n, 1))
    return statistic, n >= 8, valid.mean(1)


class LegacyEstimator:
    """The unmodified v2 identity-jitter control, including its old covariance."""

    def __init__(self, reference, model):
        self.reference = tensor_batch(reference)
        self.model = model
        self.queries = np.asarray(reference["queries"], float)
        self.rank = {
            "rank": model.basis_size,
            "dimension": model.basis_size,
            "full_rank": True,
            "legacy_coordinate_regularization": True,
        }

    def estimate(
        self, data, penalty=1.0, debias=False, queries=None, oracle_features=None
    ):
        assert not debias and oracle_features is None
        query = self.queries if queries is None else queries
        batch = tensor_batch(data)
        with torch.no_grad():
            result = self.model.estimate(
                batch,
                torch.as_tensor(query, dtype=torch.float64),
                self.reference,
                penalty,
                True,
            )
        values = {
            k: v.numpy()[..., :4]
            for k, v in result.items()
            if k
            in (
                "prediction",
                "mean_variance",
                "outcome_noise",
                "supported",
                "prior_fraction",
            )
        }
        n = int(blocked_support(data["f"].shape[1]).sum())
        return {
            "prediction": values["prediction"],
            "variance": values["mean_variance"],
            "bias_unit": np.zeros_like(values["prediction"]),
            "supported": values["supported"],
            "prior_fraction": values["prior_fraction"],
            "outcome_noise": values["outcome_noise"].mean(1),
            "critical": float(student_t.ppf(0.9, max(1, (n + 4) // 5 - 1))),
            "rank": self.model.basis_size,
            "full_rank": True,
        }
