"""Normalized Gaussian mixtures on log capital return, with analytic CRPS."""

from __future__ import annotations

import math

import numpy as np
import torch


def normal_cdf(x):
    return 0.5 * (1 + torch.erf(x / math.sqrt(2)))


def log_prob(y, weights, location, scale):
    z = (y[..., None] - location) / scale
    component = -0.5 * z.square() - scale.log() - 0.5 * math.log(2 * math.pi)
    return torch.logsumexp(weights.clamp_min(1e-12).log() + component, -1)


def absolute_normal_mean(delta, scale):
    z = delta / scale
    return scale * math.sqrt(2 / math.pi) * torch.exp(-0.5 * z.square()) + delta * (
        2 * normal_cdf(z) - 1
    )


def crps(y, weights, location, scale):
    first = (weights * absolute_normal_mean(y[..., None] - location, scale)).sum(-1)
    delta = location[..., :, None] - location[..., None, :]
    sd = torch.sqrt(scale[..., :, None].square() + scale[..., None, :].square())
    second = (
        weights[..., :, None] * weights[..., None, :] * absolute_normal_mean(delta, sd)
    ).sum((-1, -2))
    return first - 0.5 * second


def cdf(x, weights, location, scale):
    return (weights * normal_cdf((x[..., None] - location) / scale)).sum(-1)


def quantile(probability, weights, location, scale, iterations=56):
    lo = location.min(-1).values - 12 * scale.max(-1).values
    hi = location.max(-1).values + 12 * scale.max(-1).values
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        below = cdf(mid, weights, location, scale) < probability
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return 0.5 * (lo + hi)


def numpy_scores(y, parameters):
    """CPU float64 scoring, independent of device execution/reduction order."""
    y = torch.from_numpy(np.asarray(y, np.float64))
    w, m, s = (torch.from_numpy(np.asarray(x, np.float64)) for x in parameters)
    with torch.no_grad():
        result = {
            "nll": -log_prob(y, w, m, s),
            "crps": crps(y, w, m, s),
            "direction_probability": 1 - cdf(torch.zeros_like(y), w, m, s),
        }
        log_expectation = torch.logsumexp(
            w.clamp_min(1e-300).log() + m + 0.5 * s.square(), -1
        )
        if (log_expectation > 700).any():
            raise FloatingPointError("Exponential moment not numerically representable")
        result["mean_capital_return"] = torch.expm1(log_expectation)
        result["mean_log_return"] = (w * m).sum(-1)
        result["median_log_return"] = quantile(0.5, w, m, s)
        result["lower80"] = quantile(0.1, w, m, s)
        result["upper80"] = quantile(0.9, w, m, s)
    return {k: v.numpy() for k, v in result.items()}
