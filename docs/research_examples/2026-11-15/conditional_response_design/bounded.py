"""Conditional-moment falsifier; not a replication of a published WGCM test."""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from run import ROOT, density, query, response


def propensity_fit(x, y):
    scale = np.maximum(x.std(0), 0.1)
    scale[0] = 1
    xx = x / scale
    penalty = np.ones(xx.shape[1])
    penalty[0] = 0

    def fun(w):
        v = xx @ w
        loss = np.logaddexp(0, v).sum() - y @ v + 0.5 * np.sum(penalty * w * w)
        gradient = xx.T @ (expit(v) - y) + penalty * w
        return loss, gradient

    fitted = minimize(
        fun,
        np.zeros(xx.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200, "ftol": 1e-10},
    )
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return fitted.x / scale


def statistic(a):
    return np.max(np.abs(a.mean(0)) / (a.std(0, ddof=1) / np.sqrt(len(a)) + 1e-12))


def main():
    started = time.monotonic()
    cfg = json.loads((ROOT / "bounded_protocol.json").read_text())
    worlds = json.loads((ROOT / "protocol.json").read_text())["environments"]
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    cutoff = float(norm.ppf(1 - 0.05 / 12))
    for n in cfg["packet_lengths_per_period"]:
        for world, p in worlds.items():
            s = np.array(p["scales"])
            rho = p["rho"]
            change = p["sector_change"]
            cov = np.outer(s, s) * np.array([[1, rho], [rho, 1]])
            counts = {method: 0 for method in cfg["methods"]}
            for _ in range(cfg["replications"]):
                x = np.concatenate(
                    [rng.normal(size=(n, 2)), rng.multivariate_normal([0, 0], cov, n)]
                )
                period = np.repeat([0.0, 1.0], n)
                y = response(x) + change * period * x[:, 1] + rng.normal(0, 0.5, 2 * n)
                design = query(x)
                b = np.tanh(x)
                q = np.column_stack(
                    [
                        np.ones(2 * n),
                        b[:, 0],
                        b[:, 1],
                        b[:, 0] * b[:, 1],
                        b[:, 0] ** 2,
                        b[:, 1] ** 2,
                    ]
                )
                p0 = density(x, np.zeros(2), np.eye(2))
                p1 = density(x, np.zeros(2), cov)
                true_e = p1 / (p0 + p1)
                true_m = response(x) + true_e * change * x[:, 1]
                fit_e = np.empty(2 * n)
                fit_m = np.empty(2 * n)
                for fold in [0, 1]:
                    test = np.arange(2 * n) % 2 == fold
                    train = ~test
                    fit_e[test] = expit(
                        design[test] @ propensity_fit(design[train], period[train])
                    )
                    beta = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
                    fit_m[test] = design[test] @ beta
                moments = {
                    "raw_response_moments": q * ((period - 0.5) * y)[:, None],
                    "orthogonal_oracle_propensity": q
                    * ((period - true_e) * (y - fit_m))[:, None],
                    "orthogonal_estimated_propensity": q
                    * ((period - fit_e) * (y - fit_m))[:, None],
                    "orthogonal_oracle_outcome": q
                    * ((period - 0.5) * (y - true_m))[:, None],
                }
                for method, a in moments.items():
                    counts[method] += statistic(a) > cutoff
            for method, k in counts.items():
                rows.append(
                    {
                        "packet_length_per_period": n,
                        "world": world,
                        "method": method,
                        "rejections": int(k),
                        "replications": cfg["replications"],
                        "fraction": k / cfg["replications"],
                    }
                )
    result = {
        "scope": "bounded synthetic moment diagnostic; not sequential test or learned JEPA",
        "protocol_sha256": hashlib.sha256(
            (ROOT / "bounded_protocol.json").read_bytes()
        ).hexdigest(),
        "cutoff": cutoff,
        "rows": rows,
        "seconds": time.monotonic() - started,
        "neural_optimizer_updates": 0,
    }
    (ROOT / "bounded_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
