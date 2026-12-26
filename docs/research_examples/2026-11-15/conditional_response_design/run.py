"""Small target-estimation experiment. Run only against synthetic observations."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def query(x):
    f, s = x[:, 0], x[:, 1]
    return np.column_stack(
        [
            np.ones(len(x)),
            np.sqrt(3) * f,
            np.sqrt(3) * s,
            3 * f * s,
            np.sqrt(5) / 2 * (3 * f * f - 1),
            np.sqrt(5) / 2 * (3 * s * s - 1),
        ]
    )


def response(x, change=0.0):
    f, s = x[:, 0], x[:, 1]
    return (
        f
        + (0.7 + change) * s
        + 0.45 * f * s
        + 0.35 * np.sin(2 * f)
        + 0.3 * (f * f - 1 / 3)
    )


def density(x, mean, cov):
    d = x - mean
    return np.exp(-0.5 * np.einsum("ni,ij,nj->n", d, np.linalg.inv(cov), d)) / (
        2 * np.pi * np.sqrt(np.linalg.det(cov))
    )


def weights(x, mean, cov):
    inside = np.max(np.abs(x), axis=1) <= 1
    return np.where(inside, 0.25 / np.maximum(density(x, mean, cov), 1e-100), 0)


def estimated_density(x):
    vals, vecs = np.linalg.eigh(np.cov(x.T))
    return x.mean(0), (vecs * np.maximum(vals, 0.05)) @ vecs.T


def main():
    started = time.monotonic()
    config = json.loads((ROOT / "protocol.json").read_text())
    rng = np.random.default_rng(config["seed"])
    knots, w = np.polynomial.legendre.leggauss(15)
    grid = np.array([(a, b) for a in knots for b in knots])
    qw = np.outer(w, w).ravel() / 4
    qgrid = query(grid)
    gram = qgrid.T @ (qw[:, None] * qgrid)
    assert np.max(np.abs(gram - np.eye(6))) < 1e-12
    output = []
    for n in config["packet_lengths"]:
        for env, p in config["environments"].items():
            s = np.array(p["scales"])
            rho = p["rho"]
            change = p["sector_change"]
            cov = np.outer(s, s) * np.array([[1, rho], [rho, 1]])
            truth = qgrid.T @ (qw * response(grid, change))
            estimates = {name: [] for name in config["estimators"]}
            ess = []
            for _ in range(config["replications"]):
                x = rng.multivariate_normal(np.zeros(2), cov, n)
                y = response(x, change) + rng.normal(0, 0.5, n)
                q = query(x)
                wo = weights(x, np.zeros(2), cov)
                ess.append(float(wo.sum() ** 2 / (wo @ wo + 1e-100)))
                estimates["inverse_density_oracle"].append(
                    (q * (wo * y)[:, None]).mean(0)
                )
                out = {
                    name: np.zeros(6)
                    for name in config["estimators"]
                    if name != "inverse_density_oracle"
                }
                for parity in [0, 1]:
                    test = np.arange(n) % 2 == parity
                    train = ~test
                    beta = np.linalg.lstsq(q[train], y[train], rcond=None)[0]
                    predicted = q[test] @ beta
                    integrated = qgrid.T @ (qw * (qgrid @ beta))
                    mu, cv = estimated_density(x[train])
                    we = weights(x[test], mu, cv)
                    correction = q[test] * (y[test] - predicted)[:, None]
                    share = test.mean()
                    out["quadratic_plugin"] += share * integrated
                    out["augmented_oracle_density"] += share * (
                        integrated + (correction * wo[test, None]).mean(0)
                    )
                    out["augmented_estimated_density"] += share * (
                        integrated + (correction * we[:, None]).mean(0)
                    )
                    out["oracle_response_estimated_density"] += share * (
                        truth
                        + (
                            q[test]
                            * (we * (y[test] - response(x[test], change)))[:, None]
                        ).mean(0)
                    )
                for name, value in out.items():
                    estimates[name].append(value)
            for name, values in estimates.items():
                values = np.asarray(values)
                output.append(
                    dict(
                        packet_length=n,
                        environment=env,
                        estimator=name,
                        rmse=float(np.sqrt(np.mean((values - truth) ** 2))),
                        bias_norm=float(np.linalg.norm(values.mean(0) - truth)),
                        mean=list(values.mean(0)),
                        truth=list(truth),
                        median_weight_ess=float(np.median(ess)),
                        support_at_least_12_fraction=float(
                            np.mean(np.array(ess) >= 12)
                        ),
                    )
                )
    # Exactly coupled observational equivalence, not just similar fitted slopes.
    f, e, noise = rng.normal(size=(3, 4096))
    rho = 0.7
    beta = 1.0
    gamma = 0.8
    sigma = 0.5
    hidden = rho * f + np.sqrt(1 - rho * rho) * e
    a = beta * f + gamma * hidden + sigma * noise
    b = (beta + gamma * rho) * f + gamma * np.sqrt(1 - rho * rho) * e + sigma * noise
    assert np.allclose(a, b, atol=1e-12)
    # Independent noisy target cross-product gradient is not a new objective.
    z, t1, t2 = rng.normal(size=(3, 32))
    assert np.allclose(2 * z - t1 - t2, 2 * (z - (t1 + t2) / 2))
    # Legendre-5 response change is invisible to the six declared mean queries.
    fgrid = grid[:, 0]
    p5 = np.sqrt(11) * (63 * fgrid**5 - 70 * fgrid**3 + 15 * fgrid) / 8
    blind = qgrid.T @ (qw * p5)
    assert np.max(np.abs(blind)) < 1e-12
    analytical = dict(
        omitted_driver_max_path_difference=float(np.max(np.abs(a - b))),
        omitted_driver_apparent_slope=[beta, beta + gamma * rho],
        fixed_nonlinear_response="Y=F+.3*F^3; F~N(0,s^2)",
        population_ols_slope_at_sd_1=1 + 0.9,
        population_ols_slope_at_sd_2=1 + 3.6,
        degree5_change_query_norm=float(np.linalg.norm(blind)),
        degree5_change_response_rms=float(np.sqrt(np.sum(qw * p5 * p5))),
        independent_double_target_gradient_equals_averaged_target=True,
    )
    result = dict(
        scope="synthetic teacher-estimation diagnostic, no JEPA trained",
        protocol_sha256=hashlib.sha256(
            (ROOT / "protocol.json").read_bytes()
        ).hexdigest(),
        rows=output,
        analytical=analytical,
        seconds=time.monotonic() - started,
        neural_optimizer_updates=0,
    )
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "rows": len(output),
                "seconds": result["seconds"],
                "analytical": analytical,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
