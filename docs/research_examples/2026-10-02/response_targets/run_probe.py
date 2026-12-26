"""Reproducible synthetic diagnostic for response-sensitive predictive targets.

This is a CCA-style neural target-view experiment, not an EMA-JEPA benchmark.
It intentionally contains an easy persistent distractor and an extremely small
bottleneck. No financial observations, frozen model code or calibration data are
read. See protocol.json before interpreting any score.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.polynomial.legendre import leggauss
from torch import nn

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "protocol.json").read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def basis(u):
    """Orthonormal odd Legendre features under Uniform[-1, 1]."""
    return np.column_stack(
        [math.sqrt(3) * u, math.sqrt(7) * (5 * u**3 - 3 * u) / 2,
         math.sqrt(11) * (63 * u**5 - 70 * u**3 + 15 * u) / 8]
    )


def make_data(seed, world):
    rng = np.random.default_rng(seed)
    n = CFG["train_n"] + CFG["test_n"]
    c = rng.choice([-1.0, 1.0], n)
    nuisance = rng.normal(size=n)
    h = rng.normal(size=(n, CFG["history_dim"]))
    h[:, 0] = rng.choice([-1.0, 1.0], n) if world == "erased_history" else c
    h[:, 1] = nuisance
    rotation, _ = np.linalg.qr(rng.normal(size=(CFG["history_dim"], CFG["history_dim"])))
    h = h @ rotation
    u = rng.uniform(-1, 1, n)
    p = basis(u)
    k = {"linear": 0, "cubic": 1, "quintic": 2, "erased_history": 1}[world]
    mu = c * p[:, k]
    y = mu + CFG["response_noise_sd"] * rng.normal(size=n)
    rho = CFG["nuisance_correlation"]
    nf = rho * nuisance + math.sqrt(1 - rho**2) * rng.normal(size=n)
    # Future Y and N are observable after the cutoff, never encoder inputs.
    data = {"history": h, "shock": u[:, None], "shock_basis": p,
            "response": y[:, None], "future_nuisance": nf[:, None],
            "exposure": c[:, None], "oracle_mean": mu[:, None]}
    return {key: np.asarray(value, dtype=np.float32) for key, value in data.items()}


def encoder():
    return nn.Sequential(nn.Linear(CFG["history_dim"], CFG["hidden_dim"]),
                         nn.Tanh(), nn.Linear(CFG["hidden_dim"], 1))


class Target(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind in ("future_only", "joint_unrestricted"):
            dim = 2 if kind == "future_only" else 3
            self.net = nn.Sequential(nn.Linear(dim, CFG["hidden_dim"]), nn.Tanh(),
                                     nn.Linear(CFG["hidden_dim"], 1))
        else:
            self.shock = nn.Linear(2, 1, bias=False)
            self.outcome = nn.Linear(2, 1, bias=False)

    def forward(self, d):
        y_n = torch.cat([d["response"], d["future_nuisance"]], dim=1)
        if self.kind == "future_only":
            return self.net(y_n)
        if self.kind == "joint_unrestricted":
            return self.net(torch.cat([d["shock"], y_n], dim=1))
        return self.shock(d["shock_basis"][:, :2]) * self.outcome(y_n)


def correlation_loss(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    cov = (x * y).mean()
    denom = torch.sqrt((x.square().mean() + 1e-4) * (y.square().mean() + 1e-4))
    return 2 - 2 * cov / denom


def fit_representation(kind, train, seed):
    torch.manual_seed(seed)
    enc = encoder()
    target = None
    projection = None
    if kind.startswith("fixed_interactions"):
        dim = 3 if kind.endswith("135") else 2
        projection = nn.Linear(1, dim)
        params = list(enc.parameters()) + list(projection.parameters())
    else:
        target = Target(kind)
        params = list(enc.parameters()) + list(target.parameters())
    opt = torch.optim.Adam(params, lr=CFG["learning_rate"])
    sampler = torch.Generator().manual_seed(seed + 701)
    losses = []
    for step in range(CFG["steps"]):
        idx = torch.randint(len(train["history"]), (CFG["batch_size"],), generator=sampler)
        batch = {k: v[idx] for k, v in train.items()}
        z = enc(batch["history"])
        if projection is not None:
            observed_target = batch["shock_basis"][:, :dim] * batch["response"]
            loss = (projection(z) - observed_target).square().mean()
        else:
            loss = correlation_loss(z, target(batch))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        if step % 100 == 0 or step == CFG["steps"] - 1:
            losses.append({"step": step + 1, "loss": float(loss.detach())})
    return enc, target, projection, losses


def interaction_features(h, p):
    return np.column_stack([np.ones(len(h)), h, p,
                            (h[:, :, None] * p[:, None, :]).reshape(len(h), -1)])


def ridge_predict(x, y, test):
    mean = x[:, 1:].mean(0)
    scale = x[:, 1:].std(0).clip(1e-5)
    x = np.column_stack([np.ones(len(x)), (x[:, 1:] - mean) / scale]).astype(np.float64)
    test = np.column_stack([np.ones(len(test)), (test[:, 1:] - mean) / scale]).astype(np.float64)
    regularizer = CFG["ridge"] * np.eye(x.shape[1])
    regularizer[0, 0] = 0
    coef = np.linalg.solve(x.T @ x / len(x) + regularizer, x.T @ y / len(x))
    return test @ coef, {"mean": mean, "scale": scale, "coef": coef}


def fit_direct(train, test, seed):
    torch.manual_seed(seed)
    enc = encoder()
    head = nn.Linear(1, 4)
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=CFG["learning_rate"])
    sampler = torch.Generator().manual_seed(seed + 701)
    for _ in range(CFG["steps"]):
        idx = torch.randint(len(train["history"]), (CFG["batch_size"],), generator=sampler)
        coefficient = head(enc(train["history"][idx]))
        pred = coefficient[:, :1] + (coefficient[:, 1:] * train["shock_basis"][idx]).sum(1, keepdim=True)
        loss = (pred - train["response"][idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
    with torch.no_grad():
        coefficient = head(enc(test["history"]))
        pred = coefficient[:, :1] + (coefficient[:, 1:] * test["shock_basis"]).sum(1, keepdim=True)
    return enc, head, pred.numpy()


def analytic_checks():
    u, w = leggauss(64)
    p = basis(u)
    gram = (p.T * (w / 2)) @ p
    assert np.max(np.abs(gram - np.eye(3))) < 1e-12
    assert np.max(np.abs((w / 2) @ p)) < 1e-12
    slow, fast = .99, .30
    return {
        "orthogonal_basis_max_error": float(np.max(np.abs(gram - np.eye(3)))),
        "linear_update_cubic_response_cross_moment": float((w / 2) @ (u * p[:, 1])),
        "spectral_trap": {
            "slow_fast_correlations": [slow, fast],
            "two_slow_harmonic_effective_rank": 2,
            "two_slow_harmonic_optimal_linear_prediction_mse": (1 - slow**2) + (1 - slow**4),
            "slow_and_fast_optimal_linear_prediction_mse": (1 - slow**2) + (1 - fast**2),
            "scope": "Exact covariance-whitened two-view linear-predictor example, not all JEPA losses or exact Gaussian marginal regularization."
        },
        "response_noise_variance": CFG["response_noise_sd"]**2,
        "bayes_mse_if_history_erased": 1 + CFG["response_noise_sd"]**2,
        "bayes_mse_if_exposure_retained": CFG["response_noise_sd"]**2,
        "nonlinear_worlds": "Odd unit-variance Legendre response makes the entire initial Y marginal identical across C=+1/-1. Cubic/quintic first cross moments vanish."
    }


def main():
    output = ROOT / "results"
    output.mkdir(exist_ok=False)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    torch.set_num_threads(CFG["torch_threads"])
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    rows, checks, records = [], [], []
    manifest = {"protocol_sha256": digest(ROOT / "protocol.json"),
                "script_sha256": digest(Path(__file__)), "python": platform.python_version(),
                "torch": torch.__version__, "numpy": np.__version__, "config": CFG}
    (output / "started_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    analytic = analytic_checks()
    for world in CFG["worlds"]:
        for seed in CFG["seeds"]:
            data = make_data(seed, world)
            cut = CFG["train_n"]
            train = {k: torch.tensor(v[:cut]) for k, v in data.items()}
            test = {k: torch.tensor(v[cut:]) for k, v in data.items()}
            y = data["response"][cut:]
            forecasts = {"target": y, "exposure": data["exposure"][cut:]}
            for kind in CFG["learned_views"] + ["random_encoder", "direct_conditional"]:
                if kind == "random_encoder":
                    torch.manual_seed(seed)
                    enc, target, projection, losses = encoder(), None, None, []
                elif kind == "direct_conditional":
                    enc, target, direct_pred = fit_direct(train, test, seed)
                    projection, losses = None, []
                else:
                    enc, target, projection, losses = fit_representation(kind, train, seed)
                with torch.no_grad():
                    z_train = enc(train["history"]).numpy()
                    z_test = enc(test["history"]).numpy()
                    # Changing future observations cannot change the encoder's input or output.
                    replay = enc(torch.tensor(data["history"][cut:].copy())).numpy()
                assert np.array_equal(z_test, replay)
                x = interaction_features(z_train, data["shock_basis"][:cut])
                xt = interaction_features(z_test, data["shock_basis"][cut:])
                pred, head = ridge_predict(x, data["response"][:cut], xt)
                if kind == "direct_conditional":
                    # Report native and the same repaired head to avoid a head-family confound.
                    forecasts["direct_native"] = direct_pred
                    rows.append({"world": world, "seed": seed, "method": "direct_native",
                                 "mse": float(np.mean((direct_pred - y)**2)), "exposure_r2": None})
                assert np.isfinite(pred).all()
                exposure = data["exposure"][cut:, 0]
                exposure_r2 = float(np.corrcoef(z_test[:, 0], exposure)[0, 1]**2)
                rows.append({"world": world, "seed": seed, "method": kind,
                             "mse": float(np.mean((pred - y)**2)), "exposure_r2": exposure_r2})
                forecasts[kind] = pred
                checkpoint = checkpoints / f"{world}_{seed}_{kind}.pt"
                torch.save({"encoder": enc.state_dict(), "target_or_direct_head": None if target is None else target.state_dict(),
                            "projection": None if projection is None else projection.state_dict(), "head": head,
                            "method": kind, "world": world, "seed": seed, "losses": losses,
                            "protocol_sha256": manifest["protocol_sha256"]}, checkpoint)
                records.append({"path": str(checkpoint.relative_to(ROOT)), "sha256": digest(checkpoint)})
            x = interaction_features(data["history"][:cut], data["shock_basis"][:cut])
            xt = interaction_features(data["history"][cut:], data["shock_basis"][cut:])
            raw, _ = ridge_predict(x, data["response"][:cut], xt)
            for kind, pred in [("raw_history_interactions", raw), ("zero_mean", np.zeros_like(y)),
                               ("oracle_exposure", data["oracle_mean"][cut:])]:
                forecasts[kind] = pred
                rows.append({"world": world, "seed": seed, "method": kind,
                             "mse": float(np.mean((pred - y)**2)), "exposure_r2": None})
            np.savez_compressed(output / f"forecasts_{world}_{seed}.npz", **forecasts)
            checks.append({"world": world, "seed": seed, "encoders_history_only": True,
                           "finite_forecasts": True, "support": len(y)})
            print(json.dumps({"world": world, "seed": seed, "completed": True}), flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(output / "scores.csv", index=False)
    summary = scores.groupby(["world", "method"]).agg(
        mse_mean=("mse", "mean"), mse_seed_sd=("mse", "std"),
        exposure_r2_mean=("exposure_r2", "mean"), seeds=("seed", "count")).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    paired = scores.pivot(index=["world", "seed"], columns="method", values="mse")
    differences = []
    for world in CFG["worlds"]:
        for method in ["joint_unrestricted", "joint_restricted_13", "fixed_interactions_13", "fixed_interactions_135"]:
            for baseline in ["future_only", "direct_conditional", "raw_history_interactions"]:
                delta = paired.loc[world, method] - paired.loc[world, baseline]
                differences.append({"world": world, "method": method, "baseline": baseline,
                                    "mean_mse_delta": float(delta.mean()), "seed_sd_delta": float(delta.std()),
                                    "scope": "Five paired synthetic seeds; descriptive, not market uncertainty."})
    (output / "paired_differences.json").write_text(json.dumps(differences, indent=2) + "\n")
    (output / "analytic_checks.json").write_text(json.dumps(analytic, indent=2) + "\n")
    manifest.update({"elapsed_seconds": time.perf_counter() - start, "checks": checks,
                     "checkpoint_files": records, "number_score_rows": len(rows), "complete": True})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary[["world", "method", "mse_mean", "exposure_r2_mean"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
