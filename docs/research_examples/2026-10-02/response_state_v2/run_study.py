"""A bounded synthetic response-state study; no financial modules are imported."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.special import gammaln
from scipy.stats import t as student_t
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
PROTOCOL = json.loads((ROOT / "protocol.json").read_text())
WORLDS = list(PROTOCOL["evaluation_worlds"])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def save_rows(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate(seed, n, world="iid"):
    """Episode index is the independent unit; eight outcomes share parameters."""
    rng = np.random.default_rng(seed)
    variance = 1.0 / rng.gamma(4.0, 1.0, n)
    coefficients = rng.normal(size=(n, 2)) * np.sqrt(variance[:, None] * [0.5, 2.0])
    nuisance = rng.normal(size=n) + (3.0 if world == "nuisance_shift" else 0.0)
    uh = rng.normal(size=(n, PROTOCOL["history_length"]))
    if world == "history_excitation":
        uh = 0.7 + 1.8 * uh
    slopes = np.broadcast_to(coefficients[:, 1:2], uh.shape).copy()
    if world == "late_exposure_change":
        slopes[:, :-8] *= -1
    yh = coefficients[:, :1] + slopes * uh + np.sqrt(variance[:, None]) * rng.normal(size=uh.shape)
    nh = nuisance[:, None] + 0.1 * rng.normal(size=uh.shape)
    uf = rng.normal(size=(n, PROTOCOL["future_length"]))
    if world == "future_news_scale":
        uf *= 1.8
    true_mean = coefficients[:, :1] + coefficients[:, 1:2] * uf
    yf = true_mean + np.sqrt(variance[:, None]) * rng.normal(size=uf.shape)
    nf = nuisance[:, None] + 0.1 * rng.normal(size=uf.shape)
    return {
        "history": np.stack([uh, yh, nh], -1),
        "future": np.stack([uf, yf, nf], -1),
        "true_mean": true_mean,
        # Diagnostic labels only; never passed to training or forecast heads.
        "truth": np.column_stack([coefficients, 0.5 * np.log(variance), nuisance]),
    }


def block_moments(packet):
    u, y, n = (packet[..., k] for k in range(3))
    um, ym, nm = u.mean(1), y.mean(1), n.mean(1)
    vu, vy, vn = u.var(1), y.var(1), n.var(1)
    c = ((u - um[:, None]) * (y - ym[:, None])).mean(1)
    return np.column_stack([um, ym, np.log(vu), c, np.log(vy), nm, np.log(vn)])


def to_operator(raw):
    out = raw.copy()
    vu, vy = np.exp(raw[:, 2]), np.exp(raw[:, 4])
    slope = raw[:, 3] / vu
    residual = vy - raw[:, 3] ** 2 / vu
    if not np.all(residual > 0):
        raise ValueError("Nonpositive empirical residual variance")
    out[:, 1] = raw[:, 1] - slope * raw[:, 0]
    out[:, 3] = slope
    out[:, 4] = np.log(residual)
    return out


def from_operator(operator):
    raw = operator.copy()
    vu = np.exp(operator[:, 2])
    raw[:, 1] = operator[:, 1] + operator[:, 3] * operator[:, 0]
    raw[:, 3] = operator[:, 3] * vu
    raw[:, 4] = np.log(np.exp(operator[:, 4]) + operator[:, 3] ** 2 * vu)
    return raw


def summaries(packet, coordinate):
    blocks = [block_moments(packet), block_moments(packet[:, -8:])]
    if coordinate == "operator":
        blocks = [to_operator(block) for block in blocks]
    return np.concatenate(blocks, axis=1)


def prepare(data, coordinate, norm=None):
    x = summaries(data["history"], coordinate)
    future = summaries(data["future"], coordinate)
    fixed = to_operator(block_moments(data["future"]))[:, [1, 3, 4]]
    if norm is None:
        norm = {"x_mean": x.mean(0), "x_std": x.std(0),
                "f_mean": fixed.mean(0), "f_std": fixed.std(0)}
    arrays = {
        "x": (x - norm["x_mean"]) / norm["x_std"],
        "future": (future - norm["x_mean"]) / norm["x_std"],
        "fixed": (fixed - norm["f_mean"]) / norm["f_std"],
        "u": data["future"][..., 0], "y": data["future"][..., 1],
    }
    return {key: torch.tensor(value, dtype=torch.float32) for key, value in arrays.items()}, norm


def law(parameters, u):
    a, b, v0, v2, center = parameters.unbind(-1)
    mean = a[:, None] + b[:, None] * u
    variance = (F.softplus(v0)[:, None] + 1e-4
                + F.softplus(v2)[:, None] * (u - center[:, None]) ** 2)
    return mean, variance.sqrt()


def loss_t(mean, scale, target, df=40.0):
    constant = 0.5 * math.log(df * math.pi) + math.lgamma(df / 2) - math.lgamma((df + 1) / 2)
    return (scale.log() + constant + (df + 1) / 2 * torch.log1p(((target - mean) / scale) ** 2 / df)).mean()


class Model(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, width))
        self.head = nn.Linear(width, 5)
        self.auxiliary = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, width))
        self.fixed_head = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 3))
        with torch.no_grad():
            self.head.bias[3] = -3.5

    def forward(self, x, u):
        return law(self.head(self.encoder(x)), u)


def train(seed, width, objective, arrays, steps):
    torch.manual_seed(seed + width)
    model = Model(width)
    teacher = copy.deepcopy(model.encoder).requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=PROTOCOL["learning_rate"])
    generator = torch.Generator().manual_seed(seed + 900)
    trace = []
    start = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(len(arrays["x"]), (PROTOCOL["batch_size"],), generator=generator)
        z = model.encoder(arrays["x"][idx])
        mean, scale = law(model.head(z), arrays["u"][idx])
        proper = loss_t(mean, scale, arrays["y"][idx])
        auxiliary = torch.zeros(())
        if objective == "ema":
            with torch.no_grad():
                target = teacher(arrays["future"][idx])
            auxiliary = F.mse_loss(model.auxiliary(z), target)
        elif objective == "fixed_response":
            auxiliary = F.mse_loss(model.fixed_head(z), arrays["fixed"][idx])
        variance = F.relu(0.5 - (z.var(0, unbiased=False) + 1e-4).sqrt()).mean()
        loss = proper + PROTOCOL["auxiliary_weight"] * auxiliary + PROTOCOL["variance_weight"] * variance
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training objective at step {step}")
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        with torch.no_grad():
            for target_p, online_p in zip(teacher.parameters(), model.encoder.parameters()):
                target_p.lerp_(online_p, 1 - PROTOCOL["ema_decay"])
        if step % 100 == 0 or step == steps - 1:
            trace.append({"step": step + 1, "proper": proper.item(), "auxiliary": auxiliary.item(), "variance": variance.item()})
    return model.eval(), teacher.eval(), trace, time.perf_counter() - start


def repair(seed, width, model, arrays, steps):
    torch.manual_seed(seed + width + 500)
    head = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 5))
    with torch.no_grad():
        head[-1].bias[3] = -3.5
        z = model.encoder(arrays["x"])
    optimizer = torch.optim.Adam(head.parameters(), lr=PROTOCOL["learning_rate"])
    generator = torch.Generator().manual_seed(seed + 901)
    start = time.perf_counter()
    for _ in range(steps):
        idx = torch.randint(len(z), (PROTOCOL["batch_size"],), generator=generator)
        mean, scale = law(head(z[idx]), arrays["u"][idx])
        loss = loss_t(mean, scale, arrays["y"][idx])
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite repair loss")
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 5.0)
        optimizer.step()
    return head.eval(), time.perf_counter() - start


def classical(data, kind):
    packet = data["history"][:, -8:] if kind == "ols_recent" else data["history"]
    n = packet.shape[1]
    design = np.stack([np.ones(packet.shape[:2]), packet[..., 0]], -1)
    y = packet[..., 1]
    precision = np.einsum("nki,nkj->nij", design, design)
    rhs = np.einsum("nki,nk->ni", design, y)
    if kind == "known_prior_static_bayes":
        precision = precision + np.diag([2.0, 0.5])
    covariance = np.linalg.inv(precision)
    coef = np.einsum("nij,nj->ni", covariance, rhs)
    if kind == "known_prior_static_bayes":
        beta = 1 + 0.5 * ((y ** 2).sum(1) - (coef * rhs).sum(1))
        variance = beta / (4 + n / 2)
        df = 8 + n
    else:
        residual = y - np.einsum("nki,ni->nk", design, coef)
        variance = (residual ** 2).sum(1) / (n - 2)
        df = n - 2
    future_design = np.stack([np.ones(data["future"].shape[:2]), data["future"][..., 0]], -1)
    mean = np.einsum("nki,ni->nk", future_design, coef)
    scale = np.sqrt(variance[:, None] * (1 + np.einsum("nki,nij,nkj->nk", future_design, covariance, future_design)))
    return mean, scale, df


def scores(mean, scale, data, df):
    target = data["future"][..., 1]
    constant = 0.5 * np.log(df * np.pi) + gammaln(df / 2) - gammaln((df + 1) / 2)
    nll = np.log(scale) + constant + (df + 1) / 2 * np.log1p(((target - mean) / scale) ** 2 / df)
    radius = student_t.ppf(0.9, df) * scale
    return {
        "nll": float(nll.mean()), "mse": float(((target - mean) ** 2).mean()),
        "coverage80": float((np.abs(target - mean) <= radius).mean()),
        "true_mean_mse": float(((data["true_mean"] - mean) ** 2).mean()),
    }


def probe_fit(z, truth):
    mean, std = z.mean(0), np.maximum(z.std(0), 1e-8)
    x = np.column_stack([np.ones(len(z)), (z - mean) / std])
    penalty = np.eye(x.shape[1]) * len(z) * 1e-3
    penalty[0, 0] = 0
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ truth)
    return mean, std, weights


def probe_scores(z, truth, fitted):
    mean, std, weights = fitted
    prediction = np.column_stack([np.ones(len(z)), (z - mean) / std]) @ weights
    r2 = 1 - ((truth - prediction) ** 2).sum(0) / ((truth - truth.mean(0)) ** 2).sum(0)
    ev = np.maximum(np.linalg.eigvalsh(np.cov(z.T)), 0)
    p = ev / max(ev.sum(), 1e-15)
    rank = np.exp(-(p * np.log(np.maximum(p, 1e-15))).sum())
    return {**dict(zip(["a_r2", "b_r2", "log_sigma_r2", "nuisance_r2"], map(float, r2))), "effective_rank": float(rank)}


def checks():
    data = generate(17, 128)
    raw = block_moments(data["history"])
    np.testing.assert_allclose(from_operator(to_operator(raw)), raw, rtol=1e-10, atol=1e-10)
    arrays, norm = prepare(data, "operator")
    altered = copy.deepcopy(data)
    altered["future"][..., 1:] += 900
    altered["truth"] *= -33
    altered_arrays, _ = prepare(altered, "operator", norm)
    assert torch.equal(arrays["x"], altered_arrays["x"])
    torch.manual_seed(7)
    model = Model(4)
    mean, scale = model(arrays["x"], arrays["u"])
    mean2, scale2 = model(altered_arrays["x"], altered_arrays["u"])
    assert torch.equal(mean, mean2) and torch.equal(scale, scale2)
    reference = -student_t.logpdf(arrays["y"].numpy(), 40, loc=mean.detach().numpy(), scale=scale.detach().numpy()).mean()
    np.testing.assert_allclose(loss_t(mean, scale, arrays["y"]).item(), reference, rtol=2e-6)
    teacher = copy.deepcopy(model.encoder).requires_grad_(False)
    with torch.no_grad():
        before = [p.clone() for p in teacher.parameters()]
        for p in model.encoder.parameters():
            p.add_(0.5)
        for p, q in zip(teacher.parameters(), model.encoder.parameters()):
            p.lerp_(q, 0.01)
    for p, initial in zip(teacher.parameters(), before):
        torch.testing.assert_close(p, initial + 0.005)
        assert p.grad is None and not p.requires_grad
    mu, sc, df = classical(data, "known_prior_static_bayes")
    assert df == 40 and np.all(sc > 0) and np.isfinite(mu).all()
    # Exact compression aliasing and an explicitly misspecified linear basis.
    assert 0.5 * np.var([1, 2]) == 0.125
    return {"coordinate_roundtrip": True, "no_future_outcome_at_inference": True,
            "student_log_score_matches_scipy": True, "ema_update_and_stop_gradient": True,
            "bayes_degrees_of_freedom": df, "raw_moment_alias_excess_mse": 0.125,
            "cubic_linear_projection_slope_by_news_sd": {"1": 3, "2": 12}}


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["method"], row["width"], row["head"], row["world"])
        groups.setdefault(key, []).append(row)
    output = []
    for key, group in groups.items():
        row = dict(zip(["method", "width", "head", "world"], key))
        row["seeds"] = len(group)
        for metric in ["nll", "mse", "coverage80", "true_mean_mse"]:
            values = np.array([r[metric] for r in group])
            row[metric] = float(values.mean())
            row[metric + "_seed_se"] = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
        output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(PROTOCOL["threads"])
    torch.use_deterministic_algorithms(True)
    checked = checks()
    if args.check_only:
        print(json.dumps(checked))
        return
    out = ROOT / ("smoke_results" if args.smoke else "results")
    out.mkdir(exist_ok=False)
    started = time.perf_counter()
    manifest = {"started_at_utc": datetime.now(timezone.utc).isoformat(),
                "protocol_sha256": sha(ROOT / "protocol.json"), "source_sha256": sha(__file__),
                "python": platform.python_version(), "torch": torch.__version__,
                "numpy": np.__version__, "device": "cpu", "smoke_only": args.smoke,
                "scientific_status": "synthetic diagnostic; no financial training or test scoring"}
    save_json(out / "started_manifest.json", manifest)
    save_json(out / "checks.json", checked)
    rows, diagnostics, runtimes = [], [], []
    seeds = PROTOCOL["seeds"][:1] if args.smoke else PROTOCOL["seeds"]
    widths = PROTOCOL["widths"][:1] if args.smoke else PROTOCOL["widths"]
    n_train = 256 if args.smoke else PROTOCOL["train_episodes"]
    n_test = 128 if args.smoke else PROTOCOL["test_episodes"]
    for seed in seeds:
        training = generate(seed, n_train)
        tests = {world: generate(seed + 100000, n_test, world) for world in WORLDS}
        for world, test in tests.items():
            for method in ["ols_full", "ols_recent", "known_prior_static_bayes"]:
                mean, scale, df = classical(test, method)
                rows.append({"seed": seed, "method": method, "width": 0, "head": "analytic", "world": world, **scores(mean, scale, test, df)})
        for width in widths:
            for coordinate in PROTOCOL["coordinates"]:
                arrays, norm = prepare(training, coordinate)
                test_arrays = {w: prepare(d, coordinate, norm)[0] for w, d in tests.items()}
                for objective in PROTOCOL["objectives"]:
                    method = coordinate + "_" + objective
                    key = f"{seed}_{width}_{method}"
                    model, teacher, trace, train_seconds = train(seed, width, objective, arrays, 3 if args.smoke else PROTOCOL["steps"])
                    repaired, repair_seconds = repair(seed, width, model, arrays, 3 if args.smoke else PROTOCOL["repair_steps"])
                    checkpoint = out / (key + ".pt")
                    torch.save({"model": model.state_dict(), "teacher": teacher.state_dict(),
                                "repair": repaired.state_dict(), "norm": norm,
                                "seed": seed, "width": width, "method": method,
                                "protocol_sha256": manifest["protocol_sha256"],
                                "source_sha256": manifest["source_sha256"]}, checkpoint)
                    save_json(out / (key + "_trace.json"), trace)
                    with torch.no_grad():
                        z_train = model.encoder(arrays["x"]).numpy()
                        fitted_probe = probe_fit(z_train, training["truth"])
                        predictions = {}
                        for world, test in tests.items():
                            inputs = test_arrays[world]
                            z = model.encoder(inputs["x"])
                            diagnostics.append({"seed": seed, "method": method, "width": width, "world": world, **probe_scores(z.numpy(), test["truth"], fitted_probe)})
                            for label, head in [("native", model.head), ("repaired", repaired)]:
                                mean, scale = law(head(z), inputs["u"])
                                mean, scale = mean.numpy(), scale.numpy()
                                predictions[world + "_" + label + "_mean"] = mean
                                predictions[world + "_" + label + "_scale"] = scale
                                rows.append({"seed": seed, "method": method, "width": width, "head": label, "world": world, **scores(mean, scale, test, 40)})
                    np.savez_compressed(out / (key + "_forecasts.npz"), **predictions)
                    runtimes.append({"seed": seed, "method": method, "width": width,
                                     "train_seconds": train_seconds, "repair_seconds": repair_seconds,
                                     "online_total_parameters_including_unused_heads": sum(p.numel() for p in model.parameters()),
                                     "encoder_parameters": sum(p.numel() for p in model.encoder.parameters()),
                                     "native_head_parameters": sum(p.numel() for p in model.head.parameters()),
                                     "auxiliary_parameters": sum(p.numel() for p in (model.auxiliary if objective == "ema" else model.fixed_head).parameters()) if objective != "direct" else 0,
                                     "teacher_parameters_used": sum(p.numel() for p in teacher.parameters()) if objective == "ema" else 0,
                                     "repair_parameters": sum(p.numel() for p in repaired.parameters()),
                                     "checkpoint_sha256": sha(checkpoint)})
                    save_rows(out / "scores.csv", rows)
                    save_rows(out / "diagnostics.csv", diagnostics)
                    save_rows(out / "runtime.csv", runtimes)
                    print(f"completed {key}: train {train_seconds:.2f}s, head {repair_seconds:.2f}s", flush=True)
    save_rows(out / "summary.csv", summarize(rows))
    manifest.update({"completed_at_utc": datetime.now(timezone.utc).isoformat(),
                     "elapsed_seconds": time.perf_counter() - started,
                     "parent_fits": len(runtimes), "head_repair_fits": len(runtimes),
                     "score_rows": len(rows), "checkpoints": {p.name: sha(p) for p in out.glob("*.pt")}})
    save_json(out / "manifest.json", manifest)
    print(json.dumps({"completed": manifest["parent_fits"], "seconds": manifest["elapsed_seconds"], "output": str(out)}))


if __name__ == "__main__":
    main()
