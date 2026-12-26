"""Sequential synthetic response study. Does not import frozen financial modules."""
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
from scipy.special import gammaln, logsumexp, stdtr, stdtrit
from scipy.stats import t as student_t
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT / "protocol.json").read_text())
WORLDS = P["evaluation_worlds"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsave(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def rowsave(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def basis(u):
    return np.stack([np.ones_like(u), u, (u * u - 1) / np.sqrt(2)], -1)


def generate(seed, count, world="train"):
    rng = np.random.default_rng(seed)
    length = P["length"]
    u = rng.normal(size=(count, length))
    eps = rng.normal(size=u.shape)
    coef0 = rng.normal(size=(count, 3)) * [0.35, 0.8, 0.25]
    coef1 = rng.normal(size=(count, 3)) * [0.35, 0.8, 0.25]
    sigma = rng.uniform(0.3, 0.7, (count, 1)) * np.ones_like(u)
    nuisance = rng.normal(size=(count, 1)) + 0.1 * rng.normal(size=u.shape)
    kinds = rng.integers(0, 3, count)
    starts = rng.integers(16, 41, count)
    signs = rng.choice([-1.0, 1.0], (count, 1))
    t = np.arange(length)[None, :]
    weight = np.zeros_like(u)
    change = np.full(count, -1)
    if world == "train":
        abrupt = kinds == 1
        gradual = kinds == 2
        weight[abrupt] = t >= starts[abrupt, None]
        weight[gradual] = np.clip((t - starts[gradual, None]) / 16, 0, 1)
        change[kinds > 0] = starts[kinds > 0]
    elif world == "abrupt":
        weight[:] = t >= 32
        change[:] = 32
    elif world == "gradual":
        weight[:] = np.clip((t - 24) / 16, 0, 1)
        change[:] = 24
    elif world == "reversal":
        weight[:] = (t >= 20) & (t < 40)
        change[:] = 40
    elif world == "fast_cycle":
        weight[:] = np.sin(2 * np.pi * t / 24)
    elif world == "news_shift":
        u[:, 32:] = 1.2 + 1.8 * u[:, 32:]
        change[:] = 32
    elif world == "noise_shift":
        sigma[:, 32:] *= 2.5
        change[:] = 32
    elif world == "weak_excitation":
        u[:, :40] *= 0.08
        change[:] = 40
    elif world not in ("stable", "cubic_misspecification"):
        raise ValueError(world)
    coef = coef0[:, None] + weight[..., None] * (coef1 - coef0)[:, None]
    mean = np.sum(coef * basis(u), -1)
    if world == "cubic_misspecification":
        mean += signs * 0.2 * (u**3 - 3*u)
    y = mean + sigma * eps
    return {"tokens": np.stack([u, y, nuisance], -1).astype(np.float32),
            "true_mean": mean, "sigma": sigma, "theta": coef,
            "change": change, "world": world}


def normalizer(data):
    x = data["tokens"].astype(np.float64)
    return {"mean": x.mean((0, 1)), "std": x.std((0, 1))}


def fixed_targets(tokens):
    packets = np.stack([tokens[:, i+1:i+9] for i in P["origins"]], 1)
    x, y = basis(packets[..., 0]), packets[..., 1]
    gram = np.einsum("bnkp,bnkq->bnpq", x, x) + 0.1 * np.eye(3)
    beta = np.linalg.solve(gram, np.einsum("bnkp,bnk->bnp", x, y)[..., None])[..., 0]
    residual = y - np.einsum("bnkp,bnp->bnk", x, beta)
    return np.concatenate([beta, np.log(np.mean(residual**2, -1) + 1e-3)[..., None]], -1)


def prepare(data, norm, target_norm=None):
    # Only observed tokens are admitted here, never theta/sigma/true_mean/change.
    tokens = data["tokens"]
    fixed = fixed_targets(tokens)
    if target_norm is None:
        target_norm = {"mean": fixed.mean((0, 1)), "std": fixed.std((0, 1)) + 1e-6}
    return {"x": torch.tensor((tokens - norm["mean"]) / norm["std"], dtype=torch.float32),
            "u": torch.tensor(tokens[..., 0]), "y": torch.tensor(tokens[..., 1]),
            "fixed": torch.tensor((fixed-target_norm["mean"])/target_norm["std"], dtype=torch.float32)}, target_norm


class Encoder(nn.Module):
    def __init__(self, kind="gru"):
        super().__init__()
        self.kind = kind
        width = P["state_width"]
        if kind == "gru":
            self.gru = nn.GRU(3, width, batch_first=True)
        elif kind == "prefix":
            self.mlp = nn.Sequential(nn.Linear(P["length"]*4, 48), nn.SiLU(), nn.Linear(48, width))
        elif kind == "attention":
            self.input = nn.Linear(3, 24)
            self.position = nn.Parameter(torch.zeros(P["length"], 24))
            nn.init.normal_(self.position, std=0.02)
            self.layer = nn.TransformerEncoderLayer(24, 2, 48, dropout=0,
                                                    activation="gelu", batch_first=True, norm_first=True)
            self.output = nn.Linear(24, width)
        else:
            raise ValueError(kind)

    def forward(self, x):
        if self.kind == "gru":
            return self.gru(x)[0]
        batch, length, _ = x.shape
        if self.kind == "attention":
            causal = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
            hidden = self.input(x) + self.position[:length]
            return self.output(self.layer(hidden, src_mask=causal))
        padded = F.pad(torch.cat([x, torch.ones_like(x[..., :1])], -1),
                       (0, 0, 0, P["length"]-length))
        mask = torch.arange(P["length"])[None, :] <= torch.arange(length)[:, None]
        prefixes = padded[:, None] * mask[None, :, :, None]
        return self.mlp(prefixes.reshape(batch, length, -1))


def new_head():
    return nn.Sequential(nn.Linear(P["state_width"], 32), nn.SiLU(), nn.Linear(32, 6))


class Model(nn.Module):
    def __init__(self, kind="gru"):
        super().__init__()
        self.encoder = Encoder(kind)
        self.head = new_head()
        self.auxiliary = nn.Sequential(nn.Linear(P["state_width"], 32), nn.SiLU(),
                                       nn.Linear(32, P["state_width"]))
        self.fixed_head = nn.Sequential(nn.Linear(P["state_width"], 32), nn.SiLU(), nn.Linear(32, 4))
        with torch.no_grad():
            self.head[-1].bias[3:] = torch.tensor([-1.3, -3.0, -3.0])


def law(parameters, u):
    phi = torch.stack([torch.ones_like(u), u, (u*u-1)/math.sqrt(2)], -1)
    mean = (parameters[..., :3] * phi).sum(-1)
    scale = ((F.softplus(parameters[..., 3:]) * phi.square()).sum(-1) + 1e-4).sqrt()
    return mean, scale


def nll_t(mean, scale, y, df=None):
    df = P["student_df"] if df is None else df
    constant = 0.5*math.log(df*math.pi) + math.lgamma(df/2) - math.lgamma((df+1)/2)
    return scale.log() + constant + (df+1)/2 * torch.log1p(((y-mean)/scale).square()/df)


def prediction(model, x, u, head=None):
    z = model.encoder(x)
    # Forecast for index t uses z[t-1]. The observation Y_t enters only afterward.
    previous = torch.cat([torch.zeros_like(z[:, :1]), z[:, :-1]], 1)
    mean, scale = law((model.head if head is None else head)(previous), u)
    return mean, scale, z


def kind_for(arm):
    return "attention" if arm.startswith("attention") else "prefix" if arm == "prefix_direct" else "gru"


def train(seed, arm, arrays, steps):
    torch.manual_seed(seed)
    model = Model(kind_for(arm))
    teacher = copy.deepcopy(model.encoder).requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=P["learning_rate"])
    generator = torch.Generator().manual_seed(seed + 13)
    trace = []
    began = time.perf_counter()
    for step in range(steps):
        ix = torch.randint(len(arrays["x"]), (P["batch_size"],), generator=generator)
        x, u, y = (arrays[k][ix] for k in ("x", "u", "y"))
        mean, scale, z = prediction(model, x, u)
        proper = nll_t(mean[:, P["burn_in"]:], scale[:, P["burn_in"]:], y[:, P["burn_in"]:]).mean()
        origins = z[:, P["origins"]]
        auxiliary = torch.zeros(())
        if arm.endswith("ema"):
            packets = torch.stack([x[:, i+1:i+9] for i in P["origins"]], 1)
            if "response_ema" in arm:
                packets = packets.clone()
                packets[..., 2] = 0
            with torch.no_grad():
                target = teacher(packets.flatten(0, 1))[:, -1].reshape_as(origins)
            auxiliary = F.mse_loss(model.auxiliary(origins), target)
        elif arm == "adaptive_fixed":
            auxiliary = F.mse_loss(model.fixed_head(origins), arrays["fixed"][ix])
        spread = (origins.flatten(0, 1).var(0, unbiased=False) + 1e-4).sqrt()
        variance = F.relu(P["variance_floor"] - spread).mean()
        loss = proper + P["auxiliary_weight"]*auxiliary + P["variance_weight"]*variance
        if not torch.isfinite(loss):
            raise FloatingPointError((arm, step))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        with torch.no_grad():
            for target_p, online_p in zip(teacher.parameters(), model.encoder.parameters()):
                target_p.lerp_(online_p, 1-P["ema_decay"])
        if step % 200 == 0 or step == steps-1:
            trace.append({"step": step+1, "nll": proper.item(), "aux": auxiliary.item(), "variance": variance.item()})
    return model.eval(), teacher.eval(), trace, time.perf_counter()-began


def repair(seed, model, arrays, steps):
    cache = []
    with torch.no_grad():
        for start in range(0, len(arrays["x"]), 128):
            z = model.encoder(arrays["x"][start:start+128])
            cache.append(z[:, P["burn_in"]-1:-1].reshape(-1, P["state_width"]))
    states = torch.cat(cache)
    u, y = (arrays[k][:, P["burn_in"]:].flatten() for k in ("u", "y"))
    torch.manual_seed(seed+500)
    head = new_head()
    with torch.no_grad():
        head[-1].bias[3:] = torch.tensor([-1.3, -3.0, -3.0])
    optimizer = torch.optim.Adam(head.parameters(), lr=P["learning_rate"])
    generator = torch.Generator().manual_seed(seed+501)
    began = time.perf_counter()
    for _ in range(steps):
        ix = torch.randint(len(states), (P["repair_batch_size"],), generator=generator)
        mean, scale = law(head(states[ix]), u[ix])
        loss = nll_t(mean, scale, y[ix]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("head repair")
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 5)
        optimizer.step()
    return head.eval(), time.perf_counter()-began


def np_logpdf(y, mean, scale, df):
    return (gammaln((df+1)/2)-gammaln(df/2)-0.5*np.log(df*np.pi)-np.log(scale)
            -(df+1)/2*np.log1p(((y-mean)/scale)**2/df))


def scored(mean, scale, y, df=8):
    q = stdtrit(df, 0.9)
    return {"mean": mean, "nll": -np_logpdf(y, mean, scale, df),
            "lower": mean-q*scale, "upper": mean+q*scale}


def evaluate(model, head, arrays):
    means, scales = [], []
    with torch.no_grad():
        for start in range(0, len(arrays["x"]), 128):
            mean, scale, _ = prediction(model, arrays["x"][start:start+128], arrays["u"][start:start+128], head)
            means.append(mean.numpy())
            scales.append(scale.numpy())
    return scored(np.concatenate(means).astype(float), np.concatenate(scales).astype(float), arrays["y"].numpy(), P["student_df"])


def regression(data, mode):
    u, y = data["tokens"][..., 0].astype(float), data["tokens"][..., 1].astype(float)
    x = basis(u)
    n, length = y.shape
    out = {k: np.zeros_like(y) for k in ("mean", "nll", "lower", "upper")}
    prior_precision = np.diag([1, 1, 2])
    for t in range(length):
        weights = np.ones(t)
        if mode.startswith("recent"):
            weights[:max(0, t-int(mode.split("_")[1]))] = 0
        elif mode.startswith("discount"):
            weights = 0.9**np.arange(t-1, -1, -1)
        precision = prior_precision + np.einsum("k,nkp,nkq->npq", weights, x[:, :t], x[:, :t])
        covariance = np.linalg.inv(precision)
        rhs = np.einsum("k,nkp,nk->np", weights, x[:, :t], y[:, :t])
        coef = np.einsum("npq,nq->np", covariance, rhs)
        alpha = 3 + weights.sum()/2
        beta = 0.5 + (np.einsum("k,nk,nk->n", weights, y[:, :t], y[:, :t])-np.sum(rhs*coef, -1))/2
        scale = np.sqrt(np.maximum(beta, 1e-9)/alpha*(1+np.einsum("np,npq,nq->n", x[:, t], covariance, x[:, t])))
        row = scored(np.sum(x[:, t]*coef, -1), scale, y[:, t], 2*alpha)
        for key in out:
            out[key][:, t] = row[key]
    return out


def mixture_quantile(weights, means, scales, dfs, q):
    individual = means + scales*stdtrit(dfs, q)
    lo, hi = individual.min(1), individual.max(1)
    for _ in range(23):
        mid = (lo+hi)/2
        cdf = np.sum(weights*stdtr(dfs, (mid[:, None]-means)/scales), 1)
        lo = np.where(cdf < q, mid, lo)
        hi = np.where(cdf >= q, mid, hi)
    return (lo+hi)/2


def bocpd(data, hazard=1/32):
    u, y = data["tokens"][..., 0].astype(float), data["tokens"][..., 1].astype(float)
    x = basis(u)
    n, length = y.shape
    prior_v = np.diag([1, 1, 0.5])
    mu = np.zeros((n, 0, 3))
    cov = np.zeros((n, 0, 3, 3))
    alpha = np.zeros((n, 0))
    beta = np.zeros((n, 0))
    logweights = np.zeros((n, 0))
    out = {k: np.zeros_like(y) for k in ("mean", "nll", "lower", "upper")}
    for t in range(length):
        if t == 0 or hazard > 0:
            mu = np.concatenate([np.zeros((n, 1, 3)), mu], 1)
            cov = np.concatenate([np.broadcast_to(prior_v, (n, 1, 3, 3)), cov], 1)
            alpha = np.concatenate([np.full((n, 1), 3.0), alpha], 1)
            beta = np.concatenate([np.full((n, 1), 0.5), beta], 1)
            if t == 0:
                logweights = np.zeros((n, 1))
            else:
                logweights = np.concatenate([np.full((n, 1), math.log(hazard)),
                                             logweights+math.log1p(-hazard)], 1)
        vx = np.einsum("nrpq,nq->nrp", cov, x[:, t])
        c = 1 + np.einsum("nrp,np->nr", vx, x[:, t])
        means = np.einsum("nrp,np->nr", mu, x[:, t])
        scales = np.sqrt(beta/alpha*c)
        loglik = np_logpdf(y[:, t, None], means, scales, 2*alpha)
        logevidence = logsumexp(logweights+loglik, 1)
        weights = np.exp(logweights)
        out["mean"][:, t] = (weights*means).sum(1)
        out["nll"][:, t] = -logevidence
        out["lower"][:, t] = mixture_quantile(weights, means, scales, 2*alpha, 0.1)
        out["upper"][:, t] = mixture_quantile(weights, means, scales, 2*alpha, 0.9)
        error = y[:, t, None]-means
        mu = mu + vx*(error/c)[..., None]
        cov = cov - vx[..., :, None]*vx[..., None, :]/c[..., None, None]
        alpha = alpha+0.5
        beta = beta+0.5*error**2/c
        logweights = logweights+loglik-logevidence[:, None]
    return out


def metric_rows(seed, arm, head, world, result, data):
    y = data["tokens"][..., 1]
    rows = []
    phases = {"all": np.arange(P["burn_in"], P["length"])}
    if data["change"][0] >= 0:
        c = int(data["change"][0])
        for start, end in [(0, 1), (1, 4), (4, 8), (8, 16)]:
            phases[f"after_{start}_{end}"] = np.arange(c+start, min(c+end, P["length"]))
    for phase, ix in phases.items():
        if not len(ix):
            continue
        rows.append({"seed": seed, "arm": arm, "head": head, "world": world, "phase": phase,
                     "nll": float(result["nll"][:, ix].mean()),
                     "mse": float(((result["mean"][:, ix]-y[:, ix])**2).mean()),
                     "coverage": float(((y[:, ix]>=result["lower"][:, ix]) & (y[:, ix]<=result["upper"][:, ix])).mean()),
                     "width": float((result["upper"][:, ix]-result["lower"][:, ix]).mean()),
                     "oracle_mean_mse": float(((result["mean"][:, ix]-data["true_mean"][:, ix])**2).mean())})
    return rows


def checks():
    torch.set_num_threads(P["threads"])
    torch.use_deterministic_algorithms(True)
    data = generate(717, 16, "train")
    norm = normalizer(data)
    arrays, target_norm = prepare(data, norm)
    observed_only = {"tokens": data["tokens"]}
    clean, _ = prepare(observed_only, norm, target_norm)
    assert all(torch.equal(arrays[k], clean[k]) for k in arrays)
    result = {"hidden_labels_excluded": True}
    for kind in ["gru", "prefix", "attention"]:
        torch.manual_seed(1)
        model = Model(kind).eval()
        x, u = arrays["x"][:2].clone(), arrays["u"][:2].clone()
        with torch.no_grad():
            original = prediction(model, x, u)
            changed = x.clone()
            changed[:, 20:] += 20
            rerun = prediction(model, changed, u)
            assert torch.allclose(original[0][:, :21], rerun[0][:, :21], atol=1e-6, rtol=0)
            # Same observed prefix and current U must imply the same issued forecast.
            assert torch.allclose(original[1][:, :21], rerun[1][:, :21], atol=1e-6, rtol=0)
        result[kind+"_causal"] = True
    model = Model()
    teacher = copy.deepcopy(model.encoder).requires_grad_(False)
    x = arrays["x"][:3]
    z = model.encoder(x)[:, 15]
    with torch.no_grad():
        target = teacher(x[:, 16:24])[:, -1]
    F.mse_loss(model.auxiliary(z), target).backward()
    assert all(p.grad is None for p in teacher.parameters())
    old = [p.detach().clone() for p in teacher.parameters()]
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(0.1)
        for tp, op in zip(teacher.parameters(), model.encoder.parameters()):
            tp.lerp_(op, 1-P["ema_decay"])
        for prev, tp, op in zip(old, teacher.parameters(), model.encoder.parameters()):
            assert torch.allclose(tp, P["ema_decay"]*prev+(1-P["ema_decay"])*op, atol=1e-7)
    result["teacher_stop_gradient_and_ema"] = True
    y = np.array([-2.0, 0.0, 2.0])
    ours = nll_t(torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64), torch.tensor(y)).numpy()
    assert np.max(np.abs(ours+student_t.logpdf(y, P["student_df"]))) < 1e-12
    result["proper_score_scipy"] = True
    tiny = {k: v[:3] if isinstance(v, np.ndarray) else v for k, v in data.items()}
    zero = bocpd(tiny, hazard=0)
    full = regression(tiny, "full_history")
    error = max(float(np.max(np.abs(zero[k]-full[k]))) for k in zero)
    assert error < 1e-7, error
    result["bocpd_zero_hazard_matches_bayes_max_error"] = error
    assert max(P["origins"])+8 < P["length"]
    assert min(P["origins"])+1 >= P["burn_in"]
    result["future_packets_disjoint_and_direct_labels_shared"] = True
    return result


def save_forecasts(path, forecasts):
    packed = {}
    for (head, world), result in forecasts.items():
        for key, value in result.items():
            packed[f"{head}__{world}__{key}"] = value
    np.savez_compressed(path, **packed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    verified = checks()
    if args.check_only:
        print(json.dumps(verified, indent=2))
        return
    out = ROOT / ("smoke_results" if args.smoke else "results")
    out.mkdir(exist_ok=False)
    jsave(out/"checks.json", verified)
    jsave(out/"manifest.json", {"protocol_sha256": sha(ROOT/"protocol.json"), "source_sha256": sha(__file__),
                               "started_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
                               "torch": torch.__version__, "device": "cpu", "smoke": args.smoke})
    seeds = [8111] if args.smoke else P["seeds"]
    ntrain = 128 if args.smoke else P["train_episodes"]
    ntest = 24 if args.smoke else P["test_episodes"]
    steps = 12 if args.smoke else P["steps"]
    repairs = 10 if args.smoke else P["repair_steps"]
    rows, runtime = [], []
    start_all = time.perf_counter()
    for seed in seeds:
        train_data = generate(seed+10000, ntrain, "train")
        static_data = generate(seed+10000, ntrain, "stable")
        norm = normalizer(train_data)
        arrays, target_norm = prepare(train_data, norm)
        static_arrays, _ = prepare(static_data, norm, target_norm)
        tests = {w: generate(seed+20000, ntest, w) for w in WORLDS}
        test_arrays = {w: prepare(d, norm, target_norm)[0] for w, d in tests.items()}
        baseline_forecasts = {}
        for mode in P["baselines"]["variants"]:
            began = time.perf_counter()
            for world, data in tests.items():
                result = bocpd(data) if mode == "bocpd" else regression(data, mode)
                baseline_forecasts[(mode, world)] = result
                rows.extend(metric_rows(seed, mode, "analytic", world, result, data))
            print(json.dumps({"seed": seed, "baseline": mode, "seconds": round(time.perf_counter()-began, 2)}), flush=True)
        save_forecasts(out/f"{seed}_baselines.npz", baseline_forecasts)
        del baseline_forecasts
        for arm in P["arms"]:
            used = static_arrays if arm == "static_direct" else arrays
            model, teacher, trace, seconds = train(seed, arm, used, steps)
            head, repair_seconds = repair(seed, model, arrays, repairs)
            forecasts = {}
            for label, h in [("native", None), ("repaired", head)]:
                for world, data in tests.items():
                    result = evaluate(model, h, test_arrays[world])
                    forecasts[(label, world)] = result
                    rows.extend(metric_rows(seed, arm, label, world, result, data))
            stem = f"{seed}_{arm}"
            torch.save({"seed": seed, "arm": arm, "kind": kind_for(arm), "model": model.state_dict(),
                        "teacher": teacher.state_dict(), "repaired_head": head.state_dict(),
                        "normalizer": norm, "target_normalizer": target_norm,
                        "train_episodes": ntrain, "test_episodes": ntest,
                        "protocol_sha256": sha(ROOT/"protocol.json"), "source_sha256": sha(__file__)}, out/f"{stem}.pt")
            save_forecasts(out/f"{stem}_forecasts.npz", forecasts)
            jsave(out/f"{stem}_trace.json", trace)
            entry = {"seed": seed, "arm": arm, "train_seconds": seconds, "repair_seconds": repair_seconds,
                     "encoder_parameters": sum(p.numel() for p in model.encoder.parameters()),
                     "head_parameters": sum(p.numel() for p in model.head.parameters()),
                     "auxiliary_parameters": sum(p.numel() for p in model.auxiliary.parameters()) if arm.endswith("ema")
                     else sum(p.numel() for p in model.fixed_head.parameters()) if arm == "adaptive_fixed" else 0,
                     "checkpoint_sha256": sha(out/f"{stem}.pt")}
            runtime.append(entry)
            rowsave(out/"scores.csv", rows)
            rowsave(out/"runtime.csv", runtime)
            print(json.dumps({"seed": seed, "arm": arm, "train_seconds": round(seconds, 2),
                              "repair_seconds": round(repair_seconds, 2), "final_training_nll": trace[-1]["nll"]}), flush=True)
    jsave(out/"completion.json", {"seconds": time.perf_counter()-start_all, "parent_fits": len(runtime),
                                  "repaired_heads": len(runtime), "score_rows": len(rows)})
    print("Complete:", out, flush=True)


if __name__ == "__main__":
    main()
