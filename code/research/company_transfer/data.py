"""Causal source reads, common corpus and separately stored completed outcomes."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import torch
from numpy.lib.format import open_memmap

from information_expansion.dataset import robust

from .common import CONFIG, PROJECT, RUN, SOURCE, read, save, sha
from .qualify import reporting_events
from .source import RepairedView

SHARED = {"context", "context_mask", "context_age"}
Q_NAMES = (
    *[f"return_{h}" for h in (1, 5, 20, 60, 120)],
    *[f"log_risk_{h}" for h in (20, 60, 120)],
    *[f"log_relative_volume_{h}" for h in (20, 60, 120)],
    *[f"beta_{h}_{f}" for h in (20, 60, 120) for f in ("equity", "duration", "credit")],
    *["future_" + k for k in ("cash_assets", "debt_assets", "margin", "revenue_change", "ocf_annual", "ocf_quarter", "capex_annual", "capex_quarter")],
    "next_reported_ocf_quarter", "next_reported_capex_quarter",
)


class TransferView(RepairedView):
    def history(self, issue, mode="R", names=None):
        if issue < 126 or self.segment[issue - 126] != self.segment[issue]:
            raise ValueError("History crosses unavailable/reserved ancestry")
        names = np.arange(len(self.ciks)) if names is None else np.asarray(names)
        values = np.asarray(self.arrays["stock"][issue - 126 : issue, names]).copy().transpose(1, 0, 2)
        context = np.asarray(self.arrays["context"][issue - 126 : issue]).copy()
        facts = np.asarray(self.arrays["facts"][issue - 1, names])
        sm, cm, mask = np.isfinite(values), np.isfinite(context), np.isfinite(facts)
        age = np.asarray(self.arrays["facts_publication_age"][issue - 1, names])
        period_age = np.asarray(self.arrays["facts_period_age"][issue - 1, names])
        known = age < 9999
        if mode == "C":
            sm[..., 8:] = False
            cm[..., 6:] = False
            mask[..., 4:] = known[..., 4:] = False
        elif mode != "R":
            raise ValueError(mode)
        def normalize(v, m, key):
            normal = self.normalization[key]
            return np.where(m, ((v - normal["center"]) / np.asarray(normal["scale"])).clip(-10, 10), 0).astype(np.float32)
        latest = np.where(sm, np.arange(126)[None, :, None], -1).max(1)
        clatest = np.where(cm, np.arange(126)[:, None], -1).max(0)
        return {
            "stock": normalize(values, sm, "stock"), "stock_mask": sm,
            "context": normalize(context, cm, "context"), "context_mask": cm,
            "facts": normalize(facts, mask, "facts"),
            "facts_mask": mask, "facts_known": known,
            "facts_age": np.where(known, np.log1p(age) / np.log(461), 0).astype(np.float32),
            "facts_period_age": np.where(known, np.log1p(period_age) / np.log(461), 0).astype(np.float32),
            "stock_age": np.where(latest >= 0, 125 - latest, 252).astype(np.float32) / 252,
            "context_age": np.where(clatest >= 0, 125 - clatest, 252).astype(np.float32) / 252,
            "counts": np.asarray(self.arrays["loading_counts"][issue - 1, names]).astype(np.float32) / 252,
        }


def fit_normalization(view, allowed):
    dates = np.flatnonzero((view.sessions >= "2010-01-01") & (view.sessions <= "2014-12-31"))
    reference = (view.split == "fit") & view.canonical & allowed
    present = np.isfinite(view.arrays["close"][dates][:, reference])
    stock = np.asarray(view.arrays["stock"][dates][:, reference])
    facts = np.asarray(view.arrays["facts"][np.maximum(dates - 1, 0)][:, reference])
    normal = {
        "stock": robust(np.where(present[..., None], stock, np.nan)),
        "facts": robust(np.where(present[..., None], facts, np.nan)),
        "context": robust(np.asarray(view.arrays["context"][dates])),
        "fit_end": "2014-12-31", "fit_ciks": sorted(set(view.ciks[reference])),
        "pooled_return_scale": float(np.nanmedian(np.nanstd(np.where(present, stock[..., 0], np.nan), axis=0))),
        "facts_cutoff": "issue-1", "reserved_2021_used": False,
    }
    view.normalization = normal
    save(RUN / "normalization.json", normal)


def rolling_rows(x, width, operation):
    rolling = pd.DataFrame(np.asarray(x).T).rolling(width, min_periods=width)
    return (rolling.std(ddof=0) if operation == "std" else rolling.mean()).to_numpy().T


def future_observations(view, issue, assets):
    raw = np.asarray(view.arrays["stock"][issue + 1 : issue + 121, assets]).transpose(1, 0, 2).copy()
    volume = np.asarray(view.arrays["comparable_volume"][issue + 1 : issue + 121, assets]).T
    r = raw[..., 0].copy()
    raw[..., 1] = rolling_rows(r, 20, "std")
    raw[..., 3:8] = np.nan
    raw[..., 8] = np.log(volume / rolling_rows(volume, 20, "mean"))
    dvol = np.exp(raw[..., 9].astype(float))
    raw[..., 10] = np.log1p(rolling_rows(abs(r) / dvol, 20, "mean") * 1e9)
    # Opening gap after the first target bar uses only target-interval prices.
    raw[:, 0, 11] = np.nan
    for row in range(len(assets)):
        valid = np.isfinite(r[row]) & (r[row] > -1)
        level = np.r_[0, np.cumsum(np.log1p(np.where(valid, r[row], 0)))]
        peak = pd.Series(level).rolling(61, min_periods=61).max().to_numpy()[1:]
        complete = pd.Series(valid).rolling(60, min_periods=60).sum().to_numpy() == 60
        raw[row, :, 3] = np.where(complete, np.expm1(level[1:] - peak), np.nan)
    context = np.asarray(view.arrays["context"][issue + 1 : issue + 121]).copy()
    context[:, 3:6] = rolling_rows(context[:, :3].T, 20, "std").T
    return raw, context, r, volume


def financial_labels(view, issue, assets, r, volume, by_cik):
    n = len(assets)
    q = np.full((n, len(Q_NAMES)), np.nan)
    f = np.asarray(view.arrays["context"][issue + 1 : issue + 121, :3], float)
    past_v = np.asarray(view.arrays["comparable_volume"][issue - 20 : issue, assets], float)
    count = np.isfinite(past_v).sum(0)
    denom = np.divide(np.nansum(past_v, 0), count, out=np.full(n, np.nan), where=count >= 16)
    for j, horizon in enumerate((1, 5, 20, 60, 120)):
        good = np.isfinite(r[:, :horizon]).all(1)
        q[:, j] = np.where(good, np.prod(1 + r[:, :horizon], 1) - 1, np.nan)
    unit = np.asarray(view.normalization["context"]["scale"][:3])
    for j, horizon in enumerate((20, 60, 120)):
        y, x = np.asarray(r[:, :horizon], float), f[:horizon] / unit
        good = np.isfinite(y) & np.isfinite(x).all(1)[None]
        count = good.sum(1)
        safe_count = np.maximum(count, 1)
        q[:, 5 + j] = np.where(count >= .8 * horizon, np.log(np.maximum(np.sqrt(np.where(good, y**2, 0).sum(1) / safe_count), 1e-8)), np.nan)
        v = volume[:, :horizon]
        vcount = np.isfinite(v).sum(1)
        vmean = np.nansum(v, 1) / np.maximum(vcount, 1)
        q[:, 8 + j] = np.where(vcount >= .8 * horizon, np.log(vmean / denom), np.nan)
        safe_x = np.where(np.isfinite(x), x, 0)
        xm = good.astype(float) @ safe_x / safe_count[:, None]
        ym = np.where(good, y, 0).sum(1) / safe_count
        xx = np.where(good[..., None], safe_x[None] - xm[:, None], 0)
        yy = np.where(good, y - ym[:, None], 0)
        gram = np.einsum("nlf,nlg->nfg", xx, xx)
        diagonal = np.diagonal(gram, axis1=1, axis2=2).copy()
        corr = gram / np.sqrt(diagonal[:, :, None] * diagonal[:, None, :]).clip(1e-20)
        accepted = (count >= .8 * horizon) & ((diagonal / safe_count[:, None]).min(1) >= .01) & (np.linalg.eigvalsh(corr)[:, 0] >= .02)
        if accepted.any():
            g = gram[accepted] + .05 * np.eye(3)[None] * diagonal[accepted, :, None]
            rhs = np.einsum("nlf,nl->nf", xx[accepted], yy[accepted])
            q[accepted, 11 + 3 * j : 14 + 3 * j] = np.linalg.solve(g, rhs[..., None])[..., 0] / unit
    old_idx = view.arrays["facts_evidence_index"][issue - 1, assets]
    new_idx = view.arrays["facts_evidence_index"][issue + 120, assets]
    fact = np.asarray(view.arrays["facts"][issue + 120, assets])
    period_age = view.arrays["facts_period_age"][issue + 120, assets]
    future_period = np.datetime64(str(view.sessions[issue + 120])) - period_age.astype("timedelta64[D]")
    new = (new_idx != old_idx) & (new_idx >= 0) & (future_period > np.datetime64(str(view.sessions[issue - 1])))
    q[:, 20:28] = np.where(new, fact, np.nan)
    for j, asset in enumerate(assets):
        events = [e for e in by_cik.get(str(view.ciks[asset]), []) if view.sessions[issue - 1] < e["period_end"] < e["available_session"] <= view.sessions[issue + 120]]
        if events:
            event = min(events, key=lambda e: e["available_session"])
            q[j, 28:] = event["values"]
    return q.astype(np.float32)


def write_histories(view, folder, issue, asset):
    folder.mkdir(parents=True, exist_ok=True)
    dates, inverse = np.unique(issue, return_inverse=True)
    np.save(folder / "date_index.npy", inverse)
    np.save(folder / "dates.npy", dates)
    first = view.history(int(dates[0]), "R", asset[issue == dates[0]])
    maps = {k: open_memmap(folder / f"{k}.npy", mode="w+", dtype=v.dtype, shape=(len(dates), *v.shape) if k in SHARED else (len(issue), *v.shape[1:])) for k, v in first.items()}
    for j, t in enumerate(dates):
        ids = np.flatnonzero(issue == t)
        h = view.history(int(t), "R", asset[ids])
        for key, value in h.items():
            maps[key][j if key in SHARED else ids] = value
    for values in maps.values():
        values.flush()


def prepare():
    assert not (RUN / "data_manifest.json").exists()
    assert read(RUN / "qualification.json")["support_pass"]
    cfg = read(CONFIG)
    view = TransferView()
    prior = read(PROJECT / "artifacts/research/response_function_qualification_2026-11-15_v2/data/normalization.json")["prior_ciks"]
    allowed = ~np.isin(view.ciks, prior)
    fit_normalization(view, allowed)
    by_cik, _ = reporting_events()
    origins, assets, roles = [], [], []
    for issue in range(126, len(view.sessions) - 121):
        if issue % cfg["pretraining_stride"] or not ("2010-01-01" <= view.sessions[issue] <= view.sessions[issue + 121] <= "2014-12-31") or view.segment[issue - 126] != view.segment[issue + 121]:
            continue
        eligible = view.eligibility(issue) & view.canonical & allowed & np.isin(view.split, ["fit", "issuer_validation"])
        r = np.asarray(view.arrays["stock"][issue + 1 : issue + 121, :, 0])
        eligible &= np.isfinite(r).sum(0) >= 96
        for asset in np.flatnonzero(eligible):
            origins.append(issue)
            assets.append(asset)
            roles.append(str(view.split[asset]))
    issue, asset, role = np.asarray(origins), np.asarray(assets), np.asarray(roles)
    folder = RUN / "data/pretrain"
    folder.mkdir(parents=True, exist_ok=True)
    for key, value in (("issue", issue), ("asset", asset), ("role", role)):
        np.save(folder / f"{key}.npy", value)
    write_histories(view, folder / "history", issue, asset)
    dates = np.unique(issue)
    futures = open_memmap(folder / "future_stock.npy", mode="w+", dtype=np.float32, shape=(len(issue), 120, 12))
    contexts = open_memmap(folder / "future_context.npy", mode="w+", dtype=np.float32, shape=(len(dates), 120, 8))
    q = open_memmap(folder / "q.npy", mode="w+", dtype=np.float32, shape=(len(issue), len(Q_NAMES)))
    for j, t in enumerate(dates):
        ids = np.flatnonzero(issue == t)
        raw, context, returns, volume = future_observations(view, int(t), asset[ids])
        futures[ids], contexts[j] = raw, context
        q[ids] = financial_labels(view, int(t), asset[ids], returns, volume, by_cik)
    for x in (futures, contexts, q):
        x.flush()
    fit = role == "fit"
    qfit = np.asarray(q[fit], float)
    center, scale = np.nanmean(qfit, 0), np.nanstd(qfit, 0)
    center = np.where(np.isfinite(center), center, 0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1)
    save(RUN / "q_normalization.json", {"center": center, "scale": scale, "counts": np.isfinite(qfit).sum(0), "names": Q_NAMES, "fit_end": "2014-12-31"})
    pretrain_support = {str(r): {"rows": int((role == r).sum()), "issuers": len(set(view.ciks[asset[role == r]])), "dates": len(set(issue[role == r]))} for r in np.unique(role)}
    events = read(RUN / "data/business_events.json")
    downstream_support = {}
    for fold in ("fit", "select", "calibrate", "development"):
        selected = [e for e in events if e["fold"] == fold and (fold != "fit" or e["role"] == "fit")]
        selected.sort(key=lambda e: (e["issue"], e["asset"]))
        folder = RUN / "data" / fold
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {key: np.asarray([e[key] for e in selected]) for key in ("issue", "maturity", "asset", "role", "target", "business_context", "baseline", "previous")}
        arrays["quarter"] = np.asarray([e["issue_date"][:4] + "Q" + str((int(e["issue_date"][5:7]) - 1) // 3 + 1) for e in selected])
        arrays["case_key"] = np.asarray([e["cik"] + ":" + e["old_accession"] for e in selected])
        for key, value in arrays.items():
            np.save(folder / f"{key}.npy", value)
        write_histories(view, folder / "history", arrays["issue"], arrays["asset"])
        summaries = np.empty((len(selected), view.summary(int(arrays["issue"][0]), "R").shape[1]), np.float32)
        for t in np.unique(arrays["issue"]):
            ids = np.flatnonzero(arrays["issue"] == t)
            summaries[ids] = view.summary(int(t), "R")[arrays["asset"][ids]]
        np.save(folder / "summary.npy", summaries)
        save(folder / "case_metadata.json", [{k: v for k, v in e.items() if k not in ("target", "business_context", "baseline", "previous")} for e in selected])
        downstream_support[fold] = dict(CounterLike(arrays["role"]))
    save(RUN / "data_manifest.json", {
        "pretrain": pretrain_support, "downstream": downstream_support, "q_names": Q_NAMES,
        "files": {str(p.relative_to(RUN)): sha(p) for p in sorted((RUN / "data").rglob("*")) if p.is_file()},
        "source_manifest_sha256": sha(SOURCE / "manifest.json"), "history_normalization_sha256": sha(RUN / "normalization.json"),
        "q_normalization_sha256": sha(RUN / "q_normalization.json"), "reserved_2021_numeric_read": False,
        "issue_day_filings_used": False, "later_target_values_scored_or_summarized": False,
    })
    print({"data_ready": True, "pretrain": pretrain_support, "downstream": downstream_support}, flush=True)


def CounterLike(values):
    return {str(x): int((values == x).sum()) for x in np.unique(values)}


class Cache:
    def __init__(self, fold):
        self.folder = RUN / "data" / fold
        self.fold = fold
        self.arrays = {p.stem: np.load(p, mmap_mode="r", allow_pickle=False) for p in self.folder.glob("*.npy")}
        self.history = {p.stem: np.load(p, mmap_mode="r", allow_pickle=False) for p in (self.folder / "history").glob("*.npy")}
        self.normal = read(RUN / "normalization.json")
        self.qnormal = read(RUN / "q_normalization.json")

    def __len__(self):
        return len(self.arrays["issue"])

    def h(self, ids):
        ids = np.asarray(ids)
        di = self.history["date_index"][ids]
        return {k: torch.from_numpy(np.asarray(v[di if k in SHARED else ids]).copy()) for k, v in self.history.items() if k not in ("date_index", "dates")}

    def future(self, ids, horizon):
        ids = np.asarray(ids)
        di = self.history["date_index"][ids]
        values = np.asarray(self.arrays["future_stock"][ids, :horizon]).copy()
        context = np.asarray(self.arrays["future_context"][di, :horizon]).copy()
        sm, cm = np.isfinite(values), np.isfinite(context)
        n = len(ids)
        def normalize(v, mask, name):
            d = self.normal[name]
            return np.where(mask, ((v - d["center"]) / np.asarray(d["scale"])).clip(-10, 10), 0).astype(np.float32)
        latest = np.where(sm, np.arange(horizon)[None, :, None], -1).max(1)
        clatest = np.where(cm, np.arange(horizon)[None, :, None], -1).max(1)
        output = {
            "stock": normalize(values, sm, "stock"), "stock_mask": sm,
            "context": normalize(context, cm, "context"), "context_mask": cm,
            "stock_age": np.where(latest >= 0, horizon - 1 - latest, 252).astype(np.float32) / 252,
            "context_age": np.where(clatest >= 0, horizon - 1 - clatest, 252).astype(np.float32) / 252,
            "counts": np.zeros(n, np.float32),
        }
        for key in ("facts", "facts_age", "facts_period_age"):
            output[key] = np.zeros((n, 8), np.float32)
        for key in ("facts_mask", "facts_known"):
            output[key] = np.zeros((n, 8), bool)
        return {k: torch.from_numpy(v) for k, v in output.items()}

    def q(self, ids):
        q = np.asarray(self.arrays["q"][ids])
        mask = np.isfinite(q)
        value = np.where(mask, (q - self.qnormal["center"]) / np.asarray(self.qnormal["scale"]), 0).astype(np.float32)
        return torch.from_numpy(value), torch.from_numpy(mask)


def subset(cache, fraction, seed):
    keys = cache.arrays["case_key"]
    threshold = np.asarray([int(hashlib.sha256((f"transfer-scarcity:{seed}:" + str(k)).encode()).hexdigest()[:13], 16) / 16**13 for k in keys])
    return np.flatnonzero(threshold < fraction)


def quarter_score(error, quarters, mask=None):
    error, quarters = np.asarray(error), np.asarray(quarters)
    valid = np.isfinite(error) if mask is None else np.isfinite(error) & mask
    values = [error[valid & (quarters == q)].mean() for q in np.unique(quarters[valid])]
    return float(np.mean(values)) if values else float("nan")


if __name__ == "__main__":
    prepare()
