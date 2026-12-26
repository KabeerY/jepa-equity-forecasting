"""Issue-only access, fit-only transforms, and separately matured target packets."""

from __future__ import annotations

import json

import numpy as np

from .common import CONFIG, PROJECT, RUN, save
from .panel import segments

TARGETS = (
    "return1",
    "return5",
    "return20",
    "log_risk20",
    "log_relative_volume20",
    "beta_equity20",
    "beta_duration20",
    "beta_credit20",
)


def robust(values):
    flat = np.asarray(values, float).reshape(-1, values.shape[-1])
    count = np.isfinite(flat).sum(0)
    center = np.nanmedian(flat, axis=0)
    scale = 1.4826 * np.nanmedian(abs(flat - center), axis=0)
    center = np.where(np.isfinite(center), center, 0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1)
    return {
        "center": center.tolist(),
        "scale": scale.tolist(),
        "observations": count.tolist(),
    }


class View:
    def __init__(self, population):
        self.population = population
        self.path = RUN / population
        self.meta = json.loads((self.path / "manifest.json").read_text())
        self.sessions = np.asarray(self.meta["sessions"])
        self.ciks = np.asarray(self.meta["ciks"])
        self.split = np.asarray(self.meta["issuer_split"])
        self.fit = self.split == "fit"
        self.canonical = np.array(
            [i == list(self.ciks).index(c) for i, c in enumerate(self.ciks)]
        )
        self.arrays = {
            name[:-4]: np.load(self.path / name, mmap_mode="r", allow_pickle=False)
            for name in self.meta["files"]
        }
        self.parts = segments(self.sessions)
        self.segment = np.zeros(len(self.sessions), int)
        for i, ids in enumerate(self.parts):
            self.segment[ids] = i
        self.config = json.loads(CONFIG.read_text())
        self.folds = self.config[
            "benchmark_folds" if population == "benchmark" else "broad_folds"
        ]
        self.normalization = None
        self.legacy = None
        if population == "benchmark":
            from worldline_models.company_response_v3_1.data import CompanyData

            self.legacy = CompanyData(
                PROJECT,
                PROJECT
                / "artifacts/research/company_response_v3_1_2026-11-13_v1/inputs_final",
            )

    def fit_transforms(self):
        start, end = self.folds["fit"]
        dates = (self.sessions >= start) & (self.sessions <= end)
        reference = self.fit & self.canonical
        stock = np.asarray(self.arrays["stock"][dates][:, reference])
        facts = np.asarray(self.arrays["facts"][dates][:, reference])
        present = np.isfinite(self.arrays["close"][dates][:, reference])
        stock = np.where(present[..., None], stock, np.nan)
        facts = np.where(present[..., None], facts, np.nan)
        normal = {
            "stock": robust(stock),
            "context": robust(np.asarray(self.arrays["context"][dates])),
            "facts": robust(facts),
            "fit_end": end,
            "fit_ciks": sorted(set(self.ciks[reference])),
            "normalizer_security_names": [
                t for t, b in zip(self.meta["tickers"], reference, strict=True) if b
            ],
            "market_weighting": "once per calendar date",
            "reserved_2021_used": False,
        }
        r = stock[..., 0]
        normal["pooled_return_scale"] = float(np.nanmedian(np.nanstd(r, axis=0)))
        self.normalization = normal
        save(f"{self.population}/normalization.json", normal)
        return normal

    def origins(self, fold, stride=5):
        start, end = self.folds[fold]
        return np.asarray(
            [
                i
                for i in range(126, len(self.sessions) - 21)
                if i % stride == 0
                and start <= self.sessions[i] <= end
                and self.sessions[i + 21] <= end
                and self.segment[i - 126] == self.segment[i + 21]
            ],
            int,
        )

    def history(self, issue, mode="R", names=None):
        if issue < 126 or self.segment[issue - 126] != self.segment[issue]:
            raise ValueError("history crosses unavailable/reserved ancestry")
        if names is None:
            names = np.arange(len(self.ciks))
        names = np.asarray(names)
        normal = self.normalization
        if normal is None:
            raise ValueError("Fit-only normalization required")
        values = (
            np.asarray(self.arrays["stock"][issue - 126 : issue, names])
            .copy()
            .transpose(1, 0, 2)
        )
        context = np.asarray(self.arrays["context"][issue - 126 : issue]).copy()
        facts = np.asarray(self.arrays["facts"][issue, names]).copy()
        sm, cm, fm = np.isfinite(values), np.isfinite(context), np.isfinite(facts)
        if mode == "C":
            sm[..., 8:] = False
            cm[..., 6:] = False
            fm[..., 4:] = False
        elif mode != "R":
            raise ValueError(mode)

        def normalize(v, m, key):
            c, s = np.asarray(normal[key]["center"]), np.asarray(normal[key]["scale"])
            return np.where(m, ((v - c) / s).clip(-10, 10), 0).astype(np.float32)

        fact_age = np.asarray(self.arrays["facts_publication_age"][issue, names])
        fact_known = fact_age < 9999
        if mode == "C":
            fact_known[..., 4:] = False
        fact_period_age = np.asarray(self.arrays["facts_period_age"][issue, names])
        latest_stock = np.where(sm, np.arange(126)[None, :, None], -1).max(1)
        latest_context = np.where(cm, np.arange(126)[:, None], -1).max(0)
        factor_counts = np.asarray(self.arrays["loading_counts"][issue - 1, names])
        return {
            "stock": normalize(values, sm, "stock"),
            "stock_mask": sm,
            "context": normalize(context, cm, "context"),
            "context_mask": cm,
            "facts": normalize(facts, fm, "facts"),
            "facts_mask": fm,
            "facts_age": np.where(
                fact_known, np.log1p(fact_age) / np.log(461), 0
            ).astype(np.float32),
            "facts_period_age": np.where(
                fact_known, np.log1p(fact_period_age) / np.log(461), 0
            ).astype(np.float32),
            "facts_known": fact_known,
            "stock_age": np.where(latest_stock >= 0, 125 - latest_stock, 252).astype(
                np.float32
            )
            / 252,
            "context_age": np.where(
                latest_context >= 0, 125 - latest_context, 252
            ).astype(np.float32)
            / 252,
            "counts": factor_counts.astype(np.float32) / 252,
        }

    def eligibility(self, issue):
        r = np.asarray(self.arrays["stock"][issue - 126 : issue, :, 0])
        valid = np.isfinite(r).sum(0) >= 101
        valid &= np.isfinite(self.arrays["close"][issue - 1]) & (
            self.arrays["close"][issue - 1] > 0
        )
        if self.legacy is not None:
            valid &= self.legacy.stocks.active[issue]
        return valid

    def risk(self, issue):
        r = np.asarray(self.arrays["stock"][issue - 125 : issue, :, 0], float)
        beta = np.asarray(self.arrays["stock"][issue - 126 : issue - 1, :, 4:7], float)
        f = np.asarray(
            self.arrays["context"][issue - 125 : issue, :3], float
        ) - np.asarray(self.normalization["context"]["center"][:3])
        residual = r - np.einsum("tnf,tf->tn", beta, f)
        valid = np.isfinite(residual)
        w = np.exp2(-np.arange(124, -1, -1) / 20)[:, None] * valid
        prior = self.normalization["pooled_return_scale"] ** 2
        return np.sqrt(
            (20 * prior + np.where(valid, w * residual**2, 0).sum(0)) / (20 + w.sum(0))
        )

    def summary(self, issue, mode):
        h = self.history(issue, mode)
        n = len(self.ciks)
        s = h["stock"]
        m = h["stock_mask"]
        last = []
        for j in range(s.shape[-1]):
            pos = np.where(m[..., j], np.arange(126)[None], -1).max(1)
            last.append(np.where(pos >= 0, s[np.arange(n), np.maximum(pos, 0), j], 0))
        last = np.stack(last, 1)
        cols = [
            last,
            m.any(1).astype(float),
            h["facts"],
            h["facts_mask"].astype(float),
            h["facts_age"],
            h["counts"][:, None],
        ]
        c = h["context"]
        cm = h["context_mask"]
        cp = np.where(cm, np.arange(126)[:, None], -1).max(0)
        latest = np.where(cp >= 0, c[np.maximum(cp, 0), np.arange(c.shape[1])], 0)
        cols.extend(
            [
                np.broadcast_to(latest, (n, len(latest))),
                np.broadcast_to(cm.any(0), (n, c.shape[1])),
            ]
        )
        for width in (5, 20, 60):
            mask = m[:, -width:, 0]
            x = s[:, -width:, 0]
            count = mask.sum(1)
            cols.extend(
                [
                    np.divide(
                        (x * mask).sum(1), count, out=np.zeros(n), where=count > 0
                    )[:, None],
                    np.divide(
                        (x * x * mask).sum(1), count, out=np.zeros(n), where=count > 0
                    )[:, None]
                    ** 0.5,
                ]
            )
        # Known economic state x known market-risk context, never realized future factors.
        chars = h["facts"]
        ctx = latest[[3, 4, 5, 6]]
        cols.append((chars[:, :, None] * ctx[None, None]).reshape(n, -1))
        cols.extend(
            [
                h["facts_period_age"],
                h["facts_known"].astype(float),
                h["stock_age"],
                np.broadcast_to(h["context_age"], (n, len(h["context_age"]))),
            ]
        )
        return np.concatenate(cols, 1).astype(np.float32)

    def targets(self, issue):
        n = len(self.ciks)
        future = np.full((n, 20), np.nan)
        f = np.asarray(self.arrays["context"][issue + 1 : issue + 21, :3], float)
        values = np.full((n, len(TARGETS)), np.nan)
        if self.legacy is not None:
            labels = self.legacy.targets(issue)
            future = np.where(labels["daily_valid"], labels["daily"], np.nan)
            for k in range(3):
                values[:, k] = np.where(
                    labels["horizon_valid"][:, k], labels["returns"][:, k], np.nan
                )
            future = np.where(
                self.legacy.stocks.active[issue + 1 : issue + 21].T, future, np.nan
            )
        else:
            future = np.asarray(
                self.arrays["stock"][issue + 1 : issue + 21, :, 0], float
            ).T
            for k, h in enumerate((1, 5, 20)):
                start, end = (
                    self.arrays["close"][issue],
                    self.arrays["close"][issue + h],
                )
                values[:, k] = np.where(
                    (start > 0) & (end > 0), end / start - 1, np.nan
                )
        valid = np.isfinite(future) & np.isfinite(f).all(1)[None]
        count = valid.sum(1)
        risk = np.sqrt(
            np.divide(
                np.where(valid, future**2, 0).sum(1),
                count,
                out=np.full(n, np.nan),
                where=count > 0,
            )
        )
        values[:, 3] = np.where(count >= 16, np.log(np.maximum(risk, 1e-8)), np.nan)
        vol = np.asarray(
            self.arrays["comparable_volume"][issue + 1 : issue + 21], float
        ).T
        past = np.asarray(self.arrays["comparable_volume"][issue - 20 : issue], float)
        past_count = np.isfinite(past).sum(0)
        next_count = np.isfinite(vol).sum(1)
        old = np.divide(
            np.nansum(past, 0),
            past_count,
            out=np.full(n, np.nan),
            where=past_count >= 16,
        )
        new = np.divide(
            np.nansum(vol, 1),
            next_count,
            out=np.full(n, np.nan),
            where=next_count >= 16,
        )
        values[:, 4] = np.log(new / old)
        unit = np.asarray(self.normalization["context"]["scale"][:3])
        safe_f = np.where(np.isfinite(f), f / unit, 0)
        for j in np.flatnonzero(count >= 16):
            x = safe_f[valid[j]]
            y = future[j, valid[j]]
            x = x - x.mean(0)
            y = y - y.mean()
            gram = x.T @ x
            diag = np.diag(gram)
            corr = gram / np.sqrt(np.outer(diag, diag)).clip(1e-20)
            if diag.min() / len(x) < 0.01 or np.linalg.eigvalsh(corr)[0] < 0.02:
                continue
            values[j, 5:] = np.linalg.solve(gram + 0.05 * np.diag(diag), x.T @ y) / unit
        return {
            "values": values,
            "future_returns": future,
            "future_factors": f,
            "counts": count,
        }


def collect(population):
    view = View(population)
    view.fit_transforms()
    ledger = {}
    for fold in view.folds:
        rows = {}
        ids = view.origins(fold)

        def append(key, val):
            rows.setdefault(key, []).append(val)

        for t in ids:
            t = int(t)
            eligible = view.eligibility(t)
            target = view.targets(t)
            names = np.flatnonzero(eligible)
            if not len(names):
                continue
            for key, value in {
                "issue": np.full(len(names), t),
                "asset": names,
                "C": view.summary(t, "C")[names],
                "R": view.summary(t, "R")[names],
                "targets": target["values"][names],
                "beta": view.arrays["stock"][t - 1, names, 4:7],
                "risk": view.risk(t)[names],
                "future_returns": target["future_returns"][names],
                "future_factors": np.broadcast_to(
                    target["future_factors"], (len(names), 20, 3)
                ),
                "source_maturity": np.full(len(names), t + 21),
            }.items():
                append(key, value)
        merged = {k: np.concatenate(v, axis=0) for k, v in rows.items()}
        np.savez_compressed(RUN / population / f"{fold}_samples.npz", **merged)
        counts = {
            s: int(np.sum(view.split[merged["asset"]] == s))
            for s in np.unique(view.split)
        }
        ledger[fold] = {
            "eligible_issuer_rows_including_classes": len(merged["issue"]),
            "eligible_issue_dates": len(np.unique(merged["issue"])),
            "first_issue": str(view.sessions[merged["issue"].min()]),
            "last_issue": str(view.sessions[merged["issue"].max()]),
            "rows_by_issuer_split": counts,
            "target_observed": dict(
                zip(
                    TARGETS, np.isfinite(merged["targets"]).sum(0).tolist(), strict=True
                )
            ),
            "total_candidate_issues": len(ids),
            "maximum_source_maturity": str(
                view.sessions[merged["source_maturity"].max()]
            ),
        }
        print(
            {"population": population, "fold": fold, "rows": len(merged["issue"])},
            flush=True,
        )
    save(
        f"{population}/support_ledger.json",
        {
            "folds": ledger,
            "issuer_split": dict(
                zip(view.meta["tickers"], view.meta["issuer_split"], strict=True)
            ),
            "stock_observed_fraction": np.isfinite(view.arrays["stock"]).mean((0, 1)),
            "facts_observed_fraction": np.isfinite(view.arrays["facts"]).mean((0, 1)),
            "normalizer_fit_issuer_count": len(set(view.ciks[view.fit])),
            "population_caveats": view.meta["capital_domain"],
        },
    )


if __name__ == "__main__":
    for population in ("benchmark", "broad"):
        collect(population)
