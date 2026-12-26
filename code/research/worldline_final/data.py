"""Stream known-close histories and keep every future measurement separate."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from information_expansion.dataset import robust
from information_expansion.panel import segments
from worldline_models.company_features_v3 import _loadings

from .common import RUN, SOURCE, read, save, sha, utc

PRIOR_NAMES = (
    "log_total_rms_EWMA20",
    "log_residual_rms252",
    "beta_equity_log252",
    "beta_duration_log252",
    "beta_credit_log252",
    "log_factor_rms_equity20",
    "log_factor_rms_duration20",
    "log_factor_rms_credit20",
    "log_relative_volume20",
    "log_realized_rms20",
    "log_realized_rms60",
    "drawdown60",
    "loading_fraction252",
)
FIXED_NAMES = (
    "log_return1",
    "log_return5",
    "log_return20",
    "log_rms20",
    "log_downside_rms20",
    "max_log_drawdown20",
    "log_relative_activity20",
)
FOLDS = {
    "fit": ("2010-01-01", "2018-12-31"),
    "select": ("2019-01-01", "2019-12-31"),
    "calibrate": ("2020-01-01", "2020-12-31"),
    "development": ("2023-01-01", "2026-08-27"),
}


def ewma(values, parts, half_life=20, initial=0.02):
    out = np.full_like(values, np.nan, dtype=float)
    decay = 2 ** (-1 / half_life)
    for ids in parts:
        numerator = np.full(values.shape[1], 5 * initial**2)
        denominator = np.full(values.shape[1], 5.0)
        for t in ids:
            good = np.isfinite(values[t])
            numerator = decay * numerator + np.where(good, values[t] ** 2, 0)
            denominator = decay * denominator + good
            out[t] = np.sqrt(numerator / np.maximum(denominator, 1e-12))
    return out


def rolling(values, width, parts, kind="rms", minimum=None):
    out = np.full_like(values, np.nan, dtype=float)
    for ids in parts:
        raw = pd.DataFrame(values[ids])
        if kind == "rms":
            result = (
                raw.pow(2).rolling(width, min_periods=minimum or width).mean().pow(0.5)
            )
        else:
            result = raw.rolling(width, min_periods=minimum or width).mean()
        out[ids] = result.to_numpy()
    return out


class Source:
    def __init__(self):
        self.meta = read(SOURCE / "manifest.json")
        self.sessions = np.asarray(self.meta["sessions"])
        self.days = self.sessions.astype("datetime64[D]")
        self.parts = segments(self.sessions)
        self.segment = np.zeros(len(self.sessions), np.int16)
        for i, ids in enumerate(self.parts):
            self.segment[ids] = i
        self.ciks = np.asarray(self.meta["ciks"])
        self.roles = np.asarray(self.meta["issuer_split"])
        _, first = np.unique(self.ciks, return_index=True)
        self.canonical = np.zeros(len(self.ciks), bool)
        self.canonical[first] = True
        self.arrays = {
            name.removesuffix(".npy"): np.load(
                SOURCE / name, mmap_mode="r", allow_pickle=False
            )
            for name in self.meta["files"]
        }
        self.normal = (
            read(RUN / "normalization.json")
            if (RUN / "normalization.json").exists()
            else None
        )
        self.cache = {}
        if self.normal is not None:
            for key in ("stock", "context", "facts", "prior"):
                path = RUN / "normalized" / (key + ".npy")
                if path.exists():
                    self.cache[key] = np.load(path, mmap_mode="r")

    def normalize(self, values, key):
        normal = self.normal[key]
        return np.where(
            np.isfinite(values),
            (
                (values - np.asarray(normal["center"], np.float32))
                / np.asarray(normal["scale"], np.float32)
            ).clip(-10, 10),
            0,
        ).astype(np.float32)

    def history(self, issues, assets, view="X", length=252):
        issues, assets = np.asarray(issues, int), np.asarray(assets, int)
        if (
            (issues < length - 1)
            | (self.segment[np.maximum(issues - length + 1, 0)] != self.segment[issues])
        ).any():
            raise ValueError("History crosses missing/reserved ancestry")
        times = issues[:, None] + np.arange(-length + 1, 1)
        stock = np.asarray(self.arrays["stock"][times, assets[:, None]])
        context = np.asarray(self.arrays["context"][times])
        sm, cm = np.isfinite(stock), np.isfinite(context)
        sn = np.asarray(self.cache["stock"][times, assets[:, None]]).copy()
        cn = np.asarray(self.cache["context"][times]).copy()
        facts = np.asarray(self.cache["facts"][issues, assets]).copy()
        fm = np.isfinite(self.arrays["facts"][issues, assets])
        age = np.asarray(self.arrays["facts_publication_age"][issues, assets])
        period = np.asarray(self.arrays["facts_period_age"][issues, assets])
        known = age < 9999
        memory = np.asarray(self.arrays["filing_memory"][issues, assets], int)
        valid_memory = memory >= 0
        safe = np.maximum(memory, 0)
        fv = np.asarray(self.cache["facts"][safe, assets[:, None]]).copy()
        fmask = (
            np.isfinite(self.arrays["facts"][safe, assets[:, None]])
            & valid_memory[..., None]
        )
        pa = np.asarray(
            self.arrays["facts_publication_age"][safe, assets[:, None]], float
        )
        fa = np.asarray(self.arrays["facts_period_age"][safe, assets[:, None]], float)
        elapsed = (self.days[issues, None] - self.days[safe]).astype(int)
        fknown = (pa < 9999) & valid_memory[..., None]
        pa = np.where(fknown, pa + elapsed[..., None], 0)
        fa = np.where(fknown, fa + elapsed[..., None], 0)
        fv[~fmask] = 0
        if view == "R":
            sn[..., 12:] = 0
            sm[..., 12:] = False
            cn[..., 8:] = 0
            cm[..., 8:] = False
            facts[..., 8:] = 0
            fm[..., 8:] = False
            known[..., 8:] = False
            valid_memory[:] = False
            fv[:] = 0
            fmask[:] = False
            fknown[:] = False
            pa[:] = 0
            fa[:] = 0
        elif view != "X":
            raise ValueError(view)
        last = np.where(sm, np.arange(length)[None, :, None], -1).max(1)
        clast = np.where(cm, np.arange(length)[None, :, None], -1).max(1)
        sa = np.where(last >= 0, length - 1 - last, length).astype(np.float32) / length
        ca = (
            np.where(clast >= 0, length - 1 - clast, length).astype(np.float32) / length
        )
        if view == "R":
            sa[..., 12:] = 0
            ca[..., 8:] = 0
        return {
            "stock": sn,
            "stock_mask": sm,
            "context": cn,
            "context_mask": cm,
            "facts": facts,
            "facts_mask": fm,
            "facts_known": known,
            "facts_age": np.where(known, np.log1p(age) / np.log(461), 0).astype(
                np.float32
            ),
            "facts_period_age": np.where(
                known, np.log1p(period) / np.log(461), 0
            ).astype(np.float32),
            "stock_age": sa,
            "context_age": ca,
            "counts": np.asarray(
                self.arrays["loading_counts"][issues, assets], np.float32
            )
            / 252,
            "filing_values": fv,
            "filing_mask": fmask,
            "filing_known": fknown,
            "filing_age": (np.log1p(pa) / np.log(461)).astype(np.float32),
            "filing_period_age": (np.log1p(fa) / np.log(461)).astype(np.float32),
            "filing_available": valid_memory,
        }


def prepare_priors(source):
    r = np.asarray(source.arrays["stock"][..., 0], float)
    log_r = np.where(r > -1, np.log1p(r), np.nan)
    factor = np.asarray(source.arrays["log_drivers"], float)
    total = ewma(log_r, source.parts)
    factor_rms = ewma(factor, source.parts, initial=0.01)
    beta, count = np.full((*r.shape, 4), np.nan), np.zeros(r.shape, np.uint16)
    for ids in source.parts:
        beta[ids], count[ids] = _loadings(log_r[ids], factor[ids])
    volume = np.asarray(source.arrays["comparable_volume"])
    old_volume = rolling(volume, 20, source.parts, kind="mean", minimum=16)
    prior = np.stack(
        [
            np.log(np.maximum(total, 0.0001)),
            np.log(np.maximum(beta[..., 3], 0.0001)),
            beta[..., 0],
            beta[..., 1],
            beta[..., 2],
            *[
                np.broadcast_to(
                    np.log(np.maximum(factor_rms[:, j], 0.0001))[:, None], r.shape
                )
                for j in range(3)
            ],
            source.arrays["stock"][..., 8],
            np.log(np.maximum(rolling(log_r, 20, source.parts, minimum=16), 0.0001)),
            np.log(np.maximum(rolling(log_r, 60, source.parts, minimum=48), 0.0001)),
            source.arrays["stock"][..., 3],
            count / 252,
        ],
        -1,
    ).astype(np.float32)
    folder = RUN / "physical"
    folder.mkdir(parents=True, exist_ok=True)
    for key, value in (
        ("prior", prior),
        ("log_returns", log_r.astype(np.float32)),
        ("sigma_daily", total.astype(np.float32)),
        ("factor_rms", factor_rms.astype(np.float32)),
        ("beta", beta[..., :3].astype(np.float32)),
        ("past_volume", old_volume.astype(np.float32)),
    ):
        np.save(folder / (key + ".npy"), value)


def prepare_normalization(source):
    dates = (source.sessions >= "2010-01-01") & (source.sessions <= "2018-12-31")
    names = source.canonical & (source.roles == "fit")
    quoted = np.isfinite(source.arrays["close"][dates][:, names])
    prior = np.load(RUN / "physical/prior.npy", mmap_mode="r")
    normal = {}
    for key, values in (
        ("stock", source.arrays["stock"]),
        ("facts", source.arrays["facts"]),
        ("prior", prior),
    ):
        normal[key] = robust(
            np.where(quoted[..., None], values[dates][:, names], np.nan)
        )
    normal["context"] = robust(np.asarray(source.arrays["context"][dates]))
    normal.update(
        fit_end="2018-12-31",
        fit_ciks=sorted(set(source.ciks[names])),
        reserved_2021_numeric_read=False,
        market_rows_weighted_once_per_date=True,
        prior_names=PRIOR_NAMES,
    )
    source.normal = normal
    save(RUN / "normalization.json", normal)
    folder = RUN / "normalized"
    folder.mkdir(parents=True, exist_ok=True)
    for key, values in (
        ("stock", source.arrays["stock"]),
        ("context", source.arrays["context"]),
        ("facts", source.arrays["facts"]),
        ("prior", prior),
    ):
        np.save(folder / (key + ".npy"), source.normalize(np.asarray(values), key))


def prepare_fold(source, fold, length=252):
    start, end = FOLDS[fold]
    raw = source.arrays
    logs = np.load(RUN / "physical/log_returns.npy", mmap_mode="r")
    prior = np.load(RUN / "physical/prior.npy", mmap_mode="r")
    sigma = np.load(RUN / "physical/sigma_daily.npy", mmap_mode="r")
    factor_rms = np.load(RUN / "physical/factor_rms.npy", mmap_mode="r")
    past_volume = np.load(RUN / "physical/past_volume.npy", mmap_mode="r")
    rows = {}

    def append(key, value):
        rows.setdefault(key, []).append(value)

    returns_present = np.isfinite(logs)
    hp = np.r_[np.zeros((1, len(source.ciks)), int), np.cumsum(returns_present, 0)]
    unsafe_prefix = np.r_[
        np.zeros((1, len(source.ciks)), int), np.cumsum(raw["unsafe_transition"], 0)
    ]
    for t in range(length - 1, len(source.sessions) - 1):
        if (
            not (start <= source.sessions[t] <= end)
            or source.segment[t - length + 1] != source.segment[t]
        ):
            continue
        present = hp[t + 1] - hp[t - length + 1] >= np.ceil(0.9 * length)
        eligible = (
            present
            & source.canonical
            & np.isfinite(raw["close"][t])
            & (raw["close"][t] > 0)
        )
        assets = np.flatnonzero(eligible)
        if not len(assets):
            continue
        n = len(assets)
        y, ym, u = (
            np.zeros((n, 3), np.float32),
            np.zeros((n, 3), bool),
            np.zeros((n, 3, 6), np.float32),
        )
        um = np.zeros((n, 3), bool)
        fr, fa = (
            np.full((n, 20), np.nan, np.float32),
            np.full((n, 20), np.nan, np.float32),
        )
        fixed, fixed_mask = np.zeros((n, 7), np.float32), np.zeros((n, 7), bool)
        for j, h in enumerate((1, 5, 20)):
            maturity = t + h
            if (
                maturity >= len(source.sessions)
                or source.segment[maturity] != source.segment[t]
                or source.sessions[maturity] > end
            ):
                continue
            a, b = raw["close"][t, assets], raw["close"][maturity, assets]
            known = (
                np.isfinite(b)
                & (b > 0)
                & (
                    (unsafe_prefix[maturity + 1, assets] - unsafe_prefix[t + 1, assets])
                    == 0
                )
            )
            y[:, j] = np.where(known, np.log(np.where(known, b / a, 1)), 0)
            ym[:, j] = known
            drivers = np.asarray(raw["log_drivers"][t + 1 : maturity + 1], float)
            if np.isfinite(drivers).all():
                scale = np.maximum(factor_rms[t], 0.0001)
                cond = np.r_[
                    drivers.sum(0) / (scale * np.sqrt(h)),
                    np.log(
                        np.maximum(np.sqrt(np.mean(drivers**2, 0)), 0.00001) / scale
                    ),
                ]
                u[:, j] = cond
                um[:, j] = True
            if j == 2:
                fr[:] = np.asarray(raw["stock"][t + 1 : t + 21, assets, 0]).T
                volume = np.asarray(raw["comparable_volume"][t + 1 : t + 21, assets]).T
                fa[:] = np.log(volume / past_volume[t, assets, None])
        keep = ym.any(1)
        if not keep.any():
            continue
        valid_r = np.isfinite(fr) & (fr > -1)
        lr = np.where(valid_r, np.log1p(fr), 0)
        count = valid_r.sum(1)
        risk_mask = count >= 16
        log_risk = np.where(
            risk_mask,
            np.log(np.maximum(np.sqrt((lr**2).sum(1) / np.maximum(count, 1)), 0.00001)),
            0,
        )
        down = np.log(
            np.maximum(
                np.sqrt((np.minimum(lr, 0) ** 2).sum(1) / np.maximum(count, 1)), 0.00001
            )
        )
        valid_a = np.isfinite(fa)
        na = valid_a.sum(1)
        activity_mask = na >= 16
        activity = np.where(
            activity_mask,
            np.log(
                np.where(valid_a, np.exp(np.where(valid_a, fa, 0)), 0).sum(1)
                / np.maximum(na, 1)
            ),
            0,
        )
        fixed[:, :3], fixed_mask[:, :3] = y, ym
        fixed[:, 3], fixed_mask[:, 3] = log_risk, risk_mask
        fixed[:, 4], fixed_mask[:, 4] = down, risk_mask
        level = np.c_[np.zeros(n), np.cumsum(lr, 1)]
        fixed[:, 5] = np.min(level - np.maximum.accumulate(level, 1), 1)
        fixed_mask[:, 5] = valid_r.all(1)
        fixed[:, 6], fixed_mask[:, 6] = activity, activity_mask
        for key, value in {
            "issue": np.full(n, t, np.int16),
            "asset": assets.astype(np.int16),
            "target": y,
            "target_mask": ym,
            "condition": u,
            "condition_mask": um,
            "log_risk": log_risk.astype(np.float32),
            "risk_mask": risk_mask,
            "activity": activity.astype(np.float32),
            "activity_mask": activity_mask,
            "fixed": fixed,
            "fixed_mask": fixed_mask,
            "future_return": fr,
            "future_activity": fa,
            "teacher_mask": risk_mask,
            "sigma_daily": np.maximum(sigma[t, assets], 0.0001).astype(np.float32),
            "beta": np.nan_to_num(np.asarray(prior[t, assets, 2:5]), nan=0),
            "factor_rms": np.broadcast_to(factor_rms[t], (n, 3)).copy(),
        }.items():
            append(key, value[keep])
    folder = RUN / "data" / fold
    folder.mkdir(parents=True, exist_ok=True)
    data = {key: np.concatenate(value) for key, value in rows.items()}
    role = source.roles[data["asset"]]
    dates, inverse, counts = np.unique(
        data["issue"], return_inverse=True, return_counts=True
    )
    train_per_date = np.bincount(
        inverse, weights=(role == "fit").astype(int), minlength=len(dates)
    )
    fit_rows = role == "fit"
    weight = np.zeros(len(role), np.float32)
    weight[fit_rows] = fit_rows.sum() / (
        (train_per_date > 0).sum() * train_per_date[inverse[fit_rows]]
    )
    data.update(role=role, date_index=inverse.astype(np.int16), date_weight=weight)
    for key, value in data.items():
        np.save(folder / (key + ".npy"), value)
    support = {
        str(r): {
            "rows": int((role == r).sum()),
            "issuers": len(set(source.ciks[data["asset"][role == r]])),
            "dates": len(set(data["issue"][role == r])),
            "horizon_counts": data["target_mask"][role == r].sum(0).tolist(),
            "risk_count": int(data["risk_mask"][role == r].sum()),
            "activity_count": int(data["activity_mask"][role == r].sum()),
        }
        for r in np.unique(role)
    }
    save(
        folder / "metadata.json",
        {
            "fold": fold,
            "support": support,
            "dates": dates,
            "history": length,
            "clock": "after close t",
            "independent_horizon_masks": True,
            "short_horizons_retained_when_twenty_day_packet_unavailable": True,
        },
    )
    print({"data_fold": fold, "support": support}, flush=True)
    return support


def fit_targets():
    from scipy.special import ndtr

    folder = RUN / "data/fit"
    role = np.load(folder / "role.npy")
    fit = role == "fit"
    sigma = np.load(folder / "sigma_daily.npy")[fit]
    log_risk, rm = (
        np.load(folder / "log_risk.npy")[fit],
        np.load(folder / "risk_mask.npy")[fit],
    )
    activity, am = (
        np.load(folder / "activity.npy")[fit],
        np.load(folder / "activity_mask.npy")[fit],
    )
    fixed, fm = (
        np.load(folder / "fixed.npy")[fit],
        np.load(folder / "fixed_mask.npy")[fit],
    )
    fm &= np.load(folder / "teacher_mask.npy")[fit, None]
    dates = np.load(folder / "date_index.npy")[fit]

    def group_weights(mask):
        counts = np.bincount(dates[mask], minlength=int(dates.max()) + 1)
        return np.where(
            mask,
            len(mask)
            / (max(int((counts > 0).sum()), 1) * np.maximum(counts[dates], 1)),
            0,
        )

    risk_delta = log_risk - np.log(sigma)

    def moments(x, mask):
        w = group_weights(mask)[mask]
        center = float(np.average(x[mask], weights=w))
        scale = float(np.sqrt(np.average((x[mask] - center) ** 2, weights=w)))
        return {
            "center": center,
            "scale": max(scale, 0.001),
            "reference_mse": max(float(np.average(x[mask] ** 2, weights=w)), 1e-6),
        }

    fixed_stats = robust(np.where(fm, fixed, np.nan))
    target, target_mask = (
        np.load(folder / "target.npy")[fit],
        np.load(folder / "target_mask.npy")[fit],
    )
    sd = sigma[:, None] * np.sqrt([1, 5, 20])
    z = target / sd
    errors = (
        sd * np.sqrt(2 / np.pi) * np.exp(-0.5 * z**2)
        + target * (2 * ndtr(z) - 1)
        - sd / np.sqrt(np.pi)
    )
    reference = [
        float(
            np.average(
                errors[target_mask[:, j], j],
                weights=group_weights(target_mask[:, j])[target_mask[:, j]],
            )
        )
        for j in range(3)
    ]
    condition = np.load(folder / "condition.npy")[fit]
    condition_mask = np.load(folder / "condition_mask.npy")[fit, 2] & target_mask[:, 2]
    beta = np.load(folder / "beta.npy")[fit]
    factor_rms = np.load(folder / "factor_rms.npy")[fit]
    expected = (beta * condition[:, 2, :3] * factor_rms * np.sqrt(20)).sum(-1)
    conditional_error = ((target[:, 2] - expected) / sd[:, 2]) ** 2
    conditional_ref = float(
        np.average(
            conditional_error[condition_mask],
            weights=group_weights(condition_mask)[condition_mask],
        )
    )
    save(
        RUN / "target_normalization.json",
        {
            "risk": moments(risk_delta, rm),
            "activity": moments(activity, am),
            "fixed": fixed_stats,
            "fixed_names": FIXED_NAMES,
            "crps_reference": reference,
            "conditional_reference_mse": conditional_ref,
            "fit_end": "2018-12-31",
            "fit_only": True,
            "reference_errors_equal_date_weighted": True,
            "fixed_auxiliary_episode_support": "same return-qualified future20 episodes as learned teachers",
        },
    )


def prepare():
    assert not (RUN / "data_manifest.json").exists()
    source = Source()
    prepare_priors(source)
    prepare_normalization(source)
    support = {fold: prepare_fold(source, fold) for fold in FOLDS}
    fit_targets()
    save(
        RUN / "data_manifest.json",
        {
            "at": utc(),
            "source_manifest_sha256": sha(SOURCE / "manifest.json"),
            "support": support,
            "files": {
                str(p.relative_to(RUN)): sha(p)
                for folder in ("data", "normalized", "physical")
                for p in sorted((RUN / folder).rglob("*"))
                if p.is_file()
            },
            "normalization_sha256": sha(RUN / "normalization.json"),
            "target_normalization_sha256": sha(RUN / "target_normalization.json"),
            "selection_role": "issuer_validation",
            "calibration_roles": ["fit", "issuer_validation"],
            "development_primary_role": "fit",
            "reserved_2021_numeric_read": False,
            "old_weights_or_normalizers_loaded": False,
        },
    )


class Dataset:
    def __init__(self, fold, view="X", length=252, source=None):
        self.fold, self.view, self.length = fold, view, length
        self.source = source or Source()
        self.data = {
            p.stem: np.load(p, mmap_mode="r", allow_pickle=False)
            for p in (RUN / "data" / fold).glob("*.npy")
        }
        self.target_normal = read(RUN / "target_normalization.json")
        self.prior = np.load(RUN / "normalized/prior.npy", mmap_mode="r")
        self.raw_prior = np.load(RUN / "physical/prior.npy", mmap_mode="r")
        fit = self.data["role"] == "fit"
        dates = self.data["date_index"]
        masks = [self.data["target_mask"][:, j] for j in range(3)] + [
            self.data["target_mask"][:, 2] & self.data["condition_mask"][:, 2],
            self.data["risk_mask"],
            self.data["activity_mask"],
            self.data["teacher_mask"],
            self.data["teacher_mask"] & self.data["condition_mask"][:, 2],
        ]
        self.group_weights = np.zeros((len(dates), len(masks)), np.float32)
        for j, mask in enumerate(masks):
            valid = fit & mask
            counts = np.bincount(dates[valid], minlength=int(dates.max()) + 1)
            self.group_weights[valid, j] = fit.sum() / (
                max(int((counts > 0).sum()), 1) * counts[dates[valid]]
            )

    def __len__(self):
        return len(self.data["issue"])

    def history(self, ids):
        ids = np.asarray(ids)
        return self.source.history(
            self.data["issue"][ids], self.data["asset"][ids], self.view, self.length
        )

    def batch(self, ids, device="cpu", with_targets=True):
        ids = np.asarray(ids)
        h = {
            key: torch.as_tensor(value, device=device)
            for key, value in self.history(ids).items()
        }
        t, assets = self.data["issue"][ids], self.data["asset"][ids]
        out = {
            "history": h,
            "prior": torch.tensor(np.asarray(self.prior[t, assets]), device=device),
            "prior_mask": torch.tensor(
                np.isfinite(self.raw_prior[t, assets]), device=device
            ),
            "sigma_daily": torch.tensor(
                np.asarray(self.data["sigma_daily"][ids]), device=device
            ),
            "beta": torch.tensor(np.asarray(self.data["beta"][ids]), device=device),
            "factor_rms": torch.tensor(
                np.asarray(self.data["factor_rms"][ids]), device=device
            ),
        }
        if not with_targets:
            return out
        out["group_weights"] = torch.tensor(self.group_weights[ids], device=device)
        for key in (
            "target",
            "target_mask",
            "condition",
            "condition_mask",
            "log_risk",
            "risk_mask",
            "activity",
            "activity_mask",
            "teacher_mask",
            "date_weight",
            "fixed",
            "fixed_mask",
        ):
            out[key] = torch.tensor(np.asarray(self.data[key][ids]), device=device)
        return out

    def future(self, ids, device="cpu"):
        ids = np.asarray(ids)
        n, length = len(ids), 20
        fs, fc, ff = (
            self.source.arrays["stock"].shape[-1],
            self.source.arrays["context"].shape[-1],
            self.source.arrays["facts"].shape[-1],
        )
        r, activity = (
            np.asarray(self.data["future_return"][ids]),
            np.asarray(self.data["future_activity"][ids]),
        )
        stock, sm = (
            np.zeros((n, length, fs), np.float32),
            np.zeros((n, length, fs), bool),
        )
        for field, raw, normal in (
            (0, r, self.source.normal["stock"]),
            (8, activity, self.source.normal["stock"]),
        ):
            good = np.isfinite(raw)
            stock[..., field] = np.where(
                good,
                ((raw - normal["center"][field]) / normal["scale"][field]).clip(
                    -10, 10
                ),
                0,
            )
            sm[..., field] = good
        last = np.where(sm, np.arange(length)[None, :, None], -1).max(1)
        output = {
            "stock": stock,
            "stock_mask": sm,
            "context": np.zeros((n, length, fc), np.float32),
            "context_mask": np.zeros((n, length, fc), bool),
            "stock_age": np.where(last >= 0, length - 1 - last, length).astype(
                np.float32
            )
            / length,
            "context_age": np.zeros((n, fc), np.float32),
            "counts": np.zeros(n, np.float32),
        }
        for key in ("facts", "facts_age", "facts_period_age"):
            output[key] = np.zeros((n, ff), np.float32)
        for key in ("facts_mask", "facts_known"):
            output[key] = np.zeros((n, ff), bool)
        for key in ("filing_values", "filing_age", "filing_period_age"):
            output[key] = np.zeros((n, 4, ff), np.float32)
        for key in ("filing_mask", "filing_known"):
            output[key] = np.zeros((n, 4, ff), bool)
        output["filing_available"] = np.zeros((n, 4), bool)
        if self.view == "R":
            output["stock_age"][..., 12:] = 0
        return {
            key: torch.as_tensor(value, device=device) for key, value in output.items()
        }


if __name__ == "__main__":
    prepare()
