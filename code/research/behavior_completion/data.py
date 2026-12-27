"""Read-only use of sealed histories, with separately matured return/activity packets."""

from __future__ import annotations

import json

import numpy as np
import torch
from numpy.lib.format import open_memmap

from information_expansion.common import RUN as BASE
from information_expansion.controls import read_samples
from information_expansion.dataset import View

from .common import RUN, save, sha


def source_view():
    view = View("broad")
    view.normalization = json.loads((view.path / "normalization.json").read_text())
    return view


def eligible(view, data):
    mask = view.fit[data["asset"]] & view.canonical[data["asset"]]
    assert (np.isfinite(data["future_returns"][mask]).sum(1) >= 16).all()
    return np.flatnonzero(mask)


def future_packet(view, data):
    values = np.full((len(data["issue"]), 20), np.nan, np.float32)
    denominators = np.full(len(values), np.nan)
    rms = np.full(len(values), np.nan)
    for issue in np.unique(data["issue"]):
        issue = int(issue)
        rows = np.flatnonzero(data["issue"] == issue)
        assets = data["asset"][rows]
        assert view.segment[issue - 126] == view.segment[issue + 21]
        past = np.asarray(
            view.arrays["comparable_volume"][issue - 20 : issue, assets], float
        )
        future = np.asarray(
            view.arrays["comparable_volume"][issue + 1 : issue + 21, assets], float
        ).T
        count = np.isfinite(past).sum(0)
        denominator = np.divide(
            np.nansum(past, 0), count, out=np.full(len(rows), np.nan), where=count >= 16
        )
        good = (future > 0) & np.isfinite(future) & (denominator[:, None] > 0)
        values[rows] = np.where(good, np.log(future / denominator[:, None]), np.nan)
        denominators[rows] = denominator
        r = np.asarray(view.arrays["stock"][issue - 125 : issue, assets, 0], float)
        valid = np.isfinite(r)
        w = np.exp2(-np.arange(124, -1, -1) / 20)[:, None] * valid
        prior = view.normalization["pooled_return_scale"] ** 2
        rms[rows] = np.sqrt(
            (20 * prior + np.where(valid, w * r * r, 0).sum(0)) / (20 + w.sum(0))
        )
    valid = np.isfinite(values)
    observed = valid.sum(1) >= 16
    label = np.log(
        np.divide(
            np.where(valid, np.exp(values), 0).sum(1),
            valid.sum(1),
            out=np.full(len(values), np.nan),
            where=observed,
        )
    )
    expected = data["targets"][:, 4]
    np.testing.assert_allclose(label, expected, atol=2e-6, rtol=2e-6, equal_nan=True)
    return {
        "log_daily_relative_volume": values,
        "past_volume_mean": denominators,
        "issue_total_ewma_rms": rms,
        "issue": data["issue"],
        "asset": data["asset"],
        "source_maturity": data["source_maturity"],
    }


def prepare():
    view = source_view()
    manifests = {}
    for fold in view.folds:
        data = read_samples("broad", fold)
        packet = future_packet(view, data)
        path = RUN / "future" / f"{fold}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **packet)
        manifests[fold] = {
            "sample_sha256": sha(BASE / "broad" / f"{fold}_samples.npz"),
            "future_sha256": sha(path),
            "rows": len(data["issue"]),
            "activity_daily_values": int(
                np.isfinite(packet["log_daily_relative_volume"]).sum()
            ),
            "complete_outcome_maturity": True,
        }
        if fold == "fit":
            ids = eligible(view, data)
            assert len(ids) == 112110
            values = packet["log_daily_relative_volume"][ids]
            center = float(np.nanmedian(values))
            scale = float(1.4826 * np.nanmedian(abs(values - center)))
            if not np.isfinite(scale) or scale < 1e-8:
                scale = 1.0
            targets = data["targets"][ids]
            target_center = np.nanmean(targets, 0)
            target_scale = np.nanstd(targets, 0)
            target_scale = np.where(
                np.isfinite(target_scale) & (target_scale > 1e-8), target_scale, 1
            )
            save(
                RUN / "normalization.json",
                {
                    "future_activity_center": center,
                    "future_activity_scale": scale,
                    "target_center": target_center,
                    "target_scale": target_scale,
                    "fit_end": "2018-12-31",
                    "fit_ciks": sorted(set(view.ciks[data["asset"][ids]])),
                    "future_denominator": "fixed origin past20 mean, at least16 observations, same as observable label",
                    "history_normalization_sha256": sha(
                        BASE / "broad/normalization.json"
                    ),
                },
            )
            cache_history(view, data, ids)
        print({"future_packet": fold, **manifests[fold]}, flush=True)
    save(
        RUN / "data_manifest.json",
        {
            "folds": manifests,
            "base_manifest_sha256": sha(BASE / "final_manifest.json"),
            "reserved_2021_ancestry": False,
            "alpaca_records": 0,
            "future_arrays_separate_from_inputs": True,
        },
    )


def cache_history(view, data, ids):
    path = RUN / "fit_history"
    path.mkdir(parents=True, exist_ok=True)
    dates = np.unique(data["issue"][ids])
    first = view.history(
        int(dates[0]), "R", data["asset"][ids[data["issue"][ids] == dates[0]]]
    )
    shared = {"context", "context_mask", "context_age"}
    maps = {}
    for key, value in first.items():
        shape = (
            (len(dates), *value.shape)
            if key in shared
            else (len(ids), *value.shape[1:])
        )
        maps[key] = open_memmap(
            path / f"{key}.npy", mode="w+", dtype=value.dtype, shape=shape
        )
    for date_index, issue in enumerate(dates):
        positions = np.flatnonzero(data["issue"][ids] == issue)
        h = view.history(int(issue), "R", data["asset"][ids[positions]])
        for key, value in h.items():
            if key in shared:
                maps[key][date_index] = value
            else:
                maps[key][positions] = value
    for value in maps.values():
        value.flush()
    np.save(path / "source_rows.npy", ids, allow_pickle=False)
    np.save(path / "dates.npy", dates, allow_pickle=False)
    save(
        path / "manifest.json",
        {
            "files": {p.name: sha(p) for p in sorted(path.glob("*.npy"))},
            "rows": len(ids),
            "mode": "R; C is the exact mask-derived nested view",
            "future_fields": 0,
        },
    )


def core_history(history):
    h = {k: v.copy() for k, v in history.items()}
    h["stock"][..., 8:] = 0
    h["stock_mask"][..., 8:] = False
    h["stock_age"][..., 8:] = 1
    h["context"][..., 6:] = 0
    h["context_mask"][..., 6:] = False
    h["context_age"][..., 6:] = 1
    for key in ("facts", "facts_mask", "facts_known", "facts_age", "facts_period_age"):
        h[key][..., 4:] = 0
    return h


def future_history(returns, activity, normalization, history_normalization):
    from information_expansion.model import future_history as old_future

    h = old_future(returns, history_normalization)
    a = torch.as_tensor(activity, dtype=torch.float32)
    good = torch.isfinite(a)
    value = (
        (a - normalization["future_activity_center"])
        / normalization["future_activity_scale"]
    ).clamp(-10, 10)
    h["stock"][..., 8] = torch.where(good, value, 0)
    h["stock_mask"][..., 8] = good
    return h


class TrainingData:
    def __init__(self):
        self.view = source_view()
        self.raw = read_samples("broad", "fit")
        self.norm = json.loads((RUN / "normalization.json").read_text())
        self.ids = np.load(RUN / "fit_history/source_rows.npy")
        self.dates = np.load(RUN / "fit_history/dates.npy")
        self.date_lookup = {int(t): i for i, t in enumerate(self.dates)}
        self.history = {
            p.stem: np.load(p, mmap_mode="r", allow_pickle=False)
            for p in (RUN / "fit_history").glob("*.npy")
            if p.stem not in ("source_rows", "dates")
        }
        self.data = {k: v[self.ids] for k, v in self.raw.items() if k not in ("C", "R")}
        with np.load(RUN / "future/fit.npz", allow_pickle=False) as z:
            self.activity = z["log_daily_relative_volume"][self.ids]
        y = (self.data["targets"] - self.norm["target_center"]) / self.norm[
            "target_scale"
        ]
        self.valid = np.isfinite(y)
        self.q = np.where(self.valid, y, 0).astype(np.float32)
        _, self.asset_groups = np.unique(self.view.ciks, return_inverse=True)

    def batch(self, schedule, index, mode):
        pool = schedule["pool"][index]
        pool = pool[pool >= 0]
        issue = int(schedule["issue"][index])
        date_index = self.date_lookup[issue]
        h = {
            key: np.asarray(
                value[
                    date_index
                    if key in ("context", "context_mask", "context_age")
                    else pool
                ]
            ).copy()
            for key, value in self.history.items()
        }
        if mode == "C":
            h = core_history(h)
        elif mode != "R":
            raise ValueError(mode)
        h = {k: torch.as_tensor(v) for k, v in h.items()}
        assets = self.data["asset"][pool]
        groups = self.asset_groups[assets]
        assert len(np.unique(groups)) == len(pool)
        assert (self.view.split[assets] == "fit").all() and self.view.canonical[
            assets
        ].all()
        future = future_history(
            self.data["future_returns"][pool],
            self.activity[pool],
            self.norm,
            self.view.normalization,
        )
        n = int(schedule["n_scored"][index])
        scored = np.arange(len(pool)) < n
        obs_weights = np.zeros((len(pool), 8), np.float32)
        obs_weights[:n] = schedule["obs_weights"][index, :n]
        lat_weights = np.zeros(len(pool), np.float32)
        lat_weights[:n] = schedule["latent_weight"][index]
        return {
            "history": h,
            "future": future,
            "q": torch.tensor(self.q[pool]),
            "valid": torch.tensor(self.valid[pool]),
            "groups": torch.tensor(groups),
            "scored": torch.tensor(scored),
            "obs_weights": torch.tensor(obs_weights),
            "latent_weights": torch.tensor(lat_weights),
            "moment_rate": float(schedule["moment_rate"][index]),
        }


if __name__ == "__main__":
    prepare()
