"""New common 60-session maturity; no new source or history definition."""

from __future__ import annotations


import numpy as np
import torch
from numpy.lib.format import open_memmap

from behavior_completion.common import RUN as OLD_STUDENT
from behavior_completion.data import future_history, source_view
from information_expansion.common import RUN as SOURCE
from response_function_v2.common import RUN as TEACHER_BASE
from response_function_v2.controls import obs, obs_mask

from .common import RUN, read, save, sha, setup
from .teachers import Teacher, select

SHARED = ("context", "context_mask", "context_age")


def mature(view, issues, end):
    last = issues + 61
    legal = last < len(view.sessions)
    safe = np.minimum(last, len(view.sessions) - 1)
    return (
        legal
        & (view.sessions[safe] <= end)
        & (view.segment[issues - 126] == view.segment[safe])
    )


def load_fold(fold, mmap=True):
    return {
        p.stem: np.load(p, mmap_mode="r" if mmap else None, allow_pickle=False)
        for p in (RUN / "data" / fold).glob("*.npy")
    }


def history_cache(view, fold, issue, asset, original_rows):
    path = RUN / "histories" / fold
    path.mkdir(parents=True, exist_ok=True)
    dates, date_index = np.unique(issue, return_inverse=True)
    np.save(path / "date_index.npy", date_index)
    np.save(path / "dates.npy", dates)
    if fold == "fit":
        old = np.load(OLD_STUDENT / "fit_history/source_rows.npy")
        lookup = {int(row): i for i, row in enumerate(old)}
        positions = np.array([lookup[int(row)] for row in original_rows])
        old_dates = np.load(OLD_STUDENT / "fit_history/dates.npy")
        old_lookup = {int(t): i for i, t in enumerate(old_dates)}
        np.save(path / "source_rows.npy", positions)
        np.save(path / "date_index.npy", np.array([old_lookup[int(t)] for t in issue]))
        return
    first = view.history(int(dates[0]), "R", asset[issue == dates[0]])
    maps = {
        k: open_memmap(
            path / f"{k}.npy",
            mode="w+",
            dtype=v.dtype,
            shape=(len(dates), *v.shape) if k in SHARED else (len(issue), *v.shape[1:]),
        )
        for k, v in first.items()
    }
    for j, t in enumerate(dates):
        ids = np.flatnonzero(issue == t)
        h = view.history(int(t), "R", asset[ids])
        for key, v in h.items():
            maps[key][j if key in SHARED else ids] = v
    for value in maps.values():
        value.flush()


def prepare():
    setup()
    assert not (RUN / "data_manifest.json").exists()
    select()
    view = source_view()
    normal = read(TEACHER_BASE / "data/normalization.json")
    prior = np.isin(view.ciks, normal["prior_ciks"])
    ledger = {}
    for fold, (_, end) in view.folds.items():
        with np.load(SOURCE / "broad" / f"{fold}_samples.npz") as z:
            original_issue, original_asset = z["issue"], z["asset"]
            allowed = (
                mature(view, original_issue, end)
                & view.canonical[original_asset]
                & ~prior[original_asset]
            )
            if fold == "fit":
                allowed &= view.fit[original_asset]
            allowed &= np.isfinite(z["future_returns"]).sum(1) >= 16
            original_rows = np.flatnonzero(allowed)
            base = {
                k: z[k][allowed]
                for k in ("issue", "asset", "targets", "beta", "risk", "R")
            }
        issue, asset = base["issue"], base["asset"]
        f = np.empty((len(issue), 60, 3), np.float32)
        y = np.empty((len(issue), 60, 2), np.float32)
        mask = np.empty((len(issue), 60, 2), bool)
        scale = np.empty(len(issue), np.float32)
        denominator = np.empty(len(issue), np.float32)
        offset = np.empty(len(issue), np.float32)
        for t in np.unique(issue):
            rows = np.flatnonzero(issue == t)
            names = asset[rows]
            historical = np.asarray(view.arrays["stock"][t - 125 : t, names, 0], float)
            scales = np.maximum(np.nanstd(historical, 0), 0.002)
            past_v = np.asarray(
                view.arrays["comparable_volume"][t - 20 : t, names], float
            )
            past_count = np.isfinite(past_v).sum(0)
            denom = np.divide(
                np.nansum(past_v, 0),
                past_count,
                out=np.full(len(rows), np.nan),
                where=past_count >= 16,
            )
            future_r = np.asarray(
                view.arrays["stock"][t + 1 : t + 61, names, 0], float
            ).T
            future_v = np.asarray(
                view.arrays["comparable_volume"][t + 1 : t + 61, names], float
            ).T
            raw_f = np.asarray(view.arrays["context"][t + 1 : t + 61, :3], float)
            good_f = np.isfinite(raw_f).all(1)
            good_v = np.isfinite(future_v) & (future_v > 0) & (denom[:, None] > 0)
            yy = np.stack(
                (
                    future_r / scales[:, None],
                    np.log(np.where(good_v, future_v / denom[:, None], np.nan)),
                ),
                -1,
            )
            mm = np.isfinite(yy) & good_f[None, :, None]
            f[rows] = np.where(
                good_f[:, None],
                (raw_f - normal["factor_center"]) / normal["factor_scale"],
                0,
            )
            y[rows], mask[rows] = np.where(mm, yy, 0), mm
            scale[rows], denominator[rows] = scales, denom
            valid_r = np.isfinite(historical)
            weights = np.exp2(-np.arange(124, -1, -1) / 20)[:, None] * valid_r
            variance = view.normalization["pooled_return_scale"] ** 2
            offset[rows] = np.sqrt(
                (20 * variance + np.where(valid_r, weights * historical**2, 0).sum(0))
                / (20 + weights.sum(0))
            )
        keep = mask[..., 0].sum(1) >= 48
        base = {k: v[keep] for k, v in base.items()}
        f, y, mask, scale, denominator, offset = [
            v[keep] for v in (f, y, mask, scale, denominator, offset)
        ]
        base.update(
            f=f,
            y=y,
            mask=mask,
            return_scale=scale,
            volume_mean=denominator,
            ewma_rms=offset,
            original_rows=original_rows[keep],
            maturity=base["issue"] + 61,
        )
        path = RUN / "data" / fold
        path.mkdir(parents=True, exist_ok=True)
        for key, value in base.items():
            np.save(path / f"{key}.npy", value, allow_pickle=False)
        history_cache(view, fold, base["issue"], base["asset"], original_rows[keep])
        if fold == "fit":
            targets = base["targets"]
            center, std = np.nanmean(targets, 0), np.nanstd(targets, 0)
            phi, pmask = obs(y), obs_mask(mask)
            count = pmask.sum((0, 1))
            cond_center = (phi * pmask).sum((0, 1)) / count
            cond_std = np.sqrt(((phi - cond_center) ** 2 * pmask).sum((0, 1)) / count)
            save(
                RUN / "normalization.json",
                {
                    "target_center": center,
                    "target_scale": np.maximum(std, 1e-5),
                    "conditional_center": cond_center,
                    "conditional_scale": np.maximum(cond_std, 1e-5),
                    "future_activity_center": float(
                        np.nanmedian(np.where(mask[..., 1], y[..., 1], np.nan))
                    ),
                    "future_activity_scale": float(
                        max(np.nanstd(np.where(mask[..., 1], y[..., 1], np.nan)), 1e-3)
                    ),
                    "source_input_normalization_sha256": sha(
                        SOURCE / "broad/normalization.json"
                    ),
                    "fit_ciks": sorted(set(view.ciks[base["asset"]])),
                    "fit_maturity_end": end,
                    "conditional_reference_normalization_sha256": sha(
                        TEACHER_BASE / "data/normalization.json"
                    ),
                },
            )
            for kind in ("F", "J"):
                teacher = Teacher(kind)
                target = open_memmap(
                    path / f"aux_{kind}.npy",
                    mode="w+",
                    dtype=np.float32,
                    shape=(len(y), 32, 8),
                )
                valid = np.empty((len(y), 8), bool)
                for start in range(0, len(y), 128):
                    target[start : start + 128], valid[start : start + 128] = (
                        teacher.estimate(
                            f[start : start + 128],
                            y[start : start + 128],
                            mask[start : start + 128],
                        )
                    )
                target.flush()
                np.save(path / f"aux_{kind}_mask.npy", valid)
                count = valid.sum(0) * 32
                mu = (target * valid[:, None]).sum((0, 1), dtype=np.float64) / count
                sd = np.sqrt(
                    ((target - mu) ** 2 * valid[:, None]).sum((0, 1), dtype=np.float64)
                    / count
                )
                save(
                    RUN / f"teacher/{kind}_normalization.json",
                    {
                        "mean": mu,
                        "scale": np.maximum(sd, 1e-3),
                        "coordinate_std": sd,
                        "valid_fraction": valid.mean(0),
                        "uniform_weights": True,
                        "precision_weights": False,
                    },
                )
        ledger[fold] = {
            "rows": len(f),
            "dates": len(np.unique(base["issue"])),
            "original_rows": len(original_issue),
            "max_maturity": str(view.sessions[base["maturity"].max()]),
            "removed_before_return_count": int(len(original_issue) - allowed.sum()),
            "removed_return_count": int((~keep).sum()),
            "rows_by_split": {
                str(g): int((view.split[base["asset"]] == g).sum())
                for g in np.unique(view.split)
            },
        }
        print({"prepared_fold": fold, **ledger[fold]}, flush=True)
    save(
        RUN / "data_manifest.json",
        {
            "folds": ledger,
            "source_manifest_sha256": sha(SOURCE / "final_manifest.json"),
            "files": {
                str(p.relative_to(RUN)): sha(p)
                for folder in (RUN / "data", RUN / "histories", RUN / "teacher")
                for p in folder.rglob("*")
                if p.is_file()
            },
            "prior_ciks_excluded": normal["prior_ciks"],
            "teacher_updates": 0,
            "reserved_2021_used": False,
        },
    )


class Dataset:
    def __init__(self, fold):
        self.fold = fold
        self.data = load_fold(fold)
        self.norm = read(RUN / "normalization.json")
        self.view = source_view()
        hp = RUN / "histories" / fold
        self.date_index = np.load(hp / "date_index.npy")
        self.source_rows = (
            np.load(hp / "source_rows.npy")
            if fold == "fit"
            else np.arange(len(self.data["issue"]))
        )
        root = OLD_STUDENT / "fit_history" if fold == "fit" else hp
        self.history = {
            p.stem: np.load(p, mmap_mode="r")
            for p in root.glob("*.npy")
            if p.stem not in ("source_rows", "dates", "date_index")
        }
        self.aux_norm = {
            k: read(RUN / f"teacher/{k}_normalization.json") for k in ("F", "J")
        }

    def batch(self, rows, arm="D", weight=None):
        rows = np.asarray(rows)
        h = {}
        for key, value in self.history.items():
            index = self.date_index[rows] if key in SHARED else self.source_rows[rows]
            # All keys are per-row here, including shared context; Encoder accepts both.
            h[key] = torch.as_tensor(np.asarray(value[index]).copy())
        y = np.asarray(self.data["y"][rows])
        mask = np.asarray(self.data["mask"][rows])
        q = (
            np.asarray(self.data["targets"][rows]) - self.norm["target_center"]
        ) / self.norm["target_scale"]
        phi = (obs(y) - self.norm["conditional_center"]) / self.norm[
            "conditional_scale"
        ]
        result = {
            "history": h,
            "q": torch.tensor(np.nan_to_num(q), dtype=torch.float32),
            "valid": torch.tensor(np.isfinite(q)),
            "conditional": torch.tensor(phi, dtype=torch.float32),
            "conditional_mask": torch.tensor(obs_mask(mask)),
            "f": torch.tensor(np.asarray(self.data["f"][rows]).copy()),
            "row_weight": torch.ones(len(rows)) / len(rows)
            if weight is None
            else torch.tensor(weight, dtype=torch.float32),
        }
        if self.fold == "fit":
            r = np.where(
                mask[:, :20, 0],
                y[:, :20, 0] * self.data["return_scale"][rows, None],
                np.nan,
            )
            a = np.where(mask[:, :20, 1], y[:, :20, 1], np.nan)
            result["future"] = future_history(r, a, self.norm, self.view.normalization)
            if arm in ("F", "J"):
                norm = self.aux_norm[arm]
                result["auxiliary"] = torch.tensor(
                    (self.data[f"aux_{arm}"][rows] - norm["mean"]) / norm["scale"],
                    dtype=torch.float32,
                )
                result["auxiliary_mask"] = torch.tensor(
                    np.asarray(self.data[f"aux_{arm}_mask"][rows]).copy()
                )
        return result


if __name__ == "__main__":
    prepare()
