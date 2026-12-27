"""Materialize only legal fit-era response packets; never read later labels."""

from __future__ import annotations

import hashlib

import numpy as np

from information_expansion.common import RUN as SOURCE
from information_expansion.dataset import View

from .common import CONFIG, RUN, read, save, setup, sha, utc
from .synthetic import bank


def prepare():
    setup()
    cfg = read(CONFIG)
    path = RUN / "data"
    path.mkdir(exist_ok=True)
    assert not (path / "manifest.json").exists(), (
        "Use the prepared packet, never silently replace it"
    )
    view = View("broad")
    assert not any(s.startswith("2021") for s in view.sessions)
    eligible = np.flatnonzero(view.fit & view.canonical)
    prior = np.array(
        [
            int(
                hashlib.sha256(
                    ("response-function-prior:" + str(view.ciks[a])).encode()
                ).hexdigest(),
                16,
            )
            % 7
            == 0
            for a in eligible
        ]
    )
    prior_assets = eligible[prior]
    scored_assets = eligible[~prior]
    fit_dates = (view.sessions >= "2010-01-01") & (view.sessions <= "2014-12-31")
    factors = np.asarray(view.arrays["context"][fit_dates, :3], float)
    factor_scale = np.nanstd(factors, 0)
    assert np.isfinite(factor_scale).all() and (factor_scale > 0).all()
    factor_center = np.nanmean(factors, 0)
    known = np.isfinite(factors).all(1)
    rng = np.random.default_rng(151115)
    queries = ((factors[known] - factor_center) / factor_scale)[
        rng.choice(known.sum(), 32, replace=False)
    ].astype("float32")
    records, counts, reference = [], {}, []
    for role, (start, end) in cfg["financial_roles"].items():
        for length in cfg["synthetic_lengths"]:
            values = {
                k: []
                for k in (
                    "f",
                    "y",
                    "mask",
                    "issue",
                    "asset",
                    "return_scale",
                    "volume_mean",
                )
            }
            origins = [
                i
                for i in range(126, len(view.sessions) - length - 1)
                if i % cfg["financial_issue_stride"] == 0
                and start <= view.sessions[i] <= end
                and view.sessions[i + length] <= end
                and view.segment[i - 126] == view.segment[i + length]
            ]
            for issue in origins:
                future_f = np.asarray(
                    view.arrays["context"][issue + 1 : issue + length + 1, :3], float
                )
                good_f = np.isfinite(future_f).all(1)
                if good_f.mean() < 0.8:
                    continue
                possible = []
                local = {}
                for asset in eligible:
                    past_r = np.asarray(
                        view.arrays["stock"][issue - 125 : issue, asset, 0], float
                    )
                    if np.isfinite(past_r).sum() < 101:
                        continue
                    scale = max(float(np.nanstd(past_r)), 0.002)
                    v0 = np.asarray(
                        view.arrays["comparable_volume"][issue - 20 : issue, asset],
                        float,
                    )
                    denominator = (
                        float(np.nanmean(v0)) if np.isfinite(v0).sum() >= 16 else np.nan
                    )
                    r = np.asarray(
                        view.arrays["stock"][issue + 1 : issue + length + 1, asset, 0],
                        float,
                    )
                    v = np.asarray(
                        view.arrays["comparable_volume"][
                            issue + 1 : issue + length + 1, asset
                        ],
                        float,
                    )
                    volume_ok = (
                        np.isfinite(v)
                        & (v > 0)
                        & np.isfinite(denominator)
                        & (denominator > 0)
                    )
                    y = np.stack(
                        (
                            r / scale,
                            np.log(np.where(volume_ok, v / denominator, np.nan)),
                        ),
                        -1,
                    )
                    mask = np.isfinite(y) & good_f[:, None]
                    if mask[:, 0].mean() < 0.8:
                        continue
                    f = np.where(
                        good_f[:, None], (future_f - factor_center) / factor_scale, 0
                    ).astype("float32")
                    y = np.where(mask, y, 0).astype("float32")
                    if role == "train" and length == 60 and asset in prior_assets:
                        both = mask.all(1)
                        reference.append((f[both][::5], y[both][::5]))
                    if asset not in scored_assets:
                        continue
                    possible.append(asset)
                    local[asset] = (f, y, mask, scale, denominator)
                if not possible:
                    continue
                selected = rng.choice(
                    possible,
                    min(len(possible), cfg["financial_max_issuers_per_date"]),
                    replace=False,
                )
                for asset in sorted(selected):
                    f, y, mask, scale, denominator = local[asset]
                    for key, value in [
                        ("f", f),
                        ("y", y),
                        ("mask", mask),
                        ("issue", issue),
                        ("asset", asset),
                        ("return_scale", scale),
                        ("volume_mean", denominator),
                    ]:
                        values[key].append(value)
                    records.append(
                        {
                            "role": role,
                            "length": length,
                            "issue": str(view.sessions[issue]),
                            "cutoff": str(view.sessions[issue - 1]),
                            "history_start": str(view.sessions[issue - 126]),
                            "maturity": str(view.sessions[issue + length]),
                            "asset": int(asset),
                            "cik": str(view.ciks[asset]),
                        }
                    )
            arrays = {k: np.asarray(v) for k, v in values.items()}
            assert len(arrays["f"]) and arrays["f"].shape[1:] == (length, 3)
            np.savez_compressed(path / f"financial_{role}_{length}.npz", **arrays)
            counts[f"{role}_{length}"] = {
                "episodes": len(arrays["f"]),
                "dates": len(set(arrays["issue"])),
                "issuers": len(set(arrays["asset"])),
            }
    assert reference
    rf = np.concatenate([x[0] for x in reference])
    ry = np.concatenate([x[1] for x in reference])
    ids = rng.choice(len(rf), min(len(rf), 512), replace=False)
    np.savez_compressed(
        path / "financial_reference.npz",
        f=rf[ids],
        y=ry[ids],
        mask=np.ones((len(ids), 2), bool),
        queries=queries,
    )
    for role, count, seed in [
        ("train", cfg["synthetic_train_episodes"], 15111510),
        ("validation", cfg["synthetic_validation_episodes"], 15111520),
    ]:
        np.savez_compressed(path / f"synthetic_{role}.npz", **bank(seed, count))
    ref = bank(15111530, 64)
    flat = {k: ref[k].reshape(-1, ref[k].shape[-1]) for k in ("f", "y", "mask")}
    ids = rng.choice(len(flat["f"]), 512, replace=False)
    np.savez_compressed(
        path / "synthetic_reference.npz",
        **{k: v[ids] for k, v in flat.items()},
        queries=flat["f"][ids[:32]],
    )
    save(path / "episodes.json", records)
    assert all(
        r["maturity"] <= cfg["financial_roles"][r["role"]][1]
        and not any("2021" in r[k] for k in ("history_start", "issue", "maturity"))
        for r in records
    )
    save(
        path / "normalization.json",
        {
            "factor_center": factor_center,
            "factor_scale": factor_scale,
            "fit_end": "2014-12-31",
            "return_scale": "std on issue-125:issue, minimum .002; no issue/future return",
            "activity": "log daily comparable volume / fixed issue-20:issue mean; independent mask",
            "prior_ciks": sorted(set(view.ciks[prior_assets])),
            "coder_ciks": sorted(set(view.ciks[scored_assets])),
            "source": str(SOURCE),
            "2019_or_later_outcomes_opened": False,
        },
    )
    save(
        path / "manifest.json",
        {
            "at_utc": utc(),
            "files": {p.name: sha(p) for p in sorted(path.glob("*")) if p.is_file()},
            "source_manifest_sha256": sha(SOURCE / "final_manifest.json"),
            "financial_packets": counts,
            "financial_episode_records": len(records),
            "future_only_teacher": True,
            "historical_forecasters_trained": 0,
            "prior_and_scored_issuer_overlap": False,
            "reserved_2021_used": False,
        },
    )
    print({"prepared": counts, "episode_records": len(records)}, flush=True)


if __name__ == "__main__":
    prepare()
