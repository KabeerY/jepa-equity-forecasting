"""Recompute every MNST-derived field, without changing any sealed input."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from information_expansion.dataset import View
from information_expansion.panel import physical_view, read_prices

from .common import BASE, PROJECT, SOURCE, STUDENT, read, save, sha, utc


def build():
    assert not (SOURCE / "manifest.json").exists(), "Source version is immutable"
    base = View("broad")
    asset = base.meta["tickers"].index("MNST")
    dates = pd.to_datetime(base.sessions)
    admission_file = STUDENT / "data_quality_audit/repaired/admission.json"
    admission = read(admission_file)
    patch = np.isin(base.sessions, admission["patched_dates"])
    assert patch.sum() == 18 and not any(s.startswith("2021") for s in base.sessions)
    raw_path = PROJECT / "data/processed/prices/sp500_stocks.parquet"
    raw = read_prices(raw_path, str(base.sessions[-1]), tickers=["MNST"])
    raw = raw.set_index("date").reindex(dates)
    prices = {k: raw[k].to_numpy(float)[:, None] for k in ("open", "high", "low", "close", "volume")}
    splits = raw.stock_splits.to_numpy(float)[:, None]
    prices["splits"] = np.where(np.isfinite(splits) & (splits > 0), splits, 1)
    market_path = PROJECT / "data/processed/prices/market_context.parquet"
    market = read_prices(market_path, str(base.sessions[-1]), tickers=["SPY", "TLT", "HYG", "LQD"])
    market = market.pivot(index="date", columns="ticker", values="close").reindex(dates)
    factors = np.full((len(dates), 3), np.nan)
    for ids in base.parts:
        r = market.iloc[ids].pct_change(fill_method=None)
        factors[ids] = np.c_[r.SPY, r.TLT, r.HYG - r.LQD]
    unit_file = BASE / "dollar_volume_units.json"
    admitted = next(v["private_proxy_admitted"] for v in read(unit_file)["securities"] if v["ticker"] == "MNST")
    original = physical_view(prices, factors, base.parts, np.array([admitted]))
    original_arrays = (original[0], original[3], original[4], prices["close"])
    names = ("stock", "loading_counts", "comparable_volume", "close")
    for name, recreated in zip(names, original_arrays, strict=True):
        expected = np.asarray(base.arrays[name][:, asset : asset + 1])
        np.testing.assert_allclose(recreated, expected, rtol=2e-6, atol=2e-7, equal_nan=True, err_msg=name)
    # Express all candles in the unchanged old-prefix share unit. Price x volume
    # is invariant. No magnitude-based filtering or new vendor rows are applied.
    for key in ("open", "high", "low", "close"):
        prices[key][patch] *= 2
    prices["volume"][patch] /= 2
    fixed = physical_view(prices, factors, base.parts, np.array([admitted]))
    fixed_arrays = (fixed[0], fixed[3], fixed[4], prices["close"])
    SOURCE.mkdir(parents=True, exist_ok=True)
    changes, outputs = {}, {}
    for name, repaired in zip(names, fixed_arrays, strict=True):
        original_full = np.asarray(base.arrays[name])
        result = original_full.copy()
        result[:, asset : asset + 1] = repaired
        equal = np.isclose(result, original_full, rtol=0, atol=0, equal_nan=True)
        affected = ~equal if equal.ndim == 2 else ~equal.all(-1)
        assert not affected[:, np.arange(len(base.ciks)) != asset].any()
        assert not affected[: np.flatnonzero(patch)[0]].any()
        path = SOURCE / (name + ".npy")
        np.save(path, result)
        outputs[path.name] = sha(path)
        changed_dates = base.sessions[affected[:, asset]]
        changes[name] = {"changed_values": int((~equal).sum()), "changed_sessions": changed_dates.tolist()}
    for name, file in (("close", "MNST_common_unit_close.npy"), ("comparable_volume", "MNST_common_unit_volume.npy")):
        np.testing.assert_allclose(np.load(SOURCE / (name + ".npy"))[:, asset], np.load(STUDENT / "data_quality_audit/repaired" / file), equal_nan=True)
    references = [BASE / "broad/manifest.json", BASE / "final_manifest.json", raw_path, market_path, unit_file, admission_file, Path(__file__)]
    references.extend(BASE / "broad" / name for name in base.meta["files"])
    save(SOURCE / "manifest.json", {
        "created_at": utc(), "source_version": "broad_quote_units_v2", "base": BASE / "broad",
        "outputs": outputs, "references": {str(p.relative_to(PROJECT)): sha(p) for p in references},
        "asset": asset, "ticker": "MNST", "patch_dates": admission["patched_dates"], "changes": changes,
        "old_source_reproduction": "all 12 fields, loading counts, comparable volume and close verified before repair",
        "corporate_action_basis": "old-prefix constant share unit; all OHLC x2 and volume /2 on 18 evidenced dates",
        "reserved_2021_numeric_read": False, "fresh_downloads": 0,
        "old_artifacts_modified": False, "source_scope": base.meta["capital_domain"],
        "claim": "unit-coherent versioned proxy, not a point-in-time master or a certified total-return series",
    })
    print({"source_repaired": True, "changed_sessions": {k: len(v["changed_sessions"]) for k, v in changes.items()}}, flush=True)


class RepairedView(View):
    def __init__(self):
        super().__init__("broad")
        self.source_manifest = read(SOURCE / "manifest.json")
        for name, digest in self.source_manifest["outputs"].items():
            path = SOURCE / name
            if sha(path) != digest:
                raise ValueError(f"Source checksum mismatch: {name}")
            self.arrays[name.removesuffix(".npy")] = np.load(path, mmap_mode="r", allow_pickle=False)


if __name__ == "__main__":
    build()
