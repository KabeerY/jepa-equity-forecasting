"""Read-only evidence audit and an algebraic omitted-factor illustration.

Writes aggregate results beside this script. No model fitting on financial data,
source downloads, reserved-year numerical reads, or writes to earlier packages.
The two least-squares examples are constructed identities, not market evidence.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RUN = ROOT / "artifacts/research/response_persistence_2026-11-14_v1"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def persistence_scores():
    report = read(RUN / "financial_results_uncertainty_v2.json")
    with np.load(RUN / "score.npz") as data:
        score = data["scores"]
        mask = data["valid"] & np.asarray(report["fit_assets"])[None, :, None]
        counts = mask.sum(axis=1)
        totals = np.where(mask[:, None, :, :, None], score, 0).sum(axis=2)
        daily = np.divide(
            totals,
            counts[:, None, :, None],
            out=np.full_like(totals, np.nan),
            where=counts[:, None, :, None] > 0,
        )
        aggregate = np.nanmean(daily, axis=0)
        names = ["nll", "normalized_squared_error", "coverage80", "absolute_error"]
        saved = report["results"]["score"]["fit_issuers"]["all"]["arms"]
        differences = [
            abs(float(aggregate[a, b, m]) - saved[arm]["blocks"][b][name])
            for a, arm in enumerate(report["arms"])
            for b in range(2)
            for m, name in enumerate(names)
        ]
        assert max(differences) < 2e-12
        candidate = report["arms"].index(report["selection"]["candidate"])
        improvement = {}
        for reference in ["OLD252", report["selection"]["updated_control"]]:
            control = report["arms"].index(reference)
            improvement[reference] = (
                100 * (1 - aggregate[candidate, :, 1] / aggregate[control, :, 1])
            ).tolist()
        support = np.isfinite(daily[:, candidate, :, 1]).all(axis=-1)
        origins = data["origins"][support]
        segments = np.split(origins, np.where(np.diff(origins) != 1)[0] + 1)
        segment_lengths = [len(s) for s in segments]
    return {
        "candidate": report["selection"]["candidate"],
        "control": report["selection"]["updated_control"],
        "recomputed_scalar_scores": len(differences),
        "maximum_absolute_difference": max(differences),
        "relative_mse_improvement_percent": improvement,
        "scoring_origins_with_common_support": int(support.sum()),
        "contiguous_origin_segment_lengths": segment_lengths,
        "complete_60_session_blocks": sum(n // 60 for n in segment_lengths),
        "dates_divided_by_60_not_statistical_ess": int(support.sum()) / 60,
        "gates": report["gates"],
    }


def source_inventory():
    prior = read(
        ROOT / "docs/proposals/2026-11-13-company-response/review/audit_results.json"
    )
    hashes = {path: sha(ROOT / path) for path in prior["raw_source_hashes"]}
    assert hashes == prior["raw_source_hashes"]
    registry = read(
        ROOT
        / "data/processed/feature_store/worldline_layer2_v1_2026-08-27/feature_registry.json"
    )
    universe = pq.read_table(
        ROOT / "data/processed/universe_current.parquet", columns=["ticker", "cik"]
    ).to_pandas()
    market = pq.read_table(
        ROOT / "data/processed/prices/market_context.parquet",
        columns=["ticker", "date"],
    ).to_pandas()
    macro = pq.read_table(
        ROOT / "data/processed/context/macro_context.parquet",
        columns=["series_id", "historical_vintage_available"],
    ).to_pandas()
    stocks_path = ROOT / "data/processed/prices/sp500_stocks.parquet"
    stock_dates = pq.read_table(stocks_path, columns=["date"]).to_pandas()["date"]
    row_counts = {
        path: pq.ParquetFile(ROOT / path).metadata.num_rows
        for path in prior["raw_source_hashes"]
    }
    return {
        "source_hashes_match_prior_audit": True,
        "source_sha256": hashes,
        "rows": row_counts,
        "current_securities": len(universe),
        "current_unique_issuer_ciks": int(universe.cik.nunique()),
        "stock_calendar_dates": int(stock_dates.nunique()),
        "stock_metadata_first_last": [str(stock_dates.min()), str(stock_dates.max())],
        "feature_families": {
            kind: dict(Counter(f["family"] for f in registry[kind]))
            for kind in ["stock", "context"]
        },
        "market_metadata": {
            str(ticker): {
                "rows": len(g),
                "first": str(g.date.min()),
                "last": str(g.date.max()),
            }
            for ticker, g in market.groupby("ticker")
        },
        "macro_records": len(macro),
        "macro_historical_vintage_flag_true": int(
            macro.historical_vintage_available.fillna(False).sum()
        ),
        "earlier_family_screen_requoted_not_rerun": prior["family_screen"],
        "numerical_read_scope": "Original broad sources: metadata only; file hashes read bytes without decoding values. WIKI: pre-2018 financial observations only. No 2021 numerical samples read.",
    }


def dormant_volume():
    report = read(RUN / "financial_results_uncertainty_v2.json")
    path = (
        ROOT
        / "data/raw/response_v2/wiki_archive/candidate_histories_2010_2018_audit_only.parquet"
    )
    frame = pq.read_table(path).to_pandas()
    # This exact source-symbol mapping is already in response_v2/stock_data.py.
    aliases = {s: ("GHC" if s == "WPO" else s) for s in report["symbols"]}
    panel = frame[frame.ticker.isin(aliases.values())].copy()
    numeric = panel[["open", "high", "low", "close", "volume"]].to_numpy(float)
    finite = np.isfinite(numeric).all(axis=1)
    crossed = (panel.high < panel[["open", "close", "low"]].max(axis=1)) | (
        panel.low > panel[["open", "close", "high"]].min(axis=1)
    )
    assert set(panel.ticker) == set(aliases.values())
    return {
        "source": str(path.relative_to(ROOT)),
        "sha256": sha(path),
        "cohort_source_tickers_present": int(panel.ticker.nunique()),
        "raw_rows_including_preformation_warmup": len(panel),
        "first": str(panel.date.min()),
        "last": str(panel.date.max()),
        "finite_ohlcv_rows": int(finite.sum()),
        "positive_volume_rows": int((panel.volume > 0).sum()),
        "nonpositive_or_missing_volume_rows": int((~(panel.volume > 0)).sum()),
        "crossed_ohlc_rows": int(crossed.sum()),
        "recorded_split_rows": int((panel.split_ratio.fillna(1) != 1).sum()),
        "admission": "Availability count only. Verify contemporaneous quote/share units, actions and issue lag before making a volume feature. This does not qualify all rows or later histories.",
    }


def omitted_factor_examples():
    # Exact finite-sample centered orthogonal directions avoid Monte Carlo claims.
    rng = np.random.default_rng(141126)
    base = rng.standard_normal((4096, 3))
    base -= base.mean(axis=0)
    q, _ = np.linalg.qr(base)
    f, orthogonal_sector, noise = (q * np.sqrt(len(q))).T

    def estimate(rho, sector_loading):
        sector = rho * f + np.sqrt(1 - rho**2) * orthogonal_sector
        y = f + sector_loading * sector + 0.5 * noise
        one = np.linalg.lstsq(f[:, None], y, rcond=None)[0]
        both = np.linalg.lstsq(np.column_stack([f, sector]), y, rcond=None)[0]
        return {
            "market_sector_correlation": rho,
            "true_company_loadings": [1.0, sector_loading],
            "market_only_coefficient": float(one[0]),
            "both_observed_coefficients": both.tolist(),
        }

    stable = [estimate(0.0, 1.0), estimate(0.6, 1.0)]
    changed = [estimate(0.0, 0.0), estimate(0.0, 1.0)]
    assert np.allclose([x["market_only_coefficient"] for x in stable], [1, 1.6])
    assert np.allclose(
        [x["both_observed_coefficients"] for x in stable], [[1, 1], [1, 1]]
    )
    assert np.allclose([x["market_only_coefficient"] for x in changed], [1, 1])
    assert np.allclose(
        [x["both_observed_coefficients"] for x in changed], [[1, 0], [1, 1]]
    )
    return {
        "status": "Constructed omitted-variable identities; no financial inference or novelty claim.",
        "stable_company_changing_market_dependence": stable,
        "changed_sector_loading_invisible_to_market_beta": changed,
        "interpretation": "A projection coefficient may move without changed company parameters, or stay constant despite changed omitted exposure. The expanded coefficients are recoverable here because both drivers are observed and excited. This is not guaranteed with financial observations.",
    }


def main():
    output = {
        "status": "review_complete",
        "new_neural_optimizer_updates": 0,
        "persistence": persistence_scores(),
        "sources": source_inventory(),
        "available_unused_volume": dormant_volume(),
        "omitted_factor_examples": omitted_factor_examples(),
        "audit_source_sha256": sha(__file__),
        "persistence_result_sha256": sha(RUN / "financial_results_uncertainty_v2.json"),
    }
    destination = HERE / "audit.json"
    destination.write_text(
        json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "status": output["status"],
                "persistence": output["persistence"],
                "available_volume": output["available_unused_volume"],
                "output": str(destination),
            }
        )
    )


if __name__ == "__main__":
    main()
