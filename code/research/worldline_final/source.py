"""New source admission; no old source, weights or sealed files are rewritten."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from information_expansion.panel import physical_view, read_prices, rolling, segments

from .common import BASE, CONFIG, PROJECT, REPAIR, RUN, SOURCE, read, save, sha, utc
from .facts import EXTRA, materialize

ETFS = (
    "SPY",
    "TLT",
    "HYG",
    "LQD",
    "QQQ",
    "IWM",
    "DIA",
    "IYR",
    "IYZ",
    "GLD",
    "XLB",
    "XLC",
    "XLI",
    "XLP",
    "XLRE",
    "XLU",
    "XLV",
    "XLY",
)
VALIDATORS = ("XLK", "XLF", "XLE")


def price_admission():
    assert not (SOURCE / "prices_admitted.json").exists()
    meta = read(BASE / "broad/manifest.json")
    sessions, tickers = np.asarray(meta["sessions"]), meta["tickers"]
    assert not any(s.startswith("2021") for s in sessions)
    parts = segments(sessions)
    raw_path = PROJECT / "data/processed/prices/sp500_stocks.parquet"
    market_path = PROJECT / "data/processed/prices/market_context.parquet"
    raw = read_prices(raw_path, "2026-08-27", tickers=tickers)
    market = read_prices(market_path, "2026-08-27", tickers=ETFS)
    assert not set(market.ticker) & set(VALIDATORS)
    grid = pd.to_datetime(sessions)

    def pivot(field):
        return (
            raw.pivot(index="date", columns="ticker", values=field)
            .reindex(index=grid, columns=tickers)
            .to_numpy(float)
        )

    prices = {k: pivot(k) for k in ("open", "high", "low", "close", "volume")}
    splits = pivot("stock_splits")
    prices["splits"] = np.where(np.isfinite(splits) & (splits > 0), splits, 1)
    admission = read(
        PROJECT
        / "artifacts/research/response_student_usefulness_2026-11-15_v1/data_quality_audit/repaired/admission.json"
    )
    patched = np.isin(sessions, admission["patched_dates"])
    asset = tickers.index("MNST")
    for field in ("open", "high", "low", "close"):
        prices[field][patched, asset] *= 2
    prices["volume"][patched, asset] /= 2
    np.testing.assert_array_equal(
        prices["close"], np.load(REPAIR / "close.npy", mmap_mode="r")
    )
    m = market.pivot(index="date", columns="ticker", values="close").reindex(grid)
    f = np.full((len(sessions), 3), np.nan)
    log_f = np.full_like(f, np.nan)
    etf_returns = np.full((len(sessions), len(ETFS)), np.nan)
    for ids in parts:
        returns = m.iloc[ids].pct_change(fill_method=None)
        f[ids] = np.c_[returns.SPY, returns.TLT, returns.HYG - returns.LQD]
        log_f[ids] = np.c_[
            np.log1p(returns.SPY),
            np.log1p(returns.TLT),
            np.log1p(returns.HYG) - np.log1p(returns.LQD),
        ]
        etf_returns[ids] = returns.reindex(columns=ETFS).to_numpy()
    units = read(BASE / "dollar_volume_units.json")
    dvol_ok = {v["ticker"] for v in units["securities"] if v["private_proxy_admitted"]}
    old = np.load(REPAIR / "stock.npy", mmap_mode="r")
    reconstructed = physical_view(
        prices, f, parts, np.array([t in dvol_ok for t in tickers])
    )
    np.testing.assert_allclose(
        reconstructed[0], old, atol=2e-7, rtol=2e-6, equal_nan=True
    )
    unsafe = np.zeros(prices["close"].shape, bool)
    actions = []
    split_dates = defaultdict(list)
    for t, j in zip(*np.where(prices["splits"] != 1), strict=True):
        date, ticker, ratio = (
            str(sessions[t]),
            tickers[j],
            float(prices["splits"][t, j]),
        )
        split_dates[ticker].append(date)
        record = {
            "ticker": ticker,
            "session": date,
            "split_ratio": ratio,
            "source": "cached corporate-action field",
            "basis": "vendor-comparable; no second split adjustment",
            "unit_repair_applied": ticker == "MNST"
            and date in admission["patched_dates"],
        }
        if t > 0 and np.isfinite(prices["close"][t - 1 : t + 1, j]).all():
            move = prices["close"][t, j] / prices["close"][t - 1, j]
            unit_like = (
                abs(np.log(move) - abs(np.log(ratio))) < 0.08
                or abs(np.log(move) + abs(np.log(ratio))) < 0.08
            )
            record["possible_unreconciled_unit_jump"] = bool(
                unit_like and abs(np.log(move)) > 0.2
            )
            if record["possible_unreconciled_unit_jump"]:
                unsafe[t, j] = True
                record["admission"] = (
                    "unknown; crossing return labels/derived histories masked, not mechanically repaired"
                )
        actions.append(record)
    # This is a documented economic-claim transition, not a price-magnitude rule.
    if "2018-07-10" in sessions:
        t, j = list(sessions).index("2018-07-10"), tickers.index("KDP")
        unsafe[t, j] = True
        actions.append(
            {
                "ticker": "KDP",
                "session": "2018-07-10",
                "type": "merger/special cash distribution",
                "cash_per_original_share": 103.75,
                "admission": "crossing comparable-capital claim not used for this new forecast domain",
                "evidence": "https://news.keuriggreenmountain.com/all-press-releases/press-release-details/2018/Keurig-Dr-Pepper-Announces-Successful-Completion-of-the-Merger-between-Keurig-Green-Mountain-and-Dr-Pepper-Snapple-Group/default.aspx",
            }
        )
    returns = reconstructed[2].copy()
    returns[unsafe] = np.nan
    fixed = physical_view(
        prices,
        f,
        parts,
        np.array([t in dvol_ok for t in tickers]),
        capital_returns=returns,
    )
    stock = fixed[0]
    stock[unsafe, 11] = np.nan
    denominator = prices["high"] - prices["low"]
    candle = np.isfinite(stock[..., 2]) & (denominator > 0)
    position = np.divide(
        prices["close"] - prices["low"],
        denominator,
        out=np.full_like(denominator, np.nan),
        where=candle,
    )
    stock = np.concatenate([stock, position[..., None]], -1).astype(np.float32)
    context = np.asarray(np.load(BASE / "broad/context.npy", mmap_mode="r")).copy()
    extras, names = [], []
    for j, ticker in enumerate(ETFS):
        if ticker in ("SPY", "TLT"):
            continue
        values = etf_returns[:, j : j + 1]
        extras.extend([values, rolling(values, 20, "std", parts)])
        names.extend([ticker + "_capital_return1", ticker + "_capital_std20"])
    context = np.concatenate([context, *extras], -1).astype(np.float32)
    arrays = {
        "stock": stock,
        "context": context,
        "close": prices["close"],
        "log_drivers": log_f.astype(np.float32),
        "loading_counts": fixed[3],
        "comparable_volume": fixed[4].astype(np.float32),
        "unsafe_transition": unsafe,
    }
    SOURCE.mkdir(parents=True, exist_ok=True)
    for name, values in arrays.items():
        np.save(SOURCE / (name + ".npy"), values)
    save(SOURCE / "split_dates.json", split_dates)
    save(
        SOURCE / "action_audit.json",
        {
            "actions": actions,
            "ordinary_split_events": int((prices["splits"] != 1).sum()),
            "unsafe_transition_rows": int(unsafe.sum()),
            "basis_reconstruction": "old 12 fields reproduced before new-domain exclusions",
            "no_return_magnitude_filter": True,
            "scope": "all cached split markers plus documented claim transitions; completeness of historical mergers/aliases remains unproven",
        },
    )
    universe = pd.read_parquet(
        PROJECT / "data/processed/universe_current.parquet"
    ).set_index("ticker")
    roster = []
    for j, (ticker, cik, role) in enumerate(
        zip(tickers, meta["ciks"], meta["issuer_split"], strict=True)
    ):
        seen = np.flatnonzero(np.isfinite(prices["close"][:, j]))
        assert str(universe.loc[ticker, "cik"]).zfill(10) == cik
        roster.append(
            {
                "ticker": ticker,
                "cik": cik,
                "role": role,
                "source_ticker": str(universe.loc[ticker, "source_ticker"]),
                "first_cached_quote": str(sessions[seen[0]]) if len(seen) else None,
                "last_cached_quote": str(sessions[seen[-1]]) if len(seen) else None,
                "quoted_sessions": len(seen),
                "split_events_checked": len(split_dates.get(ticker, [])),
                "historical_alias_completeness": "unproven; current-symbol/current-CIK conditioned",
                "currency_scope": "US USD vendor share lines; no foreign-currency conversion inferred",
            }
        )
    save(SOURCE / "security_roster.json", roster)
    save(
        SOURCE / "prices_admitted.json",
        {
            "at": utc(),
            "files": {name + ".npy": sha(SOURCE / (name + ".npy")) for name in arrays},
            "raw_sources": {
                str(p.relative_to(PROJECT)): sha(p)
                for p in (
                    raw_path,
                    market_path,
                    REPAIR / "manifest.json",
                    BASE / "broad/manifest.json",
                )
            },
            "stock_fields": meta["stock_fields"] + ["close_position_in_candle"],
            "context_fields": meta["context_fields"] + names,
            "R_stock_columns": 12,
            "R_context_columns": 8,
            "validators_excluded": VALIDATORS,
            "ETF_columns": ETFS,
            "reserved_2021_numeric_read": False,
            "old_sources_modified": False,
            "unit_scope": "current-vintage comparable capital-price proxy, not total return or complete historical claim accounting",
        },
    )
    print(
        {
            "price_admission": True,
            "stock_fields": stock.shape[-1],
            "context_fields": context.shape[-1],
            "unsafe_transitions": int(unsafe.sum()),
        },
        flush=True,
    )


def fact_admission():
    meta = read(BASE / "broad/manifest.json")
    sessions = np.asarray(meta["sessions"])
    days = sessions.astype("datetime64[D]")
    n, k = len(meta["ciks"]), 12
    facts = np.full((len(days), n, k), np.nan, np.float32)
    pub = np.full_like(facts, 9999, dtype=np.uint16)
    period = np.full_like(pub, 9999)
    evidence = np.full_like(pub, -1, dtype=np.int32)
    for name, target in (
        ("facts", facts),
        ("facts_publication_age", pub),
        ("facts_period_age", period),
        ("facts_evidence_index", evidence),
    ):
        target[..., :8] = np.load(BASE / "broad" / (name + ".npy"), mmap_mode="r")
    records = read(BASE / "broad/fact_evidence.json")
    by_key = defaultdict(list)
    for event in read(SOURCE / "extra_fact_events.json")["events"]:
        for field, value in event["values"].items():
            by_key[(event["cik"], field)].append(
                {
                    "value": value,
                    "period_end": event["periods"][field],
                    "available_session": event["available_session"],
                    "filed_at": event["filed_at"],
                    "stale_days": 150 if field == EXTRA[3] else event["stale_days"],
                    "accession": event["accession"],
                    "evidence": event["evidence"][field],
                }
            )
    for asset, cik in enumerate(meta["ciks"]):
        for col, field in enumerate(EXTRA, 8):
            by_date = defaultdict(list)
            for record in by_key.get((cik, field), []):
                by_date[record["available_session"]].append(record)
            ordered = []
            for date, items in sorted(by_date.items()):
                item = dict(items[-1])
                if len({x["value"] for x in items}) != 1:
                    item["value"] = float("nan")
                    item["conflict"] = True
                ordered.append(item)
            for j, record in enumerate(ordered):
                first = int(np.searchsorted(sessions, record["available_session"]))
                stop = (
                    int(np.searchsorted(sessions, ordered[j + 1]["available_session"]))
                    if j + 1 < len(ordered)
                    else len(days)
                )
                if first >= stop:
                    continue
                date_range = days[first:stop]
                age = (date_range - np.datetime64(record["filed_at"])).astype(int)
                fage = (date_range - np.datetime64(record["period_end"])).astype(int)
                known = age >= 0
                if record["period_end"] < "2022-01-01":
                    known &= date_range < np.datetime64("2021-01-01")
                valid = (
                    known & (age <= record["stale_days"]) & np.isfinite(record["value"])
                )
                pointer = len(records)
                records.append({**record, "cik": cik, "field": field})
                ids = np.arange(first, stop)
                facts[ids[valid], asset, col] = record["value"]
                pub[ids[known], asset, col] = np.clip(age[known], 0, 9999)
                period[ids[known], asset, col] = np.clip(fage[known], 0, 9999)
                evidence[ids[known], asset, col] = pointer
    memory = np.full((len(days), n, 4), -1, np.int16)
    for asset in range(n):
        # Every memory index is a prior available filing state in this same
        # non-reserved segment. Duplicated classes share source events/roles.
        last = []
        for ids in segments(sessions):
            last.clear()
            previous = np.full(k, -1)
            for t in ids:
                current = evidence[t, asset]
                if ((current >= 0) & (current != previous)).any():
                    last.append(int(t))
                    last = last[-4:]
                if last:
                    memory[t, asset, -len(last) :] = last
                previous = current
    for name, values in (
        ("facts", facts),
        ("facts_publication_age", pub),
        ("facts_period_age", period),
        ("facts_evidence_index", evidence),
        ("filing_memory", memory),
    ):
        np.save(SOURCE / (name + ".npy"), values)
    save(SOURCE / "fact_evidence.json", records)
    return meta["fact_fields"] + list(EXTRA)


def finish():
    assert not (SOURCE / "manifest.json").exists()
    if not (SOURCE / "prices_admitted.json").exists():
        price_admission()
    if not (SOURCE / "extra_fact_events.json").exists():
        materialize()
    fact_fields = fact_admission()
    base, admitted = (
        read(BASE / "broad/manifest.json"),
        read(SOURCE / "prices_admitted.json"),
    )
    files = {
        p.name: {"sha256": sha(p), "shape": list(np.load(p, mmap_mode="r").shape)}
        for p in sorted(SOURCE.glob("*.npy"))
    }
    save(
        SOURCE / "manifest.json",
        {
            "created_at": utc(),
            "sessions": base["sessions"],
            "tickers": base["tickers"],
            "ciks": base["ciks"],
            "issuer_split": base["issuer_split"],
            "stock_fields": admitted["stock_fields"],
            "context_fields": admitted["context_fields"],
            "fact_fields": fact_fields,
            "R_dimensions": [12, 8, 8],
            "X_dimensions": [
                len(admitted["stock_fields"]),
                len(admitted["context_fields"]),
                len(fact_fields),
            ],
            "R_filing_memory": 0,
            "X_filing_memory": 4,
            "files": files,
            "metadata_files": {
                p.name: sha(p)
                for p in sorted(SOURCE.glob("*.json"))
                if p.name != "manifest.json"
            },
            "source_use": read(CONFIG)["source_scope"],
            "issue_clock": "18:00 America/New_York after current session close; modern-vintage availability assumption",
            "numeric_2021_read": False,
            "old_sources_or_checkpoints_modified": False,
            "excluded_families": {
                "macro_OFR_government_rates": "release vintages/usage not qualified for primary panel",
                "FOMC_surprise": "not needed for daily closure; contemporaneous first-release availability remains unverified",
                "oil_futures_dollar_index": "contract/roll and quote-unit conventions unqualified",
                "XLK_XLF_XLE": "reserved financial validators",
                "news_13F_GEX_DIX": "no admitted point-in-time stream; no late broad acquisition",
                "cross_sectional_ranks": "not introduced before a fixed peer-pool diagnostic; avoid request-batch dependence",
                "legacy_EPS_partial_debt": "signed-growth/denominator and incomplete-debt defects; not reused",
            },
        },
    )
    save(
        RUN / "source_receipt.json",
        {
            "source_manifest_sha256": sha(SOURCE / "manifest.json"),
            "X_dimensions": read(SOURCE / "manifest.json")["X_dimensions"],
            "new_raw_downloads": 0,
            "numeric_2021_read": False,
        },
    )
    print(
        {
            "source_complete": True,
            "X_dimensions": read(SOURCE / "manifest.json")["X_dimensions"],
        },
        flush=True,
    )


if __name__ == "__main__":
    finish()
