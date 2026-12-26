"""Unnormalized nested C/R views on separate broad and historical domains."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from worldline_models.company_features_v3 import _loadings
from worldline_models.response_v2.windows import SessionClock

from .common import CONFIG, PROJECT, RUN, issuer_split, load, save, sha
from .facts import ALL_FIELDS

STOCK = (
    "capital_return_1",
    "capital_std_20",
    "quote_high_low_range",
    "capital_drawdown_60",
    "equity_loading_252",
    "duration_loading_252",
    "credit_loading_252",
    "residual_std_252",
    "log_relative_volume_20",
    "log_dollar_volume",
    "log_impact_20",
    "opening_gap",
)
CONTEXT = (
    "equity",
    "duration",
    "credit",
    "equity_std_20",
    "duration_std_20",
    "credit_std_20",
    "log_vix",
    "log_vix3m_over_vix",
)


def read_prices(path, end, *, tickers=None):
    columns = [
        "date",
        "ticker",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "dividends",
        "stock_splits",
    ]
    frame = pd.read_parquet(
        path,
        columns=columns,
        filters=[
            [
                ("date", ">=", pd.Timestamp("2010-01-01")),
                ("date", "<=", pd.Timestamp(min(end, "2020-12-31"))),
                *([("ticker", "in", list(tickers))] if tickers is not None else []),
            ],
            [
                ("date", ">=", pd.Timestamp("2022-01-01")),
                ("date", "<=", pd.Timestamp(end)),
                *([("ticker", "in", list(tickers))] if tickers is not None else []),
            ],
        ],
    )
    frame = frame.loc[frame.date.le(end)].copy()
    assert not frame.date.dt.year.eq(2021).any()
    return frame


def segments(sessions):
    clock = SessionClock()
    positions = clock.sessions.get_indexer(pd.to_datetime(sessions))
    assert (positions >= 0).all()
    return np.split(
        np.arange(len(sessions)), np.flatnonzero(np.diff(positions) != 1) + 1
    )


def rolling(values, width, operation, parts, *, minimum=None):
    out = np.full_like(values, np.nan, dtype=float)
    for ids in parts:
        r = pd.DataFrame(values[ids]).rolling(
            width, min_periods=width if minimum is None else minimum
        )
        out[ids] = (
            r.std(ddof=0) if operation == "std" else getattr(r, operation)()
        ).to_numpy()
    return out


def physical_view(
    price, factors, parts, volume_admitted, *, raw_splits=False, capital_returns=None
):
    close, op, high, low, volume, splits = [
        np.asarray(price[k], float)
        for k in ("close", "open", "high", "low", "volume", "splits")
    ]
    positive = np.isfinite(close) & (close > 0)
    r = np.full_like(close, np.nan)
    if capital_returns is not None:
        r[:] = capital_returns
    else:
        for ids in parts:
            good = positive[ids[1:]] & positive[ids[:-1]]
            r[ids[1:]] = np.where(good, close[ids[1:]] / close[ids[:-1]] - 1, np.nan)
    candle = (
        positive
        & np.isfinite(op)
        & np.isfinite(high)
        & np.isfinite(low)
        & (op > 0)
        & (low > 0)
        & (high >= np.maximum(op, close))
        & (low <= np.minimum(op, close))
    )
    ranges = np.where(candle, high / low - 1, np.nan)
    v = np.where(np.isfinite(volume) & (volume > 0), volume, np.nan)
    if raw_splits:
        for ids in parts:
            v[ids] /= np.cumprod(
                np.where(np.isfinite(splits[ids]), splits[ids], 1), axis=0
            )
    else:
        # Do not apply split factors again to the vendor's comparable history.
        flagged = (
            rolling(
                (np.isfinite(splits) & (splits != 1) & (splits != 0)).astype(float),
                20,
                "max",
                parts,
                minimum=1,
            )
            > 0
        )
        v[flagged] = np.nan
    relative = np.log(v / rolling(v, 20, "mean", parts))
    dvol = np.where(
        candle & (volume > 0) & volume_admitted[None], close * volume, np.nan
    )
    impact = np.log1p(rolling(abs(r) / dvol, 20, "mean", parts) * 1e9)
    gap = np.full_like(close, np.nan)
    for ids in parts:
        mult = splits[ids[1:]] if raw_splits else 1
        gap[ids[1:]] = np.where(
            candle[ids[1:]] & positive[ids[:-1]],
            op[ids[1:]] * mult / close[ids[:-1]] - 1,
            np.nan,
        )
    vol = rolling(r, 20, "std", parts)
    dd = np.full_like(r, np.nan)
    loadings = np.full((*r.shape, 4), np.nan)
    counts = np.zeros(r.shape, np.uint16)
    for ids in parts:
        valid = np.isfinite(r[ids]) & (r[ids] > -1)
        levels = np.r_[
            np.zeros((1, r.shape[1])),
            np.cumsum(np.log1p(np.where(valid, r[ids], 0)), axis=0),
        ]
        peak = pd.DataFrame(levels).rolling(61, min_periods=61).max().to_numpy()[1:]
        complete = (
            pd.DataFrame(valid).rolling(60, min_periods=60).sum().to_numpy() == 60
        )
        dd[ids] = np.where(complete, np.expm1(levels[1:] - peak), np.nan)
        loadings[ids], counts[ids] = _loadings(r[ids], factors[ids])
    stock = np.stack(
        [
            r,
            vol,
            ranges,
            dd,
            *[loadings[..., j] for j in range(4)],
            relative,
            np.log(dvol),
            impact,
            gap,
        ],
        axis=-1,
    )
    market = np.c_[factors, rolling(factors, 20, "std", parts)]
    return stock.astype(np.float32), market.astype(np.float32), r, counts, v


def fact_cube(sessions, ciks, events):
    dates = np.asarray(sessions, dtype="datetime64[D]")
    shape = (len(dates), len(ciks), len(ALL_FIELDS))
    values = np.full(shape, np.nan, np.float32)
    publication_age = np.full(shape, 9999, np.uint16)
    period_age = np.full(shape, 9999, np.uint16)
    evidence = np.full(shape, -1, np.int32)
    records = []
    by_key = {}
    for event in (*events["core"], *events["cashflow"]):
        filed = str(event.get("filed_at", event.get("filed")))[:10]
        period = str(event.get("period_end", event.get("period")))[:10]
        for field, value in event["values"].items():
            if field not in ALL_FIELDS:
                continue
            record = {
                "cik": event["cik"],
                "field": field,
                "value": value,
                "filed_at": filed,
                "period_end": period,
                "available_session": event["available_session"],
                "accession": event["accession"],
                "stale_days": event.get(
                    "stale_days", 150 if "_quarter_" in field else 460
                ),
                "evidence": event["evidence"].get(field),
            }
            key = (event["cik"], field, event["available_session"])
            by_key.setdefault(key, []).append(record)
    per_issuer = {}
    for (cik, field, _), rows in by_key.items():
        # File dates cannot order conflicting same-session accessions.
        record = rows[-1].copy()
        if len({v["value"] for v in rows}) > 1:
            record["value"] = np.nan
            record["conflict"] = True
        per_issuer.setdefault((cik, field), []).append(record)
    for j, cik in enumerate(ciks):
        for k, field in enumerate(ALL_FIELDS):
            rows = sorted(
                per_issuer.get((cik, field), []), key=lambda r: r["available_session"]
            )
            for i, row in enumerate(rows):
                start = np.searchsorted(dates, np.datetime64(row["available_session"]))
                stop = (
                    np.searchsorted(
                        dates, np.datetime64(rows[i + 1]["available_session"])
                    )
                    if i + 1 < len(rows)
                    else len(dates)
                )
                if stop <= start:
                    continue
                issued = dates[start:stop]
                filed = np.datetime64(row["filed_at"])
                period = np.datetime64(row["period_end"])
                age = (issued - filed).astype(int)
                fage = (issued - period).astype(int)
                known = age >= 0
                # No carried pre-reserve state supplies post-gap inputs.
                if row["period_end"] < "2022-01-01":
                    known &= issued < np.datetime64("2021-01-01")
                allowed = known & (age <= row["stale_days"]) & np.isfinite(row["value"])
                idx = np.arange(start, stop)[allowed]
                metadata_idx = np.arange(start, stop)[known]
                pointer = len(records)
                records.append(row)
                values[idx, j, k] = row["value"]
                publication_age[metadata_idx, j, k] = np.clip(age[known], 0, 9999)
                period_age[metadata_idx, j, k] = np.clip(fage[known], 0, 9999)
                evidence[metadata_idx, j, k] = pointer
    return values, publication_age, period_age, evidence, records


def add_vix(market, sessions, parts):
    raw = read_prices(
        PROJECT / "data/processed/prices/market_context.parquet",
        sessions[-1],
        tickers=("^VIX", "^VIX3M"),
    )
    private = (
        raw.loc[raw.ticker.isin(["^VIX", "^VIX3M"])]
        .pivot(index="date", columns="ticker", values="close")
        .reindex(pd.to_datetime(sessions))
    )
    output = np.full((len(sessions), 2), np.nan)
    audit = {}
    primary_path = RUN / "vix_primary_crosscheck.parquet"
    if primary_path.exists():
        primary = (
            pd.read_parquet(primary_path)
            .pivot(index="date", columns="ticker", values="close")
            .reindex(pd.to_datetime(sessions))
        )
        good = {}
        for name in ("^VIX", "^VIX3M"):
            a = private[name].to_numpy()
            b = primary[name].to_numpy()
            match = (
                np.isfinite(a)
                & np.isfinite(b)
                & (a > 0)
                & (abs(a - b) <= np.maximum(0.05, 0.01 * b))
            )
            good[name] = np.where(match, a, np.nan)
            audit[name] = {
                "matched_rows": int(match.sum()),
                "overlap_rows": int((np.isfinite(a) & np.isfinite(b)).sum()),
                "mismatch_rows": int((np.isfinite(a) & np.isfinite(b) & ~match).sum()),
            }
        output[:, 0] = np.log(good["^VIX"])
        output[:, 1] = np.log(good["^VIX3M"] / good["^VIX"])
    return np.c_[market, output].astype(np.float32), audit


def save_view(
    name,
    sessions,
    tickers,
    ciks,
    split,
    stock,
    context,
    risk_counts,
    volume,
    facts,
    prices,
    *,
    capital_domain,
):
    path = RUN / name
    path.mkdir(exist_ok=True)
    arrays = {
        "stock": stock,
        "context": context,
        "loading_counts": risk_counts,
        "comparable_volume": volume.astype(np.float32),
        "facts": facts[0],
        "facts_publication_age": facts[1],
        "facts_period_age": facts[2],
        "facts_evidence_index": facts[3],
        "close": prices["close"].astype(np.float64),
    }
    for key, value in arrays.items():
        np.save(path / f"{key}.npy", value, allow_pickle=False)
    save(
        f"{name}/manifest.json",
        {
            "population": name,
            "capital_domain": capital_domain,
            "sessions": sessions,
            "tickers": tickers,
            "ciks": ciks,
            "issuer_split": split,
            "stock_fields": STOCK,
            "context_fields": CONTEXT,
            "fact_fields": ALL_FIELDS,
            "core_stock_columns": 8,
            "core_context_columns": 6,
            "core_fact_columns": 4,
            "source_lag_sessions": 1,
            "observed_policy": "finite physical values; explicit masks produced by loader; missing fills only after fit-only normalization",
            "files": {
                f"{k}.npy": {"shape": list(v.shape), "sha256": sha(path / f"{k}.npy")}
                for k, v in arrays.items()
            },
        },
    )
    save(f"{name}/fact_evidence.json", facts[4])


def build_broad():
    config = json.loads(CONFIG.read_text())
    clock = SessionClock()
    universe = pd.read_parquet(
        PROJECT / "data/processed/universe_current.parquet"
    ).sort_values("ticker")
    ciks = (
        universe.cik.astype(str)
        .str.replace(r"\D", "", regex=True)
        .str.zfill(10)
        .tolist()
    )
    tickers = universe.ticker.tolist()
    original = load("original_cohort.json")
    protected = set(original["ciks"])
    split = [issuer_split(cik, protected) for cik in ciks]
    assert (
        not set(c for c, s in zip(ciks, split, strict=True) if s == "fit") & protected
    )
    sessions = [
        s
        for s in clock.span("2010-01-01", config["completed_source_end"])
        if s[:4] != "2021"
    ]
    parts = segments(sessions)
    raw = read_prices(
        PROJECT / "data/processed/prices/sp500_stocks.parquet", sessions[-1]
    )

    def pivot(field):
        return (
            raw.pivot(index="date", columns="ticker", values=field)
            .reindex(index=pd.to_datetime(sessions), columns=tickers)
            .to_numpy(float)
        )

    prices = {k: pivot(k) for k in ("open", "high", "low", "close", "volume")}
    prices["splits"] = pivot("stock_splits")
    prices["splits"] = np.where(
        np.isfinite(prices["splits"]) & (prices["splits"] > 0), prices["splits"], 1
    )
    market = read_prices(
        PROJECT / "data/processed/prices/market_context.parquet",
        sessions[-1],
        tickers=("SPY", "TLT", "HYG", "LQD"),
    )
    p = (
        market.loc[market.ticker.isin(["SPY", "TLT", "HYG", "LQD"])]
        .pivot(index="date", columns="ticker", values="close")
        .reindex(pd.to_datetime(sessions))
    )
    f = np.full((len(sessions), 3), np.nan)
    for ids in parts:
        rr = p.iloc[ids].pct_change(fill_method=None)
        f[ids] = np.c_[rr.SPY, rr.TLT, rr.HYG - rr.LQD]
    unit = load("dollar_volume_units.json")
    admitted = {v["ticker"] for v in unit["securities"] if v["private_proxy_admitted"]}
    stock, context, returns, counts, vol = physical_view(
        prices, f, parts, np.asarray([t in admitted for t in tickers])
    )
    context, vix = add_vix(context, sessions, parts)
    facts = fact_cube(sessions, ciks, load("fact_events.json"))
    save_view(
        "broad",
        sessions,
        tickers,
        ciks,
        split,
        stock,
        context,
        counts,
        vol,
        facts,
        prices,
        capital_domain="current-vintage vendor split-comparable capital-return proxy; current-constituent conditioned; full historical claims/exits unqualified",
    )
    save(
        "broad_source_admission.json",
        {
            "original_securities": len(tickers),
            "original_issuers": len(set(ciks)),
            "protected_securities": split.count("protected_original_cohort"),
            "fit_issuers": len(
                {c for c, s in zip(ciks, split, strict=True) if s == "fit"}
            ),
            "dollar_volume_admitted_names": sum(t in admitted for t in tickers),
            "vix_crosscheck": vix,
            "numeric_reserved_2021_read": False,
            "old_normalizers_or_weights_used": False,
            "unresolved_security_claims": "All broad histories remain vendor proxy paths; IPO/renames/actions/vanished names are not a point-in-time security master.",
            "use_scope": config["source_use"],
        },
    )
    print(
        {
            "broad_view_complete": True,
            "sessions": len(sessions),
            "securities": len(tickers),
        },
        flush=True,
    )


def main():
    from worldline_models.company_response_v3_1.data import CompanyData

    legacy = PROJECT / "artifacts/research/company_response_v3_1_2026-11-13_v1"
    data = CompanyData(PROJECT, legacy / "inputs_final")
    ciks = [i.split(":")[-1].zfill(10) for i in data.issuer_ids]
    save(
        "original_cohort.json",
        {
            "ciks": ciks,
            "tickers": data.stocks.symbols,
            "security_ids": data.asset_ids,
            "original_data_hash": data.version_hash,
        },
    )
    prices = {
        k: data.stocks.prices[..., i]
        for k, i in (("open", 0), ("high", 1), ("low", 2), ("close", 3), ("volume", 4))
    }
    prices["splits"] = data.stocks.splits
    parts = segments(data.sessions)
    stock, context, returns, counts, vol = physical_view(
        prices,
        data.raw.raw_factors,
        parts,
        np.ones(len(ciks), bool),
        raw_splits=True,
        capital_returns=data.raw.raw_returns,
    )
    context, vix = add_vix(context, data.sessions, parts)
    facts = fact_cube(data.sessions, ciks, load("fact_events.json"))
    split = ["fit" if b else "issuer_holdout" for b in data.fit_assets]
    save_view(
        "benchmark",
        list(data.sessions),
        list(data.stocks.symbols),
        ciks,
        split,
        stock,
        context,
        counts,
        vol,
        facts,
        prices,
        capital_domain="qualified original-position capital/action/exit conventions; labels remain frozen v3.1 endpoint/path masks",
    )
    save(
        "benchmark_source_admission.json",
        {
            "vix_crosscheck": vix,
            "original_data_hash": data.version_hash,
            "no_old_arrays_modified": True,
        },
    )
    build_broad()


if __name__ == "__main__":
    main()
