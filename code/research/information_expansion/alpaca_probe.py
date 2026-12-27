"""Bounded free historical market-data GETs; no trading or subscription endpoints."""

from __future__ import annotations

import os
import time

import pandas as pd
import requests
from dotenv import dotenv_values

from .common import PROJECT, RUN, save, sha

URL = "https://data.alpaca.markets/v2/stocks/bars"
SYMBOLS = (
    "WFC",
    "AAPL",
    "NOV",
    "GHC",
    "PCP",
    "DTV",
    "MEG",
    "FB",
    "META",
    "SPY",
    "TLT",
    "HYG",
    "LQD",
)
WINDOWS = (
    ("2016-01-04", "2016-02-02"),
    ("2018-01-02", "2018-03-27"),
    ("2022-06-01", "2022-06-30"),
    ("2026-01-02", "2026-01-30"),
)


def credentials():
    env = {
        **os.environ,
        **{k: v for k, v in dotenv_values(PROJECT / ".env").items() if v},
    }
    return env.get("APCA_API_KEY_ID"), env.get("APCA_API_SECRET_KEY")


def main():
    key, secret = credentials()
    if not key or not secret:
        save(
            "provider_probe.json",
            {"credentials_present": False, "authenticated_coverage_probe_run": False},
        )
        return
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    receipts = []
    rows = []
    request_count = 0
    for feed in ("sip", "iex"):
        for start, end in WINDOWS:
            assert (
                start[:4] != "2021"
                and end[:4] != "2021"
                and not (start < "2021-01-01" <= end)
            )
            params = {
                "symbols": ",".join(SYMBOLS),
                "timeframe": "1Day",
                "start": start,
                "end": end,
                "feed": feed,
                "adjustment": "raw",
                "asof": "-",
                "limit": 10000,
                "sort": "asc",
            }
            response = requests.get(URL, headers=headers, params=params, timeout=20)
            request_count += 1
            receipt = {
                "feed": feed,
                "start": start,
                "end": end,
                "http_status": response.status_code,
                "adjustment": "raw",
                "asof": "-",
                "method": "GET",
                "endpoint": URL,
            }
            if response.status_code == 200:
                path = RUN / f"sources/alpaca/{feed}_{start}_{end}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(response.content)
                # Parse numeric tokens as strings until their timestamps pass the reserve/date gate.
                data = response.json(parse_float=str, parse_int=str)
                counts = {s: 0 for s in SYMBOLS}
                for symbol, bars in data.get("bars", {}).items():
                    for b in bars:
                        day = (
                            pd.Timestamp(b["t"])
                            .tz_convert("America/New_York")
                            .strftime("%Y-%m-%d")
                        )
                        if not (start <= day <= end) or day[:4] == "2021":
                            continue
                        rows.append(
                            {
                                "ticker": symbol,
                                "date": day,
                                "feed": feed,
                                **{
                                    field: float(b[field])
                                    for field in ("o", "h", "l", "c", "v")
                                },
                            }
                        )
                        counts[symbol] = counts.get(symbol, 0) + 1
                receipt.update(
                    {
                        "rows_by_requested_symbol": counts,
                        "source_sha256": sha(path),
                        "next_page_unfetched": bool(data.get("next_page_token")),
                    }
                )
            receipts.append(receipt)
            print(
                {
                    "request": request_count,
                    "feed": feed,
                    "start": start,
                    "status": response.status_code,
                    "rows": sum(receipt.get("rows_by_requested_symbol", {}).values()),
                },
                flush=True,
            )
            if response.status_code in (401, 429):
                break
            if response.status_code == 403:
                break
            time.sleep(0.4)
        if receipts[-1]["http_status"] in (401, 429):
            break
    frame = pd.DataFrame(rows)
    if len(frame):
        frame.to_parquet(RUN / "alpaca_probe_bars.parquet", index=False)
    comparisons = []
    if len(frame):
        from worldline_models.company_response_v3_1.data import CompanyData

        legacy = CompanyData(
            PROJECT,
            PROJECT
            / "artifacts/research/company_response_v3_1_2026-11-13_v1/inputs_final",
        )
        for symbol in ("WFC", "AAPL", "NOV", "GHC", "SPY", "TLT", "HYG", "LQD"):
            if symbol in legacy.stocks.symbols:
                j = legacy.stocks.symbols.index(symbol)
                ref = pd.DataFrame(
                    {
                        "date": legacy.sessions,
                        "reference": legacy.stocks.prices[:, j, 3],
                    }
                )
            elif symbol in legacy.raw.panel.security_ids:
                j = legacy.raw.panel.security_ids.index(symbol)
                ref = pd.DataFrame(
                    {
                        "date": legacy.sessions,
                        "reference": legacy.raw.panel.prices[:, j, 3],
                    }
                )
            else:
                continue
            for feed, g in frame.loc[frame.ticker.eq(symbol)].groupby("feed"):
                paired = g.merge(ref, on="date")
                paired = paired.loc[paired.reference.gt(0)]
                if len(paired):
                    comparisons.append(
                        {
                            "ticker": symbol,
                            "feed": feed,
                            "overlap": len(paired),
                            "median_close_ratio": float(
                                (paired.c / paired.reference).median()
                            ),
                            "maximum_absolute_close_difference": float(
                                abs(paired.c - paired.reference).max()
                            ),
                        }
                    )
    save(
        "provider_probe.json",
        {
            "credentials_present": True,
            "paper_key_prefix": key.startswith("PK"),
            "authenticated_coverage_probe_run": True,
            "requests": request_count,
            "request_cap": 8,
            "receipts": receipts,
            "overlap_price_checks": comparisons,
            "billing_or_subscription_changes": 0,
            "trading_calls": 0,
            "requested_services": "historical bars available under free Basic; no upgrade or paid feed entitlement requested",
            "source_scope": "Coverage/units probe only; no automatic population, feed or price/action splice admission.",
            "symbol_identity_warning": "Literal symbols with mapping disabled are not proof of original issuer/claim identity; reused symbols may be unrelated.",
            "numeric_2021_read": False,
            "data_admission_changed": False,
            "documentation": [
                "https://docs.alpaca.markets/us/reference/stockbars",
                "https://docs.alpaca.markets/us/docs/about-market-data-api",
            ],
        },
    )


if __name__ == "__main__":
    main()
