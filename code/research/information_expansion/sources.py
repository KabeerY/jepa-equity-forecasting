"""Bounded public cross-checks and credential availability; no account creation."""

from __future__ import annotations

import io
import os

import pandas as pd
import requests

from .common import PROJECT, RUN, save, sha


def run():
    keys = set(os.environ)
    env = PROJECT / ".env"
    if env.exists():
        keys.update(
            line.split("=", 1)[0].strip()
            for line in env.read_text().splitlines()
            if "=" in line and not line.lstrip().startswith("#")
        )
    alpaca = bool({"APCA_API_KEY_ID", "ALPACA_API_KEY", "APCA_API_KEY"} & keys)
    save(
        "provider_probe.json",
        {
            "alpaca_credentials_present": alpaca,
            "authenticated_coverage_probe_run": False,
            "reason": "No configured Alpaca key pair; no account creation, purchase or outreach."
            if not alpaca
            else "Configured credential names require explicit source/entitlement adapter before use.",
            "documentation": "https://docs.alpaca.markets/us/docs/about-market-data-api",
            "documented_history_start": 2016,
            "actual_delisted_symbol_coverage": "unverified",
            "continued_local_preparation": True,
        },
    )
    rows = []
    status = []
    for symbol in ("VIX", "VIX3M"):
        url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv"
        path = RUN / f"sources/{symbol}_History.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if not path.exists():
                response = requests.get(
                    url,
                    timeout=25,
                    headers={"User-Agent": "WORLDLINE private academic source check"},
                )
                response.raise_for_status()
                path.write_bytes(response.content)
            # All strings first: reserved and late numeric observations are never decoded.
            frame = pd.read_csv(io.BytesIO(path.read_bytes()), dtype=str)
            dates = pd.to_datetime(frame.iloc[:, 0], format="mixed", errors="coerce")
            keep = (
                dates.notna()
                & dates.between("2010-01-01", "2026-08-27")
                & dates.dt.year.ne(2021)
            )
            local = frame.loc[keep].copy()
            local["date"] = dates[keep].values
            close = (
                "CLOSE"
                if "CLOSE" in local
                else (
                    "Cboe S&P 500 3-Month Volatility Index"
                    if "Cboe S&P 500 3-Month Volatility Index" in local
                    else local.columns[-2]
                )
            )
            local["close"] = pd.to_numeric(local[close], errors="coerce")
            local["ticker"] = "^" + symbol
            rows.append(local[["date", "ticker", "close"]])
            status.append(
                {
                    "symbol": symbol,
                    "url": url,
                    "sha256": sha(path),
                    "retained_rows": len(local),
                    "numeric_2021_decoded": False,
                    "status": "downloaded_for_crosscheck",
                }
            )
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            pd.errors.ParserError,
        ) as error:
            status.append(
                {
                    "symbol": symbol,
                    "url": url,
                    "status": "unavailable",
                    "error_type": type(error).__name__,
                }
            )
    if rows:
        pd.concat(rows, ignore_index=True).to_parquet(
            RUN / "vix_primary_crosscheck.parquet", index=False
        )
    save(
        "source_checks.json",
        {
            "cboe": status,
            "use_scope": "Existing local private academic lane; cross-check does not grant redistribution/cloud rights.",
            "fred_alfred": "excluded; official terms prohibit ML development/training",
            "fred_terms": "https://fred.stlouisfed.org/legal/",
            "macro_vintages": "unqualified; no wholesale macro inclusion",
            "reserved_validator_lineages": ["XLK", "XLF", "XLE"],
        },
    )
    print(status, flush=True)


if __name__ == "__main__":
    run()
