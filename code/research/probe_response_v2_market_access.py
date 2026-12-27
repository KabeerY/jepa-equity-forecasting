"""A bounded read-only access probe; never qualifies data or trains a model.

Default is a reviewable plan and credential-presence check. --execute uses only an
already configured account. No account/subscription/order endpoints are called.
Provider prices stay in process memory; saved evidence contains counts and hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from dotenv import dotenv_values

PROBES = (
    ("WMT", "2018-01-02", "2018-03-27", "active-company raw overlap before WIKI ends"),
    ("USG", "2018-01-02", "2018-03-27", "old security overlap, not 2021 reused ETF"),
    (
        "USG",
        "2019-04-15",
        "2019-04-25",
        "old-company last quotes around verified cash exit",
    ),
    ("SPY", "2018-01-02", "2018-03-27", "market proxy"),
    ("TLT", "2018-01-02", "2018-03-27", "rates proxy"),
    ("HYG", "2018-01-02", "2018-03-27", "credit long proxy"),
    ("LQD", "2018-01-02", "2018-03-27", "credit short proxy"),
    (
        "DNOW",
        "2014-06-02",
        "2014-08-29",
        "NOV distributed claim; first two sessions missing locally",
    ),
    (
        "LMCK",
        "2014-07-24",
        "2014-10-17",
        "two Series C shares distributed per LMCA share",
    ),
    (
        "LBRDA",
        "2014-11-03",
        "2015-02-04",
        "LMCA Broadband child; effective-date reconciliation",
    ),
)


def run(project: Path, output: Path, *, provider: str, execute: bool = False) -> dict:
    env = {**dotenv_values(project / ".env"), **os.environ}
    key = env.get("EODHD_API_KEY") or env.get("EODHD_API_TOKEN")
    alpaca_key = env.get("APCA_API_KEY_ID") or env.get("ALPACA_API_KEY")
    alpaca_secret = env.get("APCA_API_SECRET_KEY") or env.get("ALPACA_API_SECRET")
    report = {
        "scope": "read-only provider-access probe; no training/data qualification/account creation/purchase",
        "provider": provider,
        "executed": False,
        "financial_training_enabled": False,
        "credentials_present": bool(key)
        if provider == "eodhd"
        else bool(alpaca_key and alpaca_secret),
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "probes": [dict(symbol=s, start=a, end=b, purpose=p) for s, a, b, p in PROBES],
        "cost_if_new_account": "EODHD full-history personal EOD advertised $19.99/month; actual coverage and terms must pass audit"
        if provider == "eodhd"
        else "Alpaca Basic advertised $0; only 2016+ history, so it cannot fill 2014 child gaps",
        "source_docs": [
            "https://eodhd.com/pricing",
            "https://eodhd.com/help/plans",
            "https://eodhd.com/help/methodology",
        ]
        if provider == "eodhd"
        else [
            "https://docs.alpaca.markets/us/docs/market-data-faq",
            "https://docs.alpaca.markets/us/reference/stockbarsingle-1",
        ],
        "raw_price_values_persisted": False,
        "reserved_2021_requested": False,
        "warning": "A token, ticker match or nonempty response does not establish original-security identity, raw basis, completeness or permitted use",
    }
    if not execute:
        report["status"] = "plan_only"
    elif not report["credentials_present"]:
        report["status"] = "missing_existing_account_credentials"
    else:
        report["executed"] = True
        report["responses"] = []
        for symbol, start, end, purpose in PROBES:
            item = {"symbol": symbol, "start": start, "end": end, "purpose": purpose}
            if provider == "alpaca" and start < "2016-01-01":
                item["status"] = "outside_advertised_2016_start"
                report["responses"].append(item)
                continue
            if provider == "alpaca":
                params = {
                    "feed": "sip",
                    "adjustment": "raw",
                    "timeframe": "1Day",
                    "start": start,
                    "end": end + "T23:59:59Z",
                    "asof": start,
                    "limit": 10000,
                }
                base = "https://data.alpaca.markets/v2/stocks/" + symbol + "/bars"
                headers = {
                    "APCA-API-KEY-ID": alpaca_key,
                    "APCA-API-SECRET-KEY": alpaca_secret,
                }
                secrets = (alpaca_key, alpaca_secret)
            else:
                params = {"api_token": key, "fmt": "json", "from": start, "to": end}
                base = "https://eodhd.com/api/eod/" + symbol + ".US"
                headers = {"User-Agent": "WORLDLINE local academic coverage probe"}
                secrets = (key,)
            url = base + "?" + urllib.parse.urlencode(params)
            public_params = {k: v for k, v in params.items() if k != "api_token"}
            item["request"] = {"endpoint": base, "parameters": public_params}
            try:
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=30) as response:
                    body = response.read()
                parsed = json.loads(body)
                rows = (
                    parsed.get("bars", [])
                    if provider == "alpaca" and isinstance(parsed, dict)
                    else parsed
                )
                if not isinstance(rows, list):
                    raise ValueError("Provider did not return a price list")
                dates = [
                    str(r["t" if provider == "alpaca" else "date"])[:10] for r in rows
                ]
                if any(day[:4] == "2021" for day in dates):
                    raise ValueError(
                        "Provider returned a reserved year outside the requested range"
                    )
                item.update(
                    status="candidate_response_not_qualified",
                    rows=len(rows),
                    first_date=min(dates) if dates else None,
                    last_date=max(dates) if dates else None,
                    response_sha256=hashlib.sha256(body).hexdigest(),
                    next_page=bool(parsed.get("next_page_token"))
                    if isinstance(parsed, dict)
                    else False,
                )
            except (urllib.error.URLError, ValueError, KeyError) as error:
                message = str(error)
                for value in secrets:
                    if value:
                        message = message.replace(value, "[REDACTED]")
                        message = message.replace(
                            urllib.parse.quote_plus(value), "[REDACTED]"
                        )
                item.update(status="access_or_coverage_failure", error=message)
            report["responses"].append(item)
        report["status"] = "bounded_access_probe_finished_not_data_qualification"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", choices=("alpaca", "eodhd"), required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    report = run(
        args.project.resolve(),
        args.output.resolve(),
        provider=args.provider,
        execute=args.execute,
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("probes", "responses")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
