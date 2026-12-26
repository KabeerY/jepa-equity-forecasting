"""Query the original cohort directly and decode only historical SEC fact observations."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from worldline_models.company_response_v3.data import CompanyData
from worldline_models.company_response_v3.facts import TAGS
from worldline_models.company_response_v3.training import save_json


def section(blob, start):
    """Find an object/array boundary without decoding any financial numbers."""
    opening = blob[start]
    closing = ord("}") if opening == ord("{") else ord("]")
    depth = 0
    quoted = False
    escape = False
    for i in range(start, len(blob)):
        c = blob[i]
        if quoted:
            if escape:
                escape = False
            elif c == ord("\\"):
                escape = True
            elif c == ord('"'):
                quoted = False
            continue
        if c == ord('"'):
            quoted = True
        elif c == opening:
            depth += 1
        elif c == closing:
            depth -= 1
            if depth == 0:
                return blob[start : i + 1]
    raise ValueError("Unterminated SEC JSON section")


def prefix_rows(blob, cik, cutoff="2018-03-27"):
    rows = []
    namespace = re.search(rb'"us-gaap"\s*:\s*\{', blob)
    if namespace is None:
        return rows
    facts = section(blob, namespace.end() - 1)
    for tag in TAGS:
        found = re.search(rb'"' + tag.encode() + rb'"\s*:\s*\{', facts)
        if found is None:
            continue
        concept = section(facts, found.end() - 1)
        usd = re.search(rb'"USD"\s*:\s*\[', concept)
        if usd is None:
            continue
        observations = section(concept, usd.end() - 1)
        for match in re.finditer(rb"\{[^{}]*\}", observations):
            raw = match.group(0)
            filed = re.search(rb'"filed"\s*:\s*"([0-9-]+)"', raw)
            end = re.search(rb'"end"\s*:\s*"([0-9-]+)"', raw)
            if filed is None or end is None:
                continue
            publication = filed.group(1).decode("ascii")
            period = end.group(1).decode("ascii")
            if not ("2010-01-01" <= publication <= cutoff and period <= publication):
                continue
            # The predicate above precedes numeric JSON decoding. Late/reserved objects are skipped.
            item = json.loads(raw)
            if item.get("form") not in ("10-K", "10-Q", "10-K/A", "10-Q/A"):
                continue
            assert item["filed"][:4] != "2021" and item["end"][:4] != "2021"
            rows.append(
                {
                    "cik": cik,
                    "concept": tag,
                    "unit": "USD",
                    "value": float(item["val"]),
                    "accession": item["accn"],
                    "filed_at": item["filed"],
                    "period_start": item.get("start"),
                    "period_end": item["end"],
                    "fiscal_year": item.get("fy"),
                    "fiscal_period": item.get("fp"),
                    "form": item["form"],
                }
            )
    return rows


def main():
    project = Path(__file__).resolve().parents[2]
    old = project / "artifacts/research/company_response_v3_2026-11-13_v1"
    data = CompanyData(project, old / "inputs_final")
    out = (
        project
        / "data/raw/fundamentals/company_response_v3_original_cohort_sec/2026-11-13"
    )
    out.mkdir(parents=True, exist_ok=True)
    observations, records = [], []
    for symbol, issuer in zip(data.stocks.symbols, data.issuer_ids, strict=True):
        cik = issuer.split(":")[-1]
        path = out / f"CIK{cik}.json.gz"
        meta = path.with_suffix(".source.json")
        if path.exists() and meta.exists():
            body = gzip.decompress(path.read_bytes())
            record = json.loads(meta.read_text())
            assert hashlib.sha256(body).hexdigest() == record["response_sha256"]
        else:
            url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "WORLDLINE academic historical data qualification",
                    "Accept": "application/json",
                    "Accept-Encoding": "identity",
                },
            )
            requested = datetime.now(timezone.utc).isoformat()
            try:
                with urllib.request.urlopen(request, timeout=20) as response:
                    body = response.read()
                    status = response.status
            except urllib.error.HTTPError as error:
                body = error.read()
                status = error.code
            record = {
                "symbol": symbol,
                "issuer_id": issuer,
                "url": url,
                "http_status": status,
                "downloaded_utc": requested,
                "response_sha256": hashlib.sha256(body).hexdigest(),
                "response_bytes": len(body),
                "qualification_policy": "original 2013 roster queried independently of current membership",
            }
            path.write_bytes(gzip.compress(body, mtime=0))
            save_json(meta, record)
            time.sleep(1)
        if record["http_status"] in (403, 429):
            raise RuntimeError(
                "SEC denied or rate-limited access; route stopped without bypass"
            )
        extracted = prefix_rows(body, cik) if record["http_status"] == 200 else []
        observations.extend(extracted)
        records.append(
            record
            | {
                "retained_prefix_rows": len(extracted),
                "raw_gzip_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        print(
            json.dumps(
                {
                    "symbol": symbol,
                    "status": record["http_status"],
                    "prefix_rows": len(extracted),
                }
            ),
            flush=True,
        )
    frame = pd.DataFrame(observations)
    for name in ("filed_at", "period_start", "period_end"):
        frame[name] = pd.to_datetime(frame[name])
    destination = (
        project
        / "data/processed/fundamentals/company_response_v3_original_cohort_sec_prefix_2010_2018.parquet"
    )
    frame.to_parquet(destination, index=False)
    receipt = {
        "sources": records,
        "rows": len(frame),
        "issuers_with_prefix": frame.cik.nunique(),
        "cohort_issuers": len(data.asset_ids),
        "parquet": str(destination.relative_to(project)),
        "parquet_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "cutoff": "2018-03-27",
        "reserved_2021_numerics_decoded": False,
        "numeric_predicate": "filed 2010-01-01 through 2018-03-27 and period_end <= filed; filter raw observation bytes before JSON decoding",
        "clock_limit": "current SEC vintage with assumed filed-date plus exchange-session availability; not historical acceptance archive",
        "previous_run_modified": False,
    }
    save_json(destination.with_suffix(".manifest.json"), receipt)
    print(
        json.dumps(
            {
                "rows": len(frame),
                "issuers": frame.cik.nunique(),
                "destination": str(destination),
            }
        )
    )


if __name__ == "__main__":
    main()
