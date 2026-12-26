"""Archive original preformation annual filings; no price inputs or eligibility shortcuts."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup
from worldline_api.settings import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quarterly", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    config = json.loads(
        (
            project / "config/modeling/response_v2/formation_sources_2013.json"
        ).read_text()
    )
    raw = project / "data/raw/response_v2/formation_2013"
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = raw / "retrieval_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    recorded = {row["file"]: row for row in manifest}
    agent = Settings().sec_user_agent
    if not agent or "@" not in agent:
        raise ValueError("Configure the project's SEC user agent")

    def acquire(url: str, name: str) -> bytes:
        path = raw / name
        if name in recorded:
            body = path.read_bytes()
            if hashlib.sha256(body).hexdigest() != recorded[name]["sha256"]:
                raise ValueError("Archived formation document was changed")
            if recorded[name]["url"] != url:
                raise ValueError("Archived formation document URL was changed")
            return body
        if path.exists():
            raise ValueError("Unmanifested source exists")
        request = urllib.request.Request(url, headers={"User-Agent": agent})
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read()
        path.write_bytes(body)
        from datetime import datetime, timezone

        record = {
            "url": url,
            "file": name,
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
        }
        manifest.append(record)
        recorded[name] = record
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        time.sleep(0.3)
        return body

    filings = []
    for year, quarter in config["quarter_indices"]:
        body = acquire(
            f"https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{quarter}/master.gz",
            f"master_{year}_QTR{quarter}.gz",
        )
        text = gzip.decompress(body).decode("latin-1")
        for line in text.splitlines():
            fields = line.split("|")
            if len(fields) == 5 and fields[0].isdigit():
                cik, company, kind, date, filename = fields
                if kind in ("10-K", "10-Q") and date < config["formation_session"]:
                    filings.append(
                        dict(
                            cik=int(cik),
                            company=company,
                            kind=kind,
                            date=date,
                            filename=filename,
                        )
                    )
    results = []
    result_path = raw / (
        "filing_lookup_results_quarterly.json"
        if args.quarterly
        else "filing_lookup_results.json"
    )
    for hint in config["records"]:
        choices = [row for row in filings if row["cik"] == int(hint["issuer_cik_hint"])]
        annual = [
            row
            for row in choices
            if row["kind"] == ("10-Q" if args.quarterly else "10-K")
        ]
        choices = annual or choices
        if not choices:
            results.append({**hint, "status": "no_preformation_filing_found"})
            continue
        filing = max(choices, key=lambda row: row["date"])
        accession = Path(filing["filename"]).stem
        base = f"https://www.sec.gov/Archives/edgar/data/{filing['cik']}/{accession.replace('-', '')}/"
        prefix = hint["security_id"].replace(":", "_")
        index_name = f"{prefix}_{accession}_index.htm"
        index = acquire(base + accession + "-index.htm", index_name)
        soup = BeautifulSoup(index, "html.parser")
        primary = None
        for tr in soup.select("table.tableFile tr"):
            cells = tr.find_all("td")
            if len(cells) >= 4 and cells[3].get_text(strip=True) == filing["kind"]:
                link = cells[2].find("a")
                if link:
                    primary = urllib.parse.urljoin(base, link["href"])
                    break
        if primary is None:
            raise ValueError(
                f"Primary filing missing for {hint['formation_ticker_hint']}"
            )
        document_name = f"{prefix}_{accession}_primary.htm"
        document = acquire(primary, document_name)
        parsed = BeautifulSoup(document, "html.parser")
        for node in parsed(["script", "style"]):
            node.decompose()
        text = " ".join(parsed.get_text(" ", strip=True).split())
        results.append(
            {
                **hint,
                "filing": filing,
                "index_source": recorded[index_name],
                "document_source": recorded[document_name],
                "cover_for_formation_review": text[:10000],
                "status": "archived_pending_fact_adjudication",
            }
        )
        result_path.write_text(json.dumps(results, indent=2) + "\n")
        print(
            hint["formation_ticker_hint"], filing["date"], filing["company"], flush=True
        )
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"lookups": len(results), "source_files": len(manifest)}))


if __name__ == "__main__":
    main()
