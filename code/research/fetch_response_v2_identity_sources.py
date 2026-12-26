"""Archive a bounded set of public identity sources; never collect market prices."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from worldline_api.settings import Settings


SOURCES = {
    "bny_ticker_announcement.html": "https://www.bny.com/corporate/global/en/about-us/newsroom/press-release/bny-announces-planned-change-of-stock-ticker-symbol-to-bny-130465.html",
    "globe_name_change.html": "https://investors.globelifeinsurance.com/news-releases/2019/august/torchmark-corporation-has-officially-been-renamed-globe-life-inc?accessibility=true",
    "cbi_2013_8k.html": "https://www.sec.gov/Archives/edgar/data/1027884/000119312513065377/d487339d8k.htm",
    "cbi_2013_8k_index.html": "https://www.sec.gov/Archives/edgar/data/1027884/000119312513065377/0001193125-13-065377-index.htm",
    "suncor_2012_40f.html": "https://www.sec.gov/Archives/edgar/data/311337/000104746913002093/a2213261z40-f.htm",
    "suncor_2012_40f_index.html": "https://www.sec.gov/Archives/edgar/data/311337/000104746913002093/0001047469-13-002093-index.htm",
}


def main() -> None:
    project = Path(__file__).resolve().parents[2]
    raw = project / "data/raw/response_v2/identity_sources"
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = raw / "retrieval_manifest.json"
    records = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    archived = {row["file"]: row for row in records}
    for name, record in archived.items():
        if hashlib.sha256((raw / name).read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("Identity source differs from its archived hash")
    contact = Settings().sec_user_agent
    if not contact or "@" not in contact or "contact@example.com" in contact:
        raise ValueError("Configure SEC_USER_AGENT before collecting SEC documents")
    fetched = 0
    for name, url in SOURCES.items():
        if name in archived:
            if archived[name]["url"] != url:
                raise ValueError("Source URL differs from its existing manifest")
            continue
        path = raw / name
        if path.exists():
            raise ValueError("Unmanifested source exists; inspect before overwriting")
        agent = contact if "www.sec.gov/" in url else "WorldlineResearch/response-v2"
        request = urllib.request.Request(url, headers={"User-Agent": agent})
        with urllib.request.urlopen(request, timeout=20) as response:
            body = response.read()
        path.write_bytes(body)
        records.append(
            {
                "file": name,
                "url": url,
                "sha256": hashlib.sha256(body).hexdigest(),
                "bytes": len(body),
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        manifest_path.write_text(json.dumps(records, indent=2) + "\n")
        fetched += 1
        time.sleep(0.3)
    print(json.dumps({"verified_sources": len(records), "newly_archived": fetched}))


if __name__ == "__main__":
    main()
