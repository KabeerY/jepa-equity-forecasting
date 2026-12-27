"""Retrieve only the approved original SEC roster; preserve and verify existing bytes."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from worldline_api.settings import Settings


def main() -> None:
    project = Path(__file__).resolve().parents[2]
    destination = project / "data/raw/response_v2/roster_0000950123-13-009777"
    manifest_path = destination / "retrieval_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for record in manifest:
            path = destination / record["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(
                    "Existing SEC source differs from its retrieval manifest"
                )
        print(
            f"Verified {len(manifest)} original SEC source files; no network requests."
        )
        return
    contact = Settings().sec_user_agent
    if not contact or "@" not in contact or "contact@example.com" in contact:
        raise ValueError(
            "Configure the project's SEC_USER_AGENT contact before collection"
        )
    destination.mkdir(parents=True, exist_ok=True)
    base = "https://www.sec.gov/Archives/edgar/data/1067983/000095012313009777/"
    manifest = []
    for name in ("0000950123-13-009777-index.htm", "form13fInfoTable.xml"):
        path = destination / name
        if path.exists():
            raise ValueError(
                "Source exists without a manifest; inspect before replacing it"
            )
        request = urllib.request.Request(base + name, headers={"User-Agent": contact})
        with urllib.request.urlopen(request, timeout=20) as response:
            body = response.read()
        path.write_bytes(body)
        manifest.append(
            {
                "url": base + name,
                "file": name,
                "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        time.sleep(0.3)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Archived {len(manifest)} original SEC source files with hashes and retrieval times."
    )


if __name__ == "__main__":
    main()
