"""Dated roster evidence and cache aliases, kept outside prediction features."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def apply_identity_evidence(
    roster: list[dict],
    project: Path,
    formation: str,
    cache_issuers: dict[str, str],
    *,
    include_cache_aliases: bool = True,
) -> dict:
    """Enrich audit rows only; an alias never grants training eligibility."""
    path = project / "config/modeling/response_v2/identity_evidence.json"
    evidence = json.loads(path.read_text())
    raw = project / evidence["source_directory"]
    manifest = json.loads((raw / "retrieval_manifest.json").read_text())
    sources = {record["file"]: record for record in manifest}
    proofs = [
        proof
        for proof in evidence["records"]
        if include_cache_aliases or proof["kind"] != "cache_alias"
    ]
    used_sources = {proof["document"] for proof in proofs} | {
        proof["filing_index"] for proof in proofs if "filing_index" in proof
    }
    for name in used_sources:
        expected = evidence["sources"][name]
        actual = hashlib.sha256((raw / name).read_bytes()).hexdigest()
        if actual != expected or actual != sources[name]["sha256"]:
            raise ValueError("Identity source hash mismatch")
    rows = {row["security_id"]: row for row in roster}
    seen = set()
    for proof in proofs:
        security = proof["security_id"]
        if security in seen or security not in rows:
            raise ValueError("Duplicate or unknown identity evidence security")
        seen.add(security)
        if proof["document"] not in evidence["sources"]:
            raise ValueError("Unpinned identity document")
        row = rows[security]
        record = dict(proof)
        record["source"] = sources[proof["document"]]
        if proof["kind"] == "foreign_domicile":
            index_name = proof["filing_index"]
            if index_name not in evidence["sources"]:
                raise ValueError("Unpinned identity filing index")
            match = re.search(
                r'Accepted</div>\s*<div class="info">([^<]+)</div>',
                (raw / index_name).read_text(),
            )
            if match is None:
                raise ValueError("Identity filing availability is missing")
            available = datetime.fromisoformat(match[1]).replace(
                tzinfo=ZoneInfo("America/New_York")
            )
            if available.date().isoformat() >= formation:
                raise ValueError("Formation exclusion uses postformation evidence")
            record["verified_filing_available_at"] = available.isoformat()
            record["filing_index_source"] = sources[index_name]
            row.update(
                status="excluded",
                reason="foreign_incorporation_" + proof["jurisdiction"].lower(),
                formation_evidence=record,
            )
        elif proof["kind"] == "cache_alias":
            ticker = proof["cache_ticker"]
            if int(cache_issuers.get(ticker, "0")) != int(proof["issuer_cik"]):
                raise ValueError("Cache alias issuer CIK mismatch")
            row.update(cache_lookup_ticker=ticker, cache_lookup_evidence=record)
        else:
            raise ValueError("Unknown identity evidence kind")
    return {
        "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_hashes": {name: evidence["sources"][name] for name in sorted(used_sources)},
        "records_applied": len(seen),
        "scope": evidence["scope"],
    }
