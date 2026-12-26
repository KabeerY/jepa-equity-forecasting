"""Enumerate a public filing before outcomes; never silently replace dead names."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path


def enumerate_13f(path: Path, accession: str) -> list[dict]:
    root = ET.fromstring(path.read_bytes())
    groups: dict[tuple, dict] = {}
    for index, entry in enumerate(root.findall(".//{*}infoTable"), 1):

        def text(name: str, entry: ET.Element = entry) -> str:
            return entry.findtext("{*}" + name, default="").strip()

        cusip, title, option = text("cusip"), text("titleOfClass"), text("putCall")
        if len(cusip) != 9:
            raise ValueError(f"Malformed CUSIP on source row {index}")
        key = (cusip, title, option)
        row = groups.setdefault(
            key,
            {
                "security_id": "CUSIP:" + cusip,
                "cusip": cusip,
                "issuer_name": text("nameOfIssuer"),
                "class_title": title,
                "put_call": option,
                "accession": accession,
                "source_rows": [],
                "status": "pending_formation_identity_and_domestic_eligibility",
                "reason": (
                    "Original filing identifies the claim; "
                    "domicile, venue and ID lineage require evidence"
                ),
            },
        )
        row["source_rows"].append(index)
        if option:
            row.update(status="excluded", reason="option_row")
        elif "ADR" in title.upper():
            row.update(status="excluded", reason="depositary_receipt")
        elif any(word in title.upper() for word in ("PFD", "PREFERRED")):
            row.update(status="excluded", reason="preferred_share")
    return sorted(groups.values(), key=lambda row: (row["cusip"], row["class_title"]))


def select_verified(
    records: list[dict],
    accession: str,
    cap: int = 32,
    *,
    expected_security_ids: Iterable[str],
) -> list[dict]:
    """Adjudicate the complete original filing before any price-based reconstruction."""
    expected = set(expected_security_ids)
    actual = [row["security_id"] for row in records]
    if not expected or len(set(actual)) != len(actual) or set(actual) != expected:
        raise ValueError("formation_roster_incomplete_or_duplicated")
    if any(row["status"] not in ("verified_eligible", "excluded") for row in records):
        raise ValueError("formation_roster_has_unadjudicated_claims")
    if cap != 32:
        raise ValueError("original_cohort_cap_is_32")
    if any(row["status"] == "excluded" and not row.get("reason") for row in records):
        raise ValueError("Formation exclusion lacks a reason")
    eligible = [r for r in records if r["status"] == "verified_eligible"]
    if len({r["security_id"] for r in eligible}) != len(eligible):
        raise ValueError("Duplicate canonical security ID")
    if len(eligible) < 16:
        raise ValueError("cohort_below_16_verified_securities")
    for row in eligible:
        if not row.get("formation_evidence"):
            raise ValueError("Formation eligibility lacks a dated source")
    return sorted(
        eligible,
        key=lambda row: (
            hashlib.sha256((accession + row["security_id"]).encode()).hexdigest(),
            row["security_id"],
        ),
    )[:cap]
