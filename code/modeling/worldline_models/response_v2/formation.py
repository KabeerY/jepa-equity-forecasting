"""Freeze formation membership from every original claim, independently of prices."""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path

from .artifacts import write_json
from .cohort import enumerate_13f, select_verified
from .identity import apply_identity_evidence
from .schema import digest


def _read_source(root: Path, record: dict) -> str:
    path = root / record["file"]
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != record["sha256"]:
        raise ValueError("Formation evidence content hash mismatch")
    return body.decode("utf-8", errors="replace")


def _plain(value: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value)).split())


def freeze_formation(project: Path, output: Path) -> dict:
    config = json.loads(
        (project / "config/modeling/response_v2/formation_adjudication_2013.json").read_text()
    )
    raw = project / "data/raw/response_v2/formation_2013"
    original = project / "data/raw/response_v2/roster_0000950123-13-009777/form13fInfoTable.xml"
    if (
        hashlib.sha256(original.read_bytes()).hexdigest()
        != config["original_information_table_sha256"]
    ):
        raise ValueError("Original filing differs from the adjudicated source")
    accession = "0000950123-13-009777"
    roster = enumerate_13f(original, accession)
    expected = {row["security_id"] for row in roster}
    apply_identity_evidence(
        roster, project, config["formation_session"], {}, include_cache_aliases=False
    )
    by_id = {row["security_id"]: row for row in roster}
    facts = config["records"]
    remaining = {row["security_id"] for row in roster if row["status"] != "excluded"}
    if {row["security_id"] for row in facts} != remaining or len(facts) != len(remaining):
        raise ValueError("Formation facts omit or duplicate an original remaining claim")
    permitted_states = {
        "Delaware",
        "New York",
        "New Jersey",
        "Nevada",
        "Washington",
        "Virginia",
        "Oregon",
        "Ohio",
    }
    for fact in facts:
        if fact["decision"] != "eligible" or fact["incorporation_state"] not in permitted_states:
            raise ValueError(
                "Formation eligibility requires an explicitly supported domestic decision"
            )
        if fact["venue"] not in ("XNYS", "XNAS") or fact["currency"] != "USD":
            raise ValueError("Unsupported original-cohort venue/currency")
        texts = []
        for prefix in ("annual", "quarterly"):
            texts.append(_plain(_read_source(raw, fact[prefix + "_source"])))
            index = _read_source(raw, fact[prefix + "_index"])
            match = re.search(r'Accepted</div>\s*<div class="info">([^<]+)</div>', index)
            if match is None or match[1][:10] >= config["formation_session"]:
                raise ValueError(
                    "Formation filing is unavailable before the first complete session"
                )
            if (
                "/" + str(int(fact["issuer_id"].split(":")[1])) + "/"
                not in fact[prefix + "_source"]["url"]
            ):
                raise ValueError("Formation filing issuer ID differs from adjudication")
        if any(fact["incorporation_state"].lower() not in text[:10000].lower() for text in texts):
            raise ValueError("Domestic-incorporation fact missing from original cover")
        if not any(word in texts[0][:10000].lower() for word in ("common", "capital stock")):
            raise ValueError("Original equity class is unsupported")
        cover = texts[0][:10000].lower()
        if fact["venue"] == "XNAS" and "nasdaq" not in cover:
            raise ValueError("Nasdaq listing is unsupported by the original filing")
        if fact["venue"] == "XNYS" and not (
            "new york stock exchange" in cover or re.search(r"\bnyse\b", cover)
        ):
            raise ValueError("NYSE listing is unsupported by the original filing")
        row = by_id[fact["security_id"]]
        row.update(
            status="verified_eligible",
            reason="formation_domestic_operating_company_listed_common",
            issuer_id=fact["issuer_id"],
            formation_ticker=fact["formation_ticker"],
            venue=fact["venue"],
            currency=fact["currency"],
            formation_evidence=fact,
        )
        # No price/cache field is retained in the formation-decision record.
        row.pop("cache_lookup_ticker", None)
        row.pop("cache_lookup_evidence", None)
    supplemental = json.loads(
        (raw / "supplemental_formation_sources.json").read_text()
    ) + json.loads((raw / "meg_reclassification_sources.json").read_text())
    for record in supplemental:
        _read_source(raw, record)
    meg = _plain((raw / "MEG_reclassification.htm").read_text())
    if "584404107" not in meg or "VOTING COMMON STOCK" not in meg:
        raise ValueError("MEG reclassification does not support the original CUSIP")
    meg_index = (raw / "MEG_reclassification_index.htm").read_text()
    accepted = re.search(r'Accepted</div>\s*<div class="info">([^<]+)</div>', meg_index)
    if accepted is None or accepted[1][:10] >= config["formation_session"]:
        raise ValueError("MEG reclassification evidence arrived after formation")
    selected = select_verified(roster, accession, expected_security_ids=expected)
    payload = {
        "schema_version": "formation_v1",
        "accession": accession,
        "formation_session": config["formation_session"],
        "original_source_sha256": config["original_information_table_sha256"],
        "adjudication_config_sha256": hashlib.sha256(
            (project / "config/modeling/response_v2/formation_adjudication_2013.json").read_bytes()
        ).hexdigest(),
        "supplemental_source_evidence": supplemental,
        "supplemental_reviews": config["supplemental_reviews"],
        "claims": roster,
        "claims_accounted": len(roster),
        "formation_eligible": len(facts),
        "excluded": len(roster) - len(facts),
        "selection_rule": "ascending SHA256(accession + canonical formation security ID), cap 32",
        "selected_security_ids": [row["security_id"] for row in selected],
        "selected_issuer_ids": [row["issuer_id"] for row in selected],
        "heldout_issuer_ids": sorted(
            {
                row["issuer_id"]
                for row in selected
                if int(hashlib.sha256(row["issuer_id"].encode()).hexdigest(), 16) % 5 == 0
            }
        ),
        "financial_price_qualification": "not implied by formation membership",
        "previous_cache_coverage_known_but_not_used_in_selection": True,
    }
    payload["roster_hash"] = digest(payload)
    write_json(output, payload, immutable=True)
    return payload
