import hashlib
import json

import pytest

from worldline_models.response_v2.identity import apply_identity_evidence


def evidence_project(tmp_path, *, accepted="2013-03-01 17:47:04"):
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    contents = {
        "alias.html": "Dated issuer rename announcement",
        "foreign.html": "Preformation Canadian incorporation evidence",
        "index.html": f'Accepted</div><div class="info">{accepted}</div>',
    }
    manifest = []
    for name, body in contents.items():
        (raw / name).write_text(body)
        manifest.append(
            {
                "file": name,
                "url": "https://example.test/" + name,
                "sha256": hashlib.sha256(body.encode()).hexdigest(),
            }
        )
    (raw / "retrieval_manifest.json").write_text(json.dumps(manifest))
    config = tmp_path / "config/modeling/response_v2/identity_evidence.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "scope": "audit only",
                "source_directory": "raw",
                "sources": {row["file"]: row["sha256"] for row in manifest},
                "records": [
                    {
                        "security_id": "CUSIP:ORIGINAL1",
                        "kind": "cache_alias",
                        "document": "alias.html",
                        "issuer_cik": "0000320335",
                        "cache_ticker": "GL",
                    },
                    {
                        "security_id": "CUSIP:ORIGINAL2",
                        "kind": "foreign_domicile",
                        "document": "foreign.html",
                        "filing_index": "index.html",
                        "jurisdiction": "Canada",
                    },
                ],
            }
        )
    )
    return [
        {"security_id": "CUSIP:ORIGINAL1", "status": "pending", "issuer_name": "Original"},
        {"security_id": "CUSIP:ORIGINAL2", "status": "pending"},
    ]


def test_alias_preserves_original_population_and_does_not_qualify_prices(tmp_path):
    rows = evidence_project(tmp_path)
    before = {row["security_id"] for row in rows}
    apply_identity_evidence(rows, tmp_path, "2013-11-15", {"GL": "0000320335"})
    assert {row["security_id"] for row in rows} == before
    assert rows[0]["cache_lookup_ticker"] == "GL"
    assert rows[0]["issuer_name"] == "Original" and rows[0]["status"] == "pending"
    assert rows[1]["status"] == "excluded"
    assert rows[1]["formation_evidence"]["verified_filing_available_at"].startswith("2013-03-01")


@pytest.mark.parametrize("accepted", ["2013-11-15 00:00:00", "2019-08-09 10:00:00"])
def test_future_eligibility_evidence_cannot_change_formation_roster(tmp_path, accepted):
    rows = evidence_project(tmp_path, accepted=accepted)
    with pytest.raises(ValueError, match="postformation"):
        apply_identity_evidence(rows, tmp_path, "2013-11-15", {"GL": "0000320335"})


def test_ticker_reuse_with_different_issuer_is_rejected(tmp_path):
    rows = evidence_project(tmp_path)
    with pytest.raises(ValueError, match="issuer CIK"):
        apply_identity_evidence(rows, tmp_path, "2013-11-15", {"GL": "123456"})


def test_changed_raw_source_invalidates_identity_evidence(tmp_path):
    rows = evidence_project(tmp_path)
    (tmp_path / "raw/foreign.html").write_text("Changed source")
    with pytest.raises(ValueError, match="hash mismatch"):
        apply_identity_evidence(rows, tmp_path, "2013-11-15", {"GL": "0000320335"})
