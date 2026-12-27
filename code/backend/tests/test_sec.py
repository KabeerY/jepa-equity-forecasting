from datetime import date

from worldline_api.sources.sec import _fact_rows


def test_sec_facts_respect_filing_availability() -> None:
    payload = {
        "facts": {
            "us-gaap": {
                "Assets": {
                    "label": "Assets",
                    "description": "Total assets",
                    "units": {
                        "USD": [
                            {
                                "val": 10,
                                "end": "2025-12-31",
                                "filed": "2026-02-01",
                                "form": "10-K",
                                "accn": "early",
                            },
                            {
                                "val": 11,
                                "end": "2025-12-31",
                                "filed": "2026-09-01",
                                "form": "10-K/A",
                                "accn": "future-amendment",
                            },
                        ]
                    },
                }
            }
        }
    }

    rows = _fact_rows(
        payload,
        ticker="TEST",
        cik="0000000001",
        retrieved_at="2026-08-28T00:00:00+00:00",
        as_of=date(2026, 8, 28),
    )

    assert [row["accession"] for row in rows] == ["early"]
