import json
from datetime import date

import pandas as pd

from worldline_api.settings import PROJECT_ROOT
from worldline_api.snapshot import _available_macro_frame
from worldline_api.sources.macro import (
    parse_dbnomics_h15,
    parse_federal_reserve_h15_csv,
    parse_ny_fed_effr,
    parse_ofr_fsi,
)

RETRIEVED_AT = "2026-08-29T00:00:00+00:00"


def test_dbnomics_h15_parser_records_meaning_and_release_availability() -> None:
    payload = {
        "series": {
            "docs": [
                {
                    "series_code": "RIFLGFCY10_N.B",
                    "period": ["2026-08-27", "2026-08-28"],
                    "value": [4.21, 4.19],
                }
            ]
        }
    }

    frame = parse_dbnomics_h15(
        payload,
        code="RIFLGFCY10_N.B",
        start=date(2026, 8, 27),
        as_of=date(2026, 8, 28),
        retrieved_at=RETRIEVED_AT,
    )

    assert frame["series_id"].unique().tolist() == ["treasury_10y"]
    assert frame["unit"].unique().tolist() == ["percent_per_year"]
    assert frame["historical_vintage_available"].eq(False).all()  # noqa: E712
    assert frame.iloc[0]["available_at"] == pd.Timestamp("2026-08-28T20:20:00Z")
    assert frame.iloc[-1]["available_at"] == pd.Timestamp("2026-08-31T20:20:00Z")


def test_official_h15_fallback_is_explicit_source_variant() -> None:
    body = "\n".join(
        [
            "metadata one",
            "metadata two",
            "metadata three",
            "metadata four",
            "metadata five",
            "Time Period,RIFLGFCY02_N.B,RIFLGFCY10_N.B",
            "2026-08-28,3.70,4.19",
        ]
    )

    frame = parse_federal_reserve_h15_csv(
        body,
        start=date(2026, 8, 28),
        as_of=date(2026, 8, 28),
        retrieved_at=RETRIEVED_AT,
    )

    assert set(frame["series_id"]) == {"treasury_2y", "treasury_10y"}
    assert frame["fallback_used"].all()
    assert frame["provider"].unique().tolist() == ["federal_reserve_ddp"]


def test_effr_uses_next_session_publication_not_effective_date() -> None:
    payload = {
        "refRates": [
            {
                "effectiveDate": "2026-08-27",
                "percentRate": 3.63,
                "revisionIndicator": "",
            }
        ]
    }

    frame = parse_ny_fed_effr(
        payload,
        start=date(2026, 8, 27),
        as_of=date(2026, 8, 28),
        retrieved_at=RETRIEVED_AT,
    )

    assert frame.iloc[0]["available_at"] == pd.Timestamp("2026-08-28T13:15:00Z")
    assert frame.iloc[0]["available_at"] > frame.iloc[0]["observation_time"]


def test_ofr_fsi_uses_conservative_two_session_lag() -> None:
    body = "\n".join(
        [
            "Date,OFR FSI,Credit",
            "2026-08-27,0.8,0.2",
        ]
    )

    frame = parse_ofr_fsi(
        body,
        start=date(2026, 8, 27),
        as_of=date(2026, 8, 28),
        retrieved_at=RETRIEVED_AT,
    )

    latest = frame[frame["series_id"] == "ofr_fsi"].iloc[0]
    assert latest["available_at"] == pd.Timestamp("2026-08-31T20:30:00Z")
    assert latest["research_tier"] == "auxiliary_requires_ablation"


def test_snapshot_macro_join_excludes_values_released_after_decision_cutoff(tmp_path) -> None:
    path = tmp_path / "macro_context.parquet"
    pd.DataFrame(
        [
            {
                "date": "2026-08-27",
                "series_id": "treasury_10y",
                "value": 4.21,
                "available_at": "2026-08-27T20:20:00Z",
            },
            {
                "date": "2026-08-28",
                "series_id": "treasury_10y",
                "value": 9.99,
                "available_at": "2026-08-28T22:00:00Z",
            },
        ]
    ).to_parquet(path, index=False)

    frame, cutoff = _available_macro_frame(path, as_of=date(2026, 8, 28))

    assert cutoff == pd.Timestamp("2026-08-28T21:00:00Z")
    assert frame["value"].tolist() == [4.21]


def test_input_contract_covers_semantics_and_minimum_ablations() -> None:
    payload = json.loads((PROJECT_ROOT / "config" / "input_contract.json").read_text())
    inputs = {item["id"]: item for item in payload["inputs"]}

    assert inputs["sp500_membership"]["status"] == "final_source_pending"
    assert inputs["ofr_financial_stress"]["status"] == "auxiliary_requires_ablation"
    assert inputs["gex_dix_options_short_interest_analyst_ownership"]["status"].startswith(
        "deferred"
    )
    assert "graph_vs_no_graph" in payload["minimum_group_ablations"]
    for item in payload["inputs"]:
        assert item["measurement"]
        assert item["model_role"]
        assert item["ambiguity"]
        assert item["availability"]
        assert item["leakage_guard"]
