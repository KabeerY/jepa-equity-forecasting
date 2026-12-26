"""Ensure source qualification filters dates before numeric JSON decoding."""

from qualify_company_response_v3_filings import prefix_rows
import pandas as pd
from worldline_models.company_response_v3_1.facts import accession_events
from worldline_models.response_v2.windows import SessionClock


def test_reserved_and_late_observations_are_never_json_decoded():
    # The late number deliberately is not valid JSON: decoding it would fail this test.
    source = b"""{"facts":{"us-gaap":{"Assets":{"units":{"USD":[
      {"end":"2015-12-31","val":100,"accn":"early","fy":2015,"fp":"FY",
       "form":"10-K","filed":"2016-02-01"},
      {"end":"2021-12-31","val":DO_NOT_DECODE,"accn":"late","fy":2021,"fp":"FY",
       "form":"10-K","filed":"2022-02-01"}
    ]}}}}}"""
    rows = prefix_rows(source, "0000000001")
    assert len(rows) == 1
    assert rows[0]["value"] == 100
    assert rows[0]["accession"] == "early"


def test_non_usd_unit_cannot_become_a_cash_amount():
    source = b"""{"facts":{"us-gaap":{"Assets":{"units":{"shares":[
      {"end":"2015-12-31","val":100,"accn":"early","fy":2015,"fp":"FY",
       "form":"10-K","filed":"2016-02-01"}
    ]}}}}}"""
    assert prefix_rows(source, "0000000001") == []


def test_revenue_concept_switch_cannot_be_called_growth():
    def events(prior_concept):
        rows = []
        for year, concept, value in (
            (2012, prior_concept, 100),
            (2013, "Revenues", 20),
        ):
            rows.append(
                {
                    "cik": "0000000001",
                    "accession": str(year),
                    "concept": concept,
                    "unit": "USD",
                    "value": value,
                    "filed_at": f"{year + 1}-02-15",
                    "period_start": f"{year}-01-01",
                    "period_end": f"{year}-12-31",
                    "form": "10-K",
                    "fiscal_period": "FY",
                }
            )
        return accession_events(pd.DataFrame(rows), SessionClock())

    switched = events("SalesRevenueNet")
    assert "revenue_change" not in switched[-1]["values"]
    unchanged = events("Revenues")
    assert unchanged[-1]["values"]["revenue_change"] == -0.8
    assert unchanged[-1]["evidence"]["revenue_change"]["prior_concept"] == "Revenues"
