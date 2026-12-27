from datetime import date
from io import BytesIO

import pytest
from openpyxl import Workbook

from worldline_api.display_weights import cache_path, load_display_weights, parse_holdings
from worldline_api.settings import Settings
from worldline_api.storage import write_json_atomic


def workbook(*, as_of="30-Nov-2026", duplicate=False, fund="SPY"):
    book = Workbook()
    sheet = book.active
    sheet.append(["Fund Name:", "Test fund"])
    sheet.append(["Ticker Symbol:", fund])
    sheet.append(["Holdings:", f"As of {as_of}"])
    sheet.append([])
    sheet.append(["Name", "Ticker", "Identifier", "SEDOL", "Weight"])
    total = sum(range(1, 501))
    for index in range(500):
        ticker = "BRK.B" if index == 1 else f"T{index:03}"
        if duplicate and index == 2:
            ticker = "BRK-B"
        sheet.append(["Company", ticker, "id", "id", (500-index) / total * 100])
    sheet.append(["Cash", "-", None, None, .01])
    sheet.append(["Corporate action code", "1234567D", None, None, .001])
    output = BytesIO()
    book.save(output)
    return output.getvalue()


def test_holdings_are_dated_normalized_and_cash_is_not_a_stock():
    data = parse_holdings(workbook(), today=date(2026, 12, 2))
    assert data["as_of"] == "2026-11-30"
    assert data["display_only"] and not data["historical_weights"]
    assert len(data["items"]) == 500
    assert data["items"][1]["ticker"] == "BRK-B"
    assert data["items"][1]["rank"] == 2
    assert data["items"][0]["weight"] > data["items"][-1]["weight"]
    assert sum(item["weight"] for item in data["items"]) == pytest.approx(1)


@pytest.mark.parametrize("options", [{"as_of": "03-Dec-2026"}, {"duplicate": True}, {"fund": "NOT_SPY"}])
def test_invalid_or_future_holdings_are_rejected(options):
    with pytest.raises(ValueError):
        parse_holdings(workbook(**options), today=date(2026, 12, 2))


def test_missing_or_invalid_cache_never_invents_weights(tmp_path):
    settings = Settings(project_root=tmp_path, data_dir=tmp_path / "data", artifact_dir=tmp_path / "artifacts")
    assert load_display_weights(settings)["items"] == []
    data = parse_holdings(workbook(as_of="01-Jan-2020"), today=date(2026, 12, 2))
    write_json_atomic(cache_path(settings), data)
    assert load_display_weights(settings)["available"]
    data["items"][0]["weight"] = -1
    write_json_atomic(cache_path(settings), data)
    assert not load_display_weights(settings)["available"]
