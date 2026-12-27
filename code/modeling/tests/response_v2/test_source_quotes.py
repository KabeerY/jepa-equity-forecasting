import hashlib
import json
import zipfile

import pandas as pd
import pytest

from worldline_models.response_v2.source_quotes import verify_raw_quotes


def fixture(tmp_path, *, provider="eodhd"):
    path = tmp_path / "raw.json"
    path.write_text(
        json.dumps(
            [
                {
                    "date": "2018-01-02",
                    "open": 100,
                    "high": 102,
                    "low": 99,
                    "close": 101,
                    "volume": 1000,
                }
            ]
        )
    )
    record = {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "kind": "daily_prices_json",
        "symbol": "FIXTURE",
        "from": "2018-01-01",
        "to": "2018-01-03",
    }
    sources = [{"source_id": "fixture_source", "provider": provider, "raw_files": [record]}]
    identity = [
        {
            "security_id": "FIXTURE_SECURITY",
            "effective_from": "2017-01-03",
            "effective_through": "2018-12-31",
            "source_symbols": {"fixture_source": "FIXTURE"},
        }
    ]
    frame = pd.DataFrame(
        [
            {
                "session": "2018-01-02",
                "security_id": "FIXTURE_SECURITY",
                "source_id": "fixture_source",
                "raw_source_file": path.name,
                "open": 100.0,
                "high": 102.0,
                "low": 99.0,
                "close": 101.0,
                "volume": 1000.0,
            }
        ]
    )
    return frame, sources, identity


def test_canonical_values_are_rebuilt_from_provider_bytes(tmp_path):
    frame, sources, identity = fixture(tmp_path)
    assert verify_raw_quotes(tmp_path, frame, sources, identity)["checked_quotes"] == 1
    frame.loc[0, "close"] = 102
    with pytest.raises(ValueError, match="differs from pinned raw quote"):
        verify_raw_quotes(tmp_path, frame, sources, identity)


def test_current_ticker_cannot_replace_a_dated_security_identity(tmp_path):
    frame, sources, identity = fixture(tmp_path)
    identity[0]["source_symbols"]["fixture_source"] = "DIFFERENT_CURRENT_COMPANY"
    with pytest.raises(ValueError, match="differs from the dated security"):
        verify_raw_quotes(tmp_path, frame, sources, identity)


def test_raw_source_hash_mismatch_and_reserved_range_fail_before_decoding(tmp_path):
    frame, sources, identity = fixture(tmp_path)
    sources[0]["raw_files"][0]["to"] = "2022-01-01"
    with pytest.raises(ValueError, match="exclude the 2021 reserve"):
        verify_raw_quotes(tmp_path, frame, sources, identity)
    sources[0]["raw_files"][0]["to"] = "2018-01-03"
    (tmp_path / "raw.json").write_text("changed")
    with pytest.raises(ValueError, match="bytes changed"):
        verify_raw_quotes(tmp_path, frame, sources, identity)


def test_missing_or_duplicate_raw_quotes_do_not_get_filled(tmp_path):
    frame, sources, identity = fixture(tmp_path)
    path = tmp_path / "raw.json"
    raw = json.loads(path.read_text())
    path.write_text(json.dumps(raw + raw))
    sources[0]["raw_files"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="duplicate raw provider"):
        verify_raw_quotes(tmp_path, frame, sources, identity)


def test_wiki_adapter_keeps_raw_close_separate_from_adjusted_close(tmp_path):
    frame, sources, identity = fixture(tmp_path, provider="quandl_wiki")
    path = tmp_path / "wiki.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "WIKI_PRICES.csv",
            "ticker,date,open,high,low,close,volume,adj_close\nFIXTURE,2018-01-02,100,102,99,101,1000,51\n",
        )
    sources[0]["raw_files"] = [
        {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "kind": "wiki_csv_zip",
        }
    ]
    frame.loc[0, "raw_source_file"] = path.name
    assert verify_raw_quotes(tmp_path, frame, sources, identity)["checked_quotes"] == 1
    frame.loc[0, "close"] = 51
    with pytest.raises(ValueError, match="differs from pinned raw quote"):
        verify_raw_quotes(tmp_path, frame, sources, identity)
