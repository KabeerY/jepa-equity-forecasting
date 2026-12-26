import pandas as pd

from worldline_api.storage import merge_parquet


def test_merge_parquet_replaces_overlap_and_preserves_history(tmp_path) -> None:
    path = tmp_path / "history.parquet"
    first = pd.DataFrame(
        [
            {"date": "2026-08-26", "ticker": "SPY", "close": 1.0},
            {"date": "2026-08-27", "ticker": "SPY", "close": 2.0},
        ]
    )
    second = pd.DataFrame(
        [
            {"date": "2026-08-27", "ticker": "SPY", "close": 2.1},
            {"date": "2026-08-28", "ticker": "SPY", "close": 3.0},
        ]
    )

    merge_parquet(path, first, keys=["date", "ticker"])
    combined = merge_parquet(path, second, keys=["date", "ticker"])

    assert combined["date"].tolist() == ["2026-08-26", "2026-08-27", "2026-08-28"]
    assert combined.loc[combined["date"] == "2026-08-27", "close"].item() == 2.1
