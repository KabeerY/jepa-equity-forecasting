import numpy as np
import pandas as pd

from worldline_api.sources.yahoo import _reshape_download


def test_yahoo_reshape_drops_volume_only_placeholder_rows() -> None:
    raw = pd.DataFrame(
        {
            "Open": [100.0, np.nan],
            "High": [101.0, np.nan],
            "Low": [99.0, np.nan],
            "Close": [100.5, np.nan],
            "Adj Close": [100.5, np.nan],
            "Volume": [1_000_000, 1_200_000],
        },
        index=pd.to_datetime(["2026-08-27", "2026-08-28"]),
    )

    frame, missing = _reshape_download(raw, ["AAA"])

    assert missing == []
    assert frame["date"].dt.date.astype(str).tolist() == ["2026-08-27"]
    assert frame["close"].tolist() == [100.5]
