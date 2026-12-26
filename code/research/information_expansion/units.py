"""Reconcile nominal dollar-volume products against the local raw WIKI archive."""

from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd

from .common import PROJECT, RUN, save, sha


def run():
    universe = pd.read_parquet(
        PROJECT / "data/processed/universe_current.parquet", columns=["ticker"]
    )
    names = set(universe.ticker.str.replace("-", ".", regex=False))
    archive = PROJECT / "data/raw/response_v2/wiki_archive/quandl_wiki_prices.zip"
    parts = []
    # The publisher archive ends in March 2018. Its complete bytes contain no 2021.
    with zipfile.ZipFile(archive) as z, z.open("WIKI_PRICES.csv") as stream:
        chunks = pd.read_csv(
            stream,
            usecols=["ticker", "date", "close", "volume"],
            dtype=str,
            chunksize=250000,
        )
        for i, chunk in enumerate(chunks):
            keep = chunk.ticker.isin(names) & chunk.date.between(
                "2010-01-01", "2018-03-27"
            )
            if keep.any():
                parts.append(chunk.loc[keep])
            if i % 20 == 0:
                print({"archive_chunks": i}, flush=True)
    wiki = pd.concat(parts, ignore_index=True)
    wiki["date"] = pd.to_datetime(wiki.date)
    wiki["ticker"] = wiki.ticker.str.replace(".", "-", regex=False)
    for c in ("close", "volume"):
        wiki[c] = pd.to_numeric(wiki[c], errors="coerce")
    source = PROJECT / "data/processed/prices/sp500_stocks.parquet"
    cached = pd.read_parquet(
        source,
        filters=[
            ("date", ">=", pd.Timestamp("2010-01-01")),
            ("date", "<=", pd.Timestamp("2018-03-27")),
        ],
        columns=["date", "ticker", "close", "volume"],
    )
    joined = wiki.merge(cached, on=["date", "ticker"], suffixes=("_raw", "_cache"))
    good = (joined[["close_raw", "volume_raw", "close_cache", "volume_cache"]] > 0).all(
        1
    )
    joined = joined.loc[good].copy()
    joined["product_ratio"] = (joined.close_cache * joined.volume_cache) / (
        joined.close_raw * joined.volume_raw
    )
    rows = []
    for name, g in joined.groupby("ticker"):
        error = abs(np.log(g.product_ratio))
        rows.append(
            {
                "ticker": name,
                "overlap_dates": len(g),
                "median_product_ratio": float(g.product_ratio.median()),
                "median_absolute_log_error": float(error.median()),
                "p95_absolute_log_error": float(error.quantile(0.95)),
                "private_proxy_admitted": bool(
                    len(g) >= 100
                    and error.median() <= 0.10
                    and error.quantile(0.95) <= 0.25
                ),
            }
        )
    joined.to_parquet(RUN / "dollar_volume_overlap.parquet", index=False)
    save(
        "dollar_volume_units.json",
        {
            "reference_archive_sha256": sha(archive),
            "current_source_sha256": sha(source),
            "securities": rows,
            "reference": "WIKI raw close * raw volume; price-times-volume product is share-unit invariant when both legs use reciprocal split adjustment.",
            "scope": "Cross-vendor historical-overlap qualification for private development proxy; not proof of every later revision or source-wide trading units.",
            "unmatched_or_failed_policy": "mask dollar-volume and impact fields, retain other inputs and independent endpoint labels",
            "numeric_2021_read": False,
        },
    )
    print(
        {
            "unit_check_complete": True,
            "names": len(rows),
            "admitted": sum(v["private_proxy_admitted"] for v in rows),
        },
        flush=True,
    )


if __name__ == "__main__":
    run()
