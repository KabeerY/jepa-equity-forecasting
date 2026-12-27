"""Read-only market views on the admitted model source, never the old archive."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def _number(value):
    number = float(value)
    return number if math.isfinite(number) else None


def admitted_source(settings):
    runtime = (settings.data_dir / "runtime/serving").resolve()
    pointer = runtime / "latest_admitted.json"
    if not pointer.exists():
        raise ValueError("No qualified daily price snapshot is available yet.")
    admission = json.loads(pointer.read_text())
    source = Path(admission["source"]).resolve()
    if not source.is_relative_to(runtime):
        raise ValueError("The admitted price source is outside the serving folder.")
    meta = json.loads((source / "source.json").read_text())
    dates = meta["sessions"]
    names = meta["tickers"]
    if not dates or dates[-1] != admission["as_of"] or dates != sorted(set(dates)):
        raise ValueError("The price snapshot dates do not match its admission.")
    if meta.get("contains_training_targets"):
        raise ValueError("The market view requires an input-only source.")
    if len(names) != len(set(names)):
        raise ValueError("The price snapshot contains duplicate symbols.")
    return source, meta


def forecast_roster(settings):
    """Use the installed model's original input-only gate, without inference."""
    from .input_inspection import _snapshot_class

    source, meta = admitted_source(settings)
    release = (settings.artifact_dir / "research/worldline_final_corrected_2026-11-17_v2/delivery").resolve()
    registry = json.loads((release / "registry.json").read_text())
    folder = (release / registry["models"][registry["aliases"]["jepa"]]).resolve()
    if not folder.is_relative_to(release):
        raise ValueError("The saved model path is outside its release.")
    snapshot = _snapshot_class(folder)(source, {})
    if snapshot.meta != meta:
        raise ValueError("The admitted source changed while reading its roster.")
    issue = snapshot.issue_index(meta["sessions"][-1])
    names, excluded = [], {}
    for asset, ticker in enumerate(meta["tickers"]):
        eligible, reason = snapshot.eligibility(issue, asset)
        if eligible:
            names.append(ticker)
        else:
            excluded[ticker] = reason
    return {"tickers": names, "excluded": excluded, "requested": len(meta["tickers"]),
            "as_of": meta["sessions"][-1], "source_version": meta["source_version"]}


def admitted_prices(settings):
    source, meta = admitted_source(settings)
    dates = meta["sessions"]
    names = meta["tickers"]
    close = np.load(source / "close.npy", mmap_mode="r", allow_pickle=False)
    if close.shape != (len(dates), len(names)):
        raise ValueError("The price snapshot dimensions do not match its metadata.")
    unsafe_path = source / "unsafe_transition.npy"
    unsafe = np.load(unsafe_path, mmap_mode="r", allow_pickle=False) if unsafe_path.exists() else None
    if unsafe is not None and unsafe.shape != close.shape:
        raise ValueError("Corporate-action flags do not match the price snapshot.")
    return meta, close, unsafe


def market_quotes(settings, companies):
    meta, close, unsafe = admitted_prices(settings)
    index = {name: i for i, name in enumerate(meta["tickers"])}
    items = []
    for company in companies:
        column = index.get(company["ticker"])
        price = previous = change = None
        if column is not None:
            price = _number(close[-1, column])
            previous = _number(close[-2, column]) if len(close) > 1 else None
            safe = unsafe is None or not bool(unsafe[-1, column])
            if safe and price is not None and previous is not None and previous > 0:
                change = price / previous - 1
        items.append({**company, "close": price, "previous_close": previous, "change": change})
    return {"as_of": meta["sessions"][-1], "source_version": meta["source_version"],
            "price_basis": "Comparable-capital daily close, excluding ordinary dividends",
            "data_mode": "saved_daily_close", "items": items}


def market_history(settings, ticker, companies, limit=252):
    if ticker not in {row["ticker"] for row in companies}:
        raise KeyError("This company is outside the supported forecast set.")
    meta, close, unsafe = admitted_prices(settings)
    if ticker not in meta["tickers"]:
        raise KeyError("This company has no qualified price history.")
    column = meta["tickers"].index(ticker)
    start = max(0, len(close) - limit)
    rows = [{"date": meta["sessions"][i], "close": _number(close[i, column]),
             "unsafe_transition": bool(unsafe[i, column]) if unsafe is not None else False}
            for i in range(start, len(close))]
    return {"ticker": ticker, "as_of": meta["sessions"][-1],
            "source_version": meta["source_version"], "history": rows,
            "price_basis": "Comparable-capital daily close, excluding ordinary dividends"}
