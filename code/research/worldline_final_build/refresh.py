"""Bounded, free-only source refresh into a new immutable namespace."""
from __future__ import annotations

import subprocess
import sys
import time

from .common import BUILD, PROJECT, SOURCE, read, save, utc


def download():
    import pandas as pd
    import yfinance as yf
    from exchange_calendars import get_calendar

    folder = BUILD / "refresh"
    folder.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(folder / "provider_cache"))
    meta = read(SOURCE / "manifest.json")
    universe = pd.read_parquet(PROJECT / "data/processed/universe_current.parquet").set_index("ticker")
    mapping = {t: str(universe.loc[t, "source_ticker"]) for t in meta["tickers"]}
    for ticker in ("SPY", "TLT", "HYG", "LQD", "^VIX", "^VIX3M"):
        mapping[ticker] = ticker
    now = pd.Timestamp.now(tz="UTC")
    cal = get_calendar("XNYS")
    candidates = cal.sessions_in_range("2026-08-01", now.strftime("%Y-%m-%d"))
    complete = [s for s in candidates if cal.session_close(s) <= now]
    last = complete[-1].strftime("%Y-%m-%d")
    end = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    names = list(mapping)
    started = time.monotonic()
    failed = []
    for batch_index, first in enumerate(range(0, len(names), 24)):
        path = folder / f"batch_{batch_index:02d}.parquet"
        if path.exists():
            continue
        keys = names[first:first+24]
        raw = yf.download([mapping[t] for t in keys], start="2026-08-01", end=end,
                          auto_adjust=False, actions=True, progress=False, threads=4,
                          timeout=20, group_by="ticker", multi_level_index=True)
        frames = []
        for ticker in keys:
            try:
                frame = raw[mapping[ticker]].copy()
                frame.columns = [str(c).lower().replace(" ", "_") for c in frame.columns]
                frame = frame.dropna(subset=["close"]).reset_index()
                frame = frame.rename(columns={frame.columns[0]: "date"})
                frame["date"] = pd.to_datetime(frame.date, utc=True).dt.tz_localize(None)
                frame = frame[frame.date <= last]
                frame["ticker"] = ticker
                frame["source_ticker"] = mapping[ticker]
                if frame.empty:
                    failed.append(ticker)
                else:
                    frames.append(frame)
            except (KeyError, ValueError):
                failed.append(ticker)
        if frames:
            pd.concat(frames, ignore_index=True).to_parquet(path, index=False)
        save(folder / "download_status.json", {"at": utc(), "last_completed_session": last,
             "batches_done": batch_index+1, "batches_total": (len(names)+23)//24,
             "failed": failed, "elapsed_seconds": time.monotonic()-started,
             "free_only": True, "old_caches_modified": False})
    save(folder / "DOWNLOAD_COMPLETE.json", {"at": utc(), "last_completed_session": last,
         "failed": failed, "requested": len(names), "old_caches_modified": False,
         "source_status": "downloaded_unqualified_pending_overlap_actions_and_unit_audit"})


def main():
    if "--download" in sys.argv:
        download()
        return
    folder = BUILD / "refresh"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "download.log").open("a") as log:
        try:
            result = subprocess.run([sys.executable, "-B", "-m", __package__ + ".refresh", "--download"],
                                    stdout=log, stderr=log, timeout=1200)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = "bounded_1200_second_timeout"
    save(folder / "WORKER_EXIT.json", {"at": utc(), "returncode": code,
         "fallback": "dated August snapshot remains valid if refresh qualification fails"})


if __name__ == "__main__":
    main()
