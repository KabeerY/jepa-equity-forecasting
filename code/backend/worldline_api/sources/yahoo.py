from __future__ import annotations

import time
from collections.abc import Iterable
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

from worldline_api.settings import Settings
from worldline_api.sources.base import AdapterResult, ProgressCallback, noop_progress
from worldline_api.storage import merge_parquet, utc_now_iso, write_parquet_atomic

PRICE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "stock_splits",
]


def _chunks(values: list[str], size: int) -> Iterable[list[str]]:
    for index in range(0, len(values), size):
        yield values[index : index + size]


def _snake_column(value: object) -> str:
    return str(value).strip().lower().replace(" ", "_")


def _reshape_download(raw: pd.DataFrame, tickers: list[str]) -> tuple[pd.DataFrame, list[str]]:
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    if raw.empty:
        return pd.DataFrame(), tickers

    for ticker in tickers:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                level_zero = set(raw.columns.get_level_values(0).astype(str))
                level_one = set(raw.columns.get_level_values(1).astype(str))
                if ticker in level_zero:
                    stock = raw[ticker].copy()
                elif ticker in level_one:
                    stock = raw.xs(ticker, axis=1, level=1).copy()
                else:
                    missing.append(ticker)
                    continue
            elif len(tickers) == 1:
                stock = raw.copy()
            else:
                missing.append(ticker)
                continue
        except (KeyError, ValueError):
            missing.append(ticker)
            continue

        stock = stock.dropna(how="all")
        if stock.empty:
            missing.append(ticker)
            continue
        stock.columns = [_snake_column(column) for column in stock.columns]
        usable_price_columns = [
            column for column in ("close", "adj_close") if column in stock.columns
        ]
        if usable_price_columns:
            stock = stock.dropna(subset=usable_price_columns, how="all")
        if stock.empty:
            missing.append(ticker)
            continue
        stock = stock.reset_index()
        stock = stock.rename(columns={stock.columns[0]: "date"})
        stock["date"] = pd.to_datetime(stock["date"], utc=True).dt.tz_localize(None)
        stock["ticker"] = ticker
        for column in PRICE_COLUMNS:
            if column not in stock:
                stock[column] = 0.0 if column in {"dividends", "stock_splits"} else pd.NA
        frames.append(stock[["date", "ticker", *PRICE_COLUMNS]])

    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), missing


class YahooPriceAdapter:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        cache_dir = settings.data_dir / "cache" / "yfinance"
        cache_dir.mkdir(parents=True, exist_ok=True)
        yf.set_tz_cache_location(str(cache_dir))

    def ingest(
        self,
        *,
        tickers: list[str],
        as_of: date,
        dataset_name: str,
        force: bool = False,
        progress: ProgressCallback = noop_progress,
    ) -> AdapterResult:
        tickers = sorted(set(tickers))
        output_path = self.settings.processed_dir / "prices" / f"{dataset_name}.parquet"
        existing_max_dates: dict[str, date] = {}
        if output_path.exists() and not force:
            existing_index = pd.read_parquet(output_path, columns=["date", "ticker"])
            if not existing_index.empty:
                existing_index["date"] = pd.to_datetime(existing_index["date"])
                existing_max_dates = {
                    str(ticker): pd.Timestamp(maximum).date()
                    for ticker, maximum in existing_index.groupby("ticker")["date"].max().items()
                }

        new_tickers = [ticker for ticker in tickers if ticker not in existing_max_dates]
        existing_tickers = [ticker for ticker in tickers if ticker in existing_max_dates]
        plans: list[tuple[list[str], date]] = []
        if force:
            plans = [
                (batch, self.settings.data_start)
                for batch in _chunks(tickers, self.settings.yahoo_batch_size)
            ]
        else:
            plans.extend(
                (batch, self.settings.data_start)
                for batch in _chunks(new_tickers, self.settings.yahoo_batch_size)
            )
            for batch in _chunks(existing_tickers, self.settings.yahoo_batch_size):
                batch_start = min(existing_max_dates[ticker] for ticker in batch) - timedelta(
                    days=7
                )
                plans.append((batch, max(self.settings.data_start, batch_start)))

        plans = [(batch, start) for batch, start in plans if start <= as_of]
        if not plans and output_path.exists():
            frame = pd.read_parquet(output_path)
            return AdapterResult(
                source=f"yahoo_{dataset_name}",
                status="current",
                rows=len(frame),
                path=output_path,
                details={"as_of": as_of.isoformat(), "requested_tickers": len(tickers)},
            )

        incoming_frames: list[pd.DataFrame] = []
        missing_tickers: set[str] = set()
        end_exclusive = as_of + timedelta(days=1)

        for batch_index, (batch, start) in enumerate(plans, start=1):
            progress(
                f"yahoo_{dataset_name}",
                batch_index - 1,
                len(plans),
                f"Downloading batch {batch_index}/{len(plans)}",
            )
            last_error: Exception | None = None
            reshaped = pd.DataFrame()
            batch_missing: list[str] = batch
            for attempt in range(self.settings.request_attempts):
                try:
                    raw = yf.download(
                        tickers=batch,
                        start=start.isoformat(),
                        end=end_exclusive.isoformat(),
                        interval="1d",
                        auto_adjust=False,
                        actions=True,
                        group_by="ticker",
                        threads=min(8, len(batch)),
                        progress=False,
                        timeout=30,
                        multi_level_index=True,
                    )
                    reshaped, batch_missing = _reshape_download(raw, batch)
                    if not reshaped.empty:
                        break
                    raise RuntimeError("Yahoo returned an empty batch")
                except Exception as error:  # yfinance exposes several transport errors
                    last_error = error
                    if attempt + 1 < self.settings.request_attempts:
                        time.sleep(min(20.0, 2**attempt))
            if reshaped.empty:
                message = (
                    f"batch failed after retries: {last_error}" if last_error else "empty batch"
                )
                progress(f"yahoo_{dataset_name}", batch_index, len(plans), message)
                missing_tickers.update(batch)
            else:
                reshaped["retrieved_at"] = utc_now_iso()
                incoming_frames.append(reshaped)
                missing_tickers.update(batch_missing)
            if batch_index < len(plans):
                time.sleep(self.settings.yahoo_batch_pause_seconds)

        # yfinance can occasionally lock its local cookie/time-zone database in a
        # threaded batch. Retry only unresolved symbols serially; this also gives a
        # newly added constituent its full configured history instead of the panel's
        # short incremental overlap.
        for retry_index, ticker in enumerate(sorted(missing_tickers), start=1):
            retry_start = (
                self.settings.data_start
                if force or ticker not in existing_max_dates
                else max(
                    self.settings.data_start,
                    existing_max_dates[ticker] - timedelta(days=7),
                )
            )
            progress(
                f"yahoo_{dataset_name}",
                len(plans) - 1,
                len(plans),
                f"Serial recovery {ticker} ({retry_index}/{len(missing_tickers)})",
            )
            try:
                raw = yf.download(
                    tickers=[ticker],
                    start=retry_start.isoformat(),
                    end=end_exclusive.isoformat(),
                    interval="1d",
                    auto_adjust=False,
                    actions=True,
                    group_by="ticker",
                    threads=False,
                    progress=False,
                    timeout=30,
                    multi_level_index=True,
                )
                recovered, still_missing = _reshape_download(raw, [ticker])
                if not recovered.empty and not still_missing:
                    recovered["retrieved_at"] = utc_now_iso()
                    incoming_frames.append(recovered)
                    missing_tickers.discard(ticker)
            except Exception:
                continue

        if not incoming_frames and not output_path.exists():
            raise RuntimeError(f"Yahoo produced no data for {dataset_name}")
        if incoming_frames:
            incoming = pd.concat(incoming_frames, ignore_index=True)
            combined = merge_parquet(
                output_path,
                incoming,
                keys=["date", "ticker"],
                sort_by=["date", "ticker"],
            )
        else:
            combined = pd.read_parquet(output_path)
        before_quality_filter = len(combined)
        usable_price_columns = [
            column for column in ("close", "adj_close") if column in combined.columns
        ]
        if usable_price_columns:
            combined = combined.dropna(subset=usable_price_columns, how="all").reset_index(
                drop=True
            )
        discarded_unusable_rows = before_quality_filter - len(combined)
        if discarded_unusable_rows:
            write_parquet_atomic(combined, output_path)
        combined_dates = combined[["ticker", "date"]].copy()
        combined_dates["date"] = pd.to_datetime(combined_dates["date"])
        latest_by_ticker = {
            str(ticker): pd.Timestamp(maximum).date()
            for ticker, maximum in combined_dates.groupby("ticker")["date"].max().items()
        }
        freshness_floor = as_of - timedelta(days=7)
        unique_missing = sorted(
            ticker
            for ticker in tickers
            if ticker not in latest_by_ticker or latest_by_ticker[ticker] < freshness_floor
        )
        progress(f"yahoo_{dataset_name}", len(plans), len(plans), "Complete")
        return AdapterResult(
            source=f"yahoo_{dataset_name}",
            status="partial" if unique_missing else "downloaded",
            rows=len(combined),
            path=output_path,
            details={
                "start_requested": min(start for _, start in plans).isoformat(),
                "as_of": as_of.isoformat(),
                "requested_tickers": len(tickers),
                "available_tickers": int(combined["ticker"].nunique()),
                "missing_tickers": unique_missing,
                "transient_batch_failures": sorted(missing_tickers),
                "new_tickers_backfilled": len(new_tickers),
                "discarded_unusable_price_rows": discarded_unusable_rows,
                "batch_size": self.settings.yahoo_batch_size,
                "rate_limit_note": (
                    "Yahoo publishes no stable numeric quota; batching, caching and retries "
                    "are enforced."
                ),
            },
        )
