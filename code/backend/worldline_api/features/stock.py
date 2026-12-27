from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from worldline_api.features.types import FeatureSpec

TRADING_DAYS = 252.0
NEW_YORK = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")
EXPECTED_UNITS = {
    "Assets": "USD",
    "AssetsCurrent": "USD",
    "CashAndCashEquivalentsAtCarryingValue": "USD",
    "EarningsPerShareDiluted": "USD/shares",
    "Liabilities": "USD",
    "LiabilitiesCurrent": "USD",
    "LongTermDebtCurrent": "USD",
    "LongTermDebtNoncurrent": "USD",
    "NetCashProvidedByUsedInOperatingActivities": "USD",
    "NetIncomeLoss": "USD",
    "OperatingIncomeLoss": "USD",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "USD",
    "Revenues": "USD",
    "StockholdersEquity": "USD",
    "WeightedAverageNumberOfDilutedSharesOutstanding": "shares",
}
INSTANT_CONCEPTS = {
    "Assets",
    "AssetsCurrent",
    "CashAndCashEquivalentsAtCarryingValue",
    "Liabilities",
    "LiabilitiesCurrent",
    "LongTermDebtCurrent",
    "LongTermDebtNoncurrent",
    "StockholdersEquity",
}
REVENUE_CONCEPTS = {
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
}


@dataclass(frozen=True, slots=True)
class StockFeatureResult:
    frame: pd.DataFrame
    availability: pd.DataFrame
    specs: list[FeatureSpec]
    audit: dict[str, object]


def _rolling(
    frame: pd.DataFrame,
    column: str,
    window: int,
    *,
    min_periods: int,
    operation: str,
) -> pd.Series:
    grouped = frame.groupby("ticker", sort=False)[column]
    rolling = grouped.rolling(window, min_periods=min_periods)
    result = getattr(rolling, operation)()
    return result.reset_index(level=0, drop=True).reindex(frame.index)


def _days_since_flag(frame: pd.DataFrame, flag: pd.Series) -> pd.Series:
    action_date = frame["date"].where(flag).groupby(frame["ticker"], sort=False).ffill()
    return (frame["date"] - action_date).dt.days.astype("float64")


def _signed_log1p(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").astype("float64")
    return np.sign(numeric) * np.log1p(numeric.abs())


def _canonical_fundamental_events(
    fundamentals: pd.DataFrame,
    *,
    as_of: date,
    available_lag_days: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if fundamentals.empty:
        return pd.DataFrame(), {"filings": 0, "issuers": 0}

    facts = fundamentals.copy()
    for column in ("period_start", "period_end", "filed_at"):
        facts[column] = pd.to_datetime(facts[column], errors="coerce")
    facts = facts[
        facts["concept"].isin(EXPECTED_UNITS)
        & facts["filed_at"].notna()
        & (facts["filed_at"].dt.date <= as_of)
    ].copy()
    facts = facts[facts["concept"].map(EXPECTED_UNITS).eq(facts["unit"])].copy()
    facts["value"] = pd.to_numeric(facts["value"], errors="coerce")
    facts = facts[np.isfinite(facts["value"]) & facts["period_end"].notna()].copy()
    if facts.empty:
        return pd.DataFrame(), {"filings": 0, "issuers": 0}

    facts["period_days"] = (facts["period_end"] - facts["period_start"]).dt.days.add(1)
    facts.loc[facts["concept"].isin(INSTANT_CONCEPTS), "period_days"] = 0
    facts["target_days"] = np.where(facts["form"].str.startswith("10-Q"), 91.0, 365.0)
    facts.loc[facts["concept"].isin(INSTANT_CONCEPTS), "target_days"] = 0.0
    facts["duration_distance"] = (facts["period_days"] - facts["target_days"]).abs()
    facts["frame_present"] = facts["frame"].notna().astype("int8")

    # An accession often repeats historical comparison periods. Keep the most
    # recent period and the duration closest to one quarter/year, never a later
    # accession that had not yet been filed.
    facts = facts.sort_values(
        [
            "cik",
            "accession",
            "concept",
            "period_end",
            "duration_distance",
            "frame_present",
        ],
        ascending=[True, True, True, False, True, False],
    ).drop_duplicates(["cik", "accession", "concept"], keep="first")

    facts["canonical_concept"] = facts["concept"]
    facts.loc[facts["concept"].isin(REVENUE_CONCEPTS), "canonical_concept"] = "Revenue"
    facts["concept_priority"] = 1
    facts.loc[facts["concept"] == "Revenues", "concept_priority"] = 0
    facts = facts.sort_values(
        ["cik", "accession", "canonical_concept", "concept_priority"]
    ).drop_duplicates(["cik", "accession", "canonical_concept"], keep="first")

    # Year-over-year comparisons use the first publicly filed observation for
    # the same issuer, fiscal period and prior fiscal year.
    growth_base = (
        facts.sort_values("filed_at")
        .drop_duplicates(
            ["cik", "canonical_concept", "fiscal_year", "fiscal_period"], keep="first"
        )[
            [
                "cik",
                "canonical_concept",
                "fiscal_year",
                "fiscal_period",
                "value",
            ]
        ]
        .copy()
    )
    growth_base["next_fiscal_year"] = growth_base["fiscal_year"] + 1
    prior = growth_base.drop(columns="fiscal_year").rename(
        columns={
            "next_fiscal_year": "fiscal_year",
            "value": "prior_year_value",
        }
    )
    facts = facts.merge(
        prior,
        on=["cik", "canonical_concept", "fiscal_year", "fiscal_period"],
        how="left",
    )
    valid_prior = facts["prior_year_value"].abs() > 1e-12
    facts["yoy_growth"] = np.where(
        valid_prior,
        facts["value"] / facts["prior_year_value"].abs() - 1.0,
        np.nan,
    )

    index_columns = [
        "cik",
        "filed_at",
        "accession",
        "fiscal_year",
        "fiscal_period",
        "form",
    ]
    values = facts.pivot_table(
        index=index_columns,
        columns="canonical_concept",
        values="value",
        aggfunc="last",
    ).reset_index()
    growth = (
        facts.pivot_table(
            index=index_columns,
            columns="canonical_concept",
            values="yoy_growth",
            aggfunc="last",
        )
        .add_suffix("_yoy")
        .reset_index()
    )
    events = values.merge(growth, on=index_columns, how="left")

    def column(name: str) -> pd.Series:
        if name not in events:
            return pd.Series(np.nan, index=events.index, dtype="float64")
        return pd.to_numeric(events[name], errors="coerce").astype("float64")

    assets = column("Assets")
    revenue = column("Revenue")
    current_assets = column("AssetsCurrent")
    current_liabilities = column("LiabilitiesCurrent")
    debt = pd.concat([column("LongTermDebtCurrent"), column("LongTermDebtNoncurrent")], axis=1).sum(
        axis=1, min_count=1
    )

    events["fund_log_assets"] = _signed_log1p(assets)
    events["fund_log_revenue"] = _signed_log1p(revenue)
    events["fund_revenue_yoy"] = column("Revenue_yoy")
    events["fund_eps_yoy"] = column("EarningsPerShareDiluted_yoy")
    events["fund_share_dilution_yoy"] = column(
        "WeightedAverageNumberOfDilutedSharesOutstanding_yoy"
    )
    events["fund_operating_margin"] = column("OperatingIncomeLoss") / revenue.abs()
    events["fund_net_margin"] = column("NetIncomeLoss") / revenue.abs()
    events["fund_liabilities_to_assets"] = column("Liabilities") / assets.abs()
    events["fund_debt_to_assets"] = debt / assets.abs()
    events["fund_current_ratio"] = current_assets / current_liabilities.abs()
    events["fund_cash_to_assets"] = column("CashAndCashEquivalentsAtCarryingValue") / assets.abs()
    events["fund_operating_cashflow_to_assets"] = (
        column("NetCashProvidedByUsedInOperatingActivities") / assets.abs()
    )
    events["fund_equity_to_assets"] = column("StockholdersEquity") / assets.abs()
    events["fund_eps_diluted_signed_log"] = _signed_log1p(column("EarningsPerShareDiluted"))
    events["fund_available_date"] = events["filed_at"] + pd.to_timedelta(
        available_lag_days, unit="D"
    )

    feature_columns = [
        column
        for column in events
        if column.startswith("fund_") and column != "fund_available_date"
    ]
    events = events[
        ["cik", "filed_at", "fund_available_date", "accession", *feature_columns]
    ].sort_values(["cik", "fund_available_date", "filed_at", "accession"])
    # If an issuer files more than one accession on a date, retain the final
    # assembled state for that conservative availability date.
    events = events.drop_duplicates(["cik", "fund_available_date"], keep="last")
    audit = {
        "filings": int(len(events)),
        "issuers": int(events["cik"].nunique()),
        "first_filed_at": events["filed_at"].min().date().isoformat(),
        "last_filed_at": events["filed_at"].max().date().isoformat(),
        "availability_lag_calendar_days": available_lag_days,
        "unit_mismatch_rows_removed": int(len(fundamentals) - len(facts)),
    }
    return events, audit


def _join_fundamentals(
    stock: pd.DataFrame,
    fundamentals: pd.DataFrame,
    universe: pd.DataFrame,
    *,
    as_of: date,
    available_lag_days: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    events, audit = _canonical_fundamental_events(
        fundamentals,
        as_of=as_of,
        available_lag_days=available_lag_days,
    )
    mapping = universe[["ticker", "cik"]].drop_duplicates("ticker").copy()
    mapping["cik"] = mapping["cik"].astype(str).str.zfill(10)
    joined = stock.merge(mapping, on="ticker", how="left", validate="many_to_one")
    if events.empty:
        return joined, audit
    events = events.copy()
    events["cik"] = events["cik"].astype(str).str.zfill(10)
    left = (
        joined.sort_values(["date", "cik", "ticker"])
        .reset_index()
        .rename(columns={"index": "_original_index"})
    )
    right = events.sort_values(["fund_available_date", "cik"])
    merged = pd.merge_asof(
        left,
        right,
        left_on="date",
        right_on="fund_available_date",
        by="cik",
        direction="backward",
        allow_exact_matches=True,
    ).sort_values("_original_index")
    merged = merged.drop(columns="_original_index").reset_index(drop=True)
    merged["fund_filing_age_days"] = (merged["date"] - merged["filed_at"]).dt.days.astype("float64")
    changed = merged.groupby("ticker", sort=False)["fund_available_date"].transform(
        lambda values: values.notna() & values.ne(values.shift())
    )
    merged["fund_update_flag"] = changed.astype("float64")
    return merged, audit


def build_stock_features(
    prices: pd.DataFrame,
    market_prices: pd.DataFrame,
    fundamentals: pd.DataFrame,
    universe: pd.DataFrame,
    *,
    as_of: date,
    config: dict[str, object],
) -> StockFeatureResult:
    stock = prices.copy()
    stock["date"] = pd.to_datetime(stock["date"], errors="coerce")
    stock = (
        stock[stock["date"].notna() & (stock["date"].dt.date <= as_of)]
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
    if stock.duplicated(["ticker", "date"]).any():
        raise ValueError("stock prices contain duplicate ticker/date rows")

    for column in ("open", "high", "low", "close", "adj_close", "volume"):
        stock[column] = pd.to_numeric(stock[column], errors="coerce")
    stock["model_close"] = stock["adj_close"].where(stock["adj_close"] > 0, stock["close"])
    adjustment_factor = stock["model_close"] / stock["close"]
    for column in ("open", "high", "low", "close"):
        stock[f"adjusted_{column}"] = stock[column] * adjustment_factor
    stock["log_model_close"] = np.log(stock["model_close"])
    grouped = stock.groupby("ticker", sort=False)

    specs: list[FeatureSpec] = []

    def add(
        name: str,
        family: str,
        units: str,
        formula: str,
        *,
        source_group: str = "stock_state",
        availability: str = "same_completed_session",
        binary: bool = False,
    ) -> None:
        specs.append(
            FeatureSpec(
                name=name,
                family=family,
                source_group=source_group,
                units=units,
                formula=formula,
                availability=availability,
                binary=binary,
            )
        )

    return_horizons = [int(value) for value in config["return_horizons"]]
    for horizon in return_horizons:
        name = f"log_return_{horizon}d"
        stock[name] = grouped["log_model_close"].diff(horizon)
        add(name, "price_momentum", "log_return", f"log(P_t/P_t-{horizon})")

    prior_close = grouped["adjusted_close"].shift(1)
    stock["overnight_gap"] = np.log(stock["adjusted_open"] / prior_close)
    stock["intraday_return"] = np.log(stock["adjusted_close"] / stock["adjusted_open"])
    stock["momentum_12_1"] = stock["log_return_252d"] - stock["log_return_20d"]
    add(
        "overnight_gap",
        "price_momentum",
        "log_return",
        "log(adjusted_open/previous_adjusted_close)",
    )
    add("intraday_return", "price_momentum", "log_return", "log(adjusted_close/adjusted_open)")
    add(
        "momentum_12_1",
        "price_momentum",
        "log_return",
        "252-session return minus recent 20-session return",
    )

    volatility_windows = [int(value) for value in config["volatility_windows"]]
    for window in volatility_windows:
        name = f"realized_volatility_{window}d"
        stock[name] = _rolling(
            stock,
            "log_return_1d",
            window,
            min_periods=max(5, window // 2),
            operation="std",
        ) * np.sqrt(TRADING_DAYS)
        add(
            name,
            "volatility",
            "annualized_log_return_std",
            f"trailing {window}-session realized volatility",
        )
    stock["volatility_ratio_10_60"] = (
        stock["realized_volatility_10d"] / stock["realized_volatility_60d"]
    )
    add(
        "volatility_ratio_10_60",
        "volatility",
        "ratio",
        "10-session volatility divided by 60-session volatility",
    )
    for half_life in (10, 20):
        name = f"ewma_volatility_hl{half_life}"
        stock[name] = grouped["log_return_1d"].transform(
            lambda values, h=half_life: values.ewm(
                halflife=h,
                adjust=False,
                min_periods=h,
            ).std()
            * np.sqrt(TRADING_DAYS)
        )
        add(
            name,
            "volatility",
            "annualized_log_return_std",
            f"EWMA volatility with {half_life}-session half-life",
        )

    price_range = (stock["adjusted_high"] - stock["adjusted_low"]).replace(0, np.nan)
    stock["high_low_log_range"] = np.log(stock["adjusted_high"] / stock["adjusted_low"])
    stock["body_to_range"] = (stock["adjusted_close"] - stock["adjusted_open"]).abs() / price_range
    stock["upper_shadow"] = (
        stock["adjusted_high"] - stock[["adjusted_open", "adjusted_close"]].max(axis=1)
    ) / price_range
    stock["lower_shadow"] = (
        stock[["adjusted_open", "adjusted_close"]].min(axis=1) - stock["adjusted_low"]
    ) / price_range
    add("high_low_log_range", "candle_geometry", "log_range", "log(adjusted_high/adjusted_low)")
    add(
        "body_to_range",
        "candle_geometry",
        "ratio",
        "absolute candle body divided by high-low range",
    )
    add("upper_shadow", "candle_geometry", "ratio", "upper wick divided by high-low range")
    add("lower_shadow", "candle_geometry", "ratio", "lower wick divided by high-low range")

    for window in [int(value) for value in config["drawdown_windows"]]:
        trailing_high = _rolling(
            stock,
            "model_close",
            window,
            min_periods=max(5, window // 4),
            operation="max",
        )
        name = f"drawdown_{window}d"
        stock[name] = stock["model_close"] / trailing_high - 1.0
        add(
            name,
            "drawdown",
            "fraction",
            f"adjusted close relative to trailing {window}-session maximum",
        )

    stock["dollar_volume"] = stock["close"] * stock["volume"]
    stock["log_volume"] = np.log1p(stock["volume"].clip(lower=0))
    stock["log_dollar_volume"] = np.log1p(stock["dollar_volume"].clip(lower=0))
    liquidity_window = int(config["liquidity_window"])
    dvol_mean = _rolling(
        stock,
        "dollar_volume",
        liquidity_window,
        min_periods=5,
        operation="mean",
    )
    dvol_std = _rolling(
        stock,
        "log_dollar_volume",
        liquidity_window,
        min_periods=5,
        operation="std",
    )
    dvol_log_mean = _rolling(
        stock,
        "log_dollar_volume",
        liquidity_window,
        min_periods=5,
        operation="mean",
    )
    stock["relative_dollar_volume_20d"] = stock["dollar_volume"] / dvol_mean
    stock["dollar_volume_z_20d"] = (stock["log_dollar_volume"] - dvol_log_mean) / dvol_std
    stock["amihud_illiquidity_1d"] = np.log1p(
        stock["log_return_1d"].abs() / stock["dollar_volume"].replace(0, np.nan) * 1e9
    )
    stock["amihud_illiquidity_20d"] = _rolling(
        stock,
        "amihud_illiquidity_1d",
        liquidity_window,
        min_periods=5,
        operation="mean",
    )
    add("log_volume", "liquidity", "log_shares", "log(1 + daily share volume)")
    add("log_dollar_volume", "liquidity", "log_usd", "log(1 + close times volume)")
    add(
        "relative_dollar_volume_20d",
        "liquidity",
        "ratio",
        "dollar volume divided by trailing 20-session mean",
    )
    add(
        "dollar_volume_z_20d",
        "liquidity",
        "z_score",
        "log dollar-volume deviation from trailing 20-session mean",
    )
    add(
        "amihud_illiquidity_1d",
        "liquidity",
        "log_proxy",
        "log(1 + absolute return per $1bn dollar volume)",
    )
    add("amihud_illiquidity_20d", "liquidity", "log_proxy", "trailing 20-session mean Amihud proxy")

    market = market_prices.copy()
    market["date"] = pd.to_datetime(market["date"], errors="coerce")
    spy = market[(market["ticker"] == "SPY") & (market["date"].dt.date <= as_of)].copy()
    spy = spy.sort_values("date")
    spy["spy_price"] = spy["adj_close"].where(spy["adj_close"] > 0, spy["close"])
    spy["spy_log_return_1d"] = np.log(spy["spy_price"]).diff()
    spy["spy_realized_volatility_20d"] = spy["spy_log_return_1d"].rolling(
        20, min_periods=10
    ).std() * np.sqrt(TRADING_DAYS)
    stock = (
        stock.merge(
            spy[["date", "spy_log_return_1d", "spy_realized_volatility_20d"]],
            on="date",
            how="left",
            validate="many_to_one",
        )
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
    stock["return_vs_spy_1d"] = stock["log_return_1d"] - stock["spy_log_return_1d"]
    stock["relative_volatility_to_spy_20d"] = (
        stock["realized_volatility_20d"] / stock["spy_realized_volatility_20d"]
    )
    beta_window = int(config["beta_window"])
    beta_min = int(config["beta_min_periods"])
    beta_parts: list[pd.Series] = []
    residual_parts: list[pd.Series] = []
    for _, rows in stock.groupby("ticker", sort=False):
        covariance = (
            rows["log_return_1d"]
            .rolling(beta_window, min_periods=beta_min)
            .cov(rows["spy_log_return_1d"])
        )
        variance = rows["spy_log_return_1d"].rolling(beta_window, min_periods=beta_min).var()
        beta = covariance / variance.replace(0, np.nan)
        residual = rows["log_return_1d"] - beta * rows["spy_log_return_1d"]
        beta_parts.append(beta)
        residual_parts.append(
            residual.rolling(beta_window, min_periods=beta_min).std() * np.sqrt(TRADING_DAYS)
        )
    stock["beta_to_spy_60d"] = pd.concat(beta_parts).sort_index()
    stock["residual_volatility_60d"] = pd.concat(residual_parts).sort_index()
    add(
        "return_vs_spy_1d",
        "market_relative",
        "log_return",
        "stock one-session log return minus SPY",
    )
    add(
        "relative_volatility_to_spy_20d",
        "market_relative",
        "ratio",
        "stock 20-session volatility divided by SPY volatility",
    )
    add(
        "beta_to_spy_60d",
        "market_relative",
        "beta",
        "trailing 60-session covariance with SPY divided by SPY variance",
    )
    add(
        "residual_volatility_60d",
        "market_relative",
        "annualized_log_return_std",
        "trailing volatility after subtracting rolling SPY beta exposure",
    )

    stock["cross_section_return_rank_1d"] = (
        stock.groupby("date")["log_return_1d"].rank(pct=True) * 2.0 - 1.0
    )
    stock["cross_section_momentum_rank"] = (
        stock.groupby("date")["momentum_12_1"].rank(pct=True) * 2.0 - 1.0
    )
    stock["cross_section_liquidity_rank"] = (
        stock.groupby("date")["log_dollar_volume"].rank(pct=True) * 2.0 - 1.0
    )
    add(
        "cross_section_return_rank_1d",
        "cross_section_relative",
        "signed_percentile",
        "same-session return percentile mapped to [-1, 1]",
    )
    add(
        "cross_section_momentum_rank",
        "cross_section_relative",
        "signed_percentile",
        "12-minus-1 momentum percentile mapped to [-1, 1]",
    )
    add(
        "cross_section_liquidity_rank",
        "cross_section_relative",
        "signed_percentile",
        "dollar-volume percentile mapped to [-1, 1]",
    )

    current_grouped = stock.groupby("ticker", sort=False)
    stock["dividend_yield_event"] = pd.to_numeric(stock["dividends"], errors="coerce").fillna(
        0.0
    ) / current_grouped["close"].shift(1).replace(0, np.nan)
    split_flag = pd.to_numeric(stock["stock_splits"], errors="coerce").fillna(0.0).ne(0)
    dividend_flag = pd.to_numeric(stock["dividends"], errors="coerce").fillna(0.0).ne(0)
    stock["split_event_flag"] = split_flag.astype("float64")
    stock["days_since_split_log"] = np.log1p(_days_since_flag(stock, split_flag))
    stock["days_since_dividend_log"] = np.log1p(_days_since_flag(stock, dividend_flag))
    add(
        "dividend_yield_event",
        "corporate_actions",
        "fraction",
        "cash dividend divided by previous raw close",
    )
    add(
        "split_event_flag",
        "corporate_actions",
        "binary",
        "one on an explicit vendor split-action date",
        binary=True,
    )
    add(
        "days_since_split_log",
        "corporate_actions",
        "log_days",
        "log(1 + calendar days since last split)",
    )
    add(
        "days_since_dividend_log",
        "corporate_actions",
        "log_days",
        "log(1 + calendar days since last dividend)",
    )

    stock["price_history_sessions_log"] = np.log1p(
        stock.groupby("ticker", sort=False).cumcount().astype("float64") + 1.0
    )
    add(
        "price_history_sessions_log",
        "availability",
        "log_sessions",
        "log(1 + observed price sessions for this ticker)",
    )

    stock, fundamental_audit = _join_fundamentals(
        stock,
        fundamentals,
        universe,
        as_of=as_of,
        available_lag_days=int(config["fundamentals_available_lag_calendar_days"]),
    )
    for column in ("filed_at", "fund_available_date", "accession", "cik"):
        if column not in stock:
            stock[column] = pd.NaT if column.endswith("_at") or "date" in column else None
    unique_dates = pd.Series(stock["date"].drop_duplicates().sort_values())
    cutoff_map = {
        pd.Timestamp(session): pd.Timestamp(session)
        .tz_localize(NEW_YORK)
        .replace(hour=17, minute=0, second=0, microsecond=0)
        .tz_convert(UTC)
        for session in unique_dates
    }
    availability = stock[
        ["date", "ticker", "cik", "filed_at", "fund_available_date", "accession"]
    ].copy()
    availability["price_available_at"] = availability["date"].map(cutoff_map)
    availability = availability.rename(
        columns={
            "filed_at": "fund_source_filed_date",
            "fund_available_date": "fund_conservative_available_date",
            "accession": "fund_accession",
        }
    )[
        [
            "date",
            "ticker",
            "cik",
            "price_available_at",
            "fund_source_filed_date",
            "fund_conservative_available_date",
            "fund_accession",
        ]
    ]
    fundamental_specs = {
        "fund_log_assets": ("log_usd", "log(1 + latest reported total assets)"),
        "fund_log_revenue": ("signed_log_usd", "signed log(1 + latest reported period revenue)"),
        "fund_revenue_yoy": (
            "fraction",
            "year-over-year revenue change for the same fiscal period",
        ),
        "fund_eps_yoy": (
            "fraction",
            "year-over-year diluted EPS change for the same fiscal period",
        ),
        "fund_share_dilution_yoy": ("fraction", "year-over-year diluted share-count change"),
        "fund_operating_margin": (
            "ratio",
            "operating income divided by absolute revenue in the same filing",
        ),
        "fund_net_margin": ("ratio", "net income divided by absolute revenue in the same filing"),
        "fund_liabilities_to_assets": ("ratio", "reported liabilities divided by assets"),
        "fund_debt_to_assets": (
            "ratio",
            "current plus non-current long-term debt divided by assets",
        ),
        "fund_current_ratio": ("ratio", "current assets divided by current liabilities"),
        "fund_cash_to_assets": ("ratio", "cash and cash equivalents divided by assets"),
        "fund_operating_cashflow_to_assets": (
            "ratio",
            "reported operating cash flow divided by assets",
        ),
        "fund_equity_to_assets": ("ratio", "stockholders equity divided by assets"),
        "fund_eps_diluted_signed_log": (
            "signed_log_usd_per_share",
            "signed log(1 + absolute diluted EPS)",
        ),
        "fund_filing_age_days": ("days", "calendar days from public filing date to session"),
        "fund_update_flag": ("binary", "one on the first session that can use a newly filed state"),
    }
    for name, (units, formula) in fundamental_specs.items():
        if name not in stock:
            stock[name] = np.nan
        add(
            name,
            "fundamentals",
            units,
            formula,
            source_group="fundamentals_state",
            availability="conservative_next_calendar_day_after_sec_filed_at",
            binary=name == "fund_update_flag",
        )

    feature_names = [spec.name for spec in specs]
    output = stock[["date", "ticker", *feature_names]].copy()
    output[feature_names] = output[feature_names].replace([np.inf, -np.inf], np.nan)
    audit = {
        "rows": int(len(output)),
        "entities": int(output["ticker"].nunique()),
        "sessions": int(output["date"].nunique()),
        "start": output["date"].min().date().isoformat(),
        "end": output["date"].max().date().isoformat(),
        "feature_count": len(specs),
        "split_events": int(split_flag.sum()),
        "dividend_events": int(dividend_flag.sum()),
        "fundamentals": fundamental_audit,
    }
    return StockFeatureResult(
        frame=output,
        availability=availability,
        specs=specs,
        audit=audit,
    )
