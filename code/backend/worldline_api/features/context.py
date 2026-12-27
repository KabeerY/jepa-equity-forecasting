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
TICKER_NAMES = {
    "SPY": "spy",
    "QQQ": "qqq",
    "IWM": "iwm",
    "DIA": "dia",
    "XLK": "xlk",
    "XLF": "xlf",
    "XLV": "xlv",
    "XLY": "xly",
    "XLP": "xlp",
    "XLE": "xle",
    "XLI": "xli",
    "XLB": "xlb",
    "XLU": "xlu",
    "XLRE": "xlre",
    "XLC": "xlc",
    "DX-Y.NYB": "dollar",
    "CL=F": "oil",
    "GLD": "gold",
    "TLT": "tlt",
    "HYG": "hyg",
    "LQD": "lqd",
    "^VIX": "vix",
    "^VIX3M": "vix3m",
}


@dataclass(frozen=True, slots=True)
class ContextFeatureResult:
    frame: pd.DataFrame
    availability: pd.DataFrame
    specs: list[FeatureSpec]
    audit: dict[str, object]


def _robust_cross_sectional_dispersion(values: pd.Series) -> float:
    observed = pd.to_numeric(values, errors="coerce").dropna()
    if observed.empty:
        return float("nan")
    median = observed.median()
    return float((observed - median).abs().median() * 1.4826)


def _decision_cutoffs(sessions: pd.Series) -> pd.Series:
    return sessions.map(
        lambda value: pd.Timestamp(value)
        .tz_localize(NEW_YORK)
        .replace(hour=17, minute=0, second=0, microsecond=0)
        .tz_convert(UTC)
    )


def _asset_frame(
    market_prices: pd.DataFrame,
    ticker: str,
    sessions: pd.DatetimeIndex,
) -> pd.DataFrame:
    rows = market_prices[market_prices["ticker"] == ticker].copy()
    rows["date"] = pd.to_datetime(rows["date"], errors="coerce")
    rows = rows.dropna(subset=["date"]).drop_duplicates("date", keep="last").set_index("date")
    rows = rows.reindex(sessions)
    price = pd.to_numeric(rows["adj_close"], errors="coerce").where(
        pd.to_numeric(rows["adj_close"], errors="coerce") > 0,
        pd.to_numeric(rows["close"], errors="coerce"),
    )
    result = pd.DataFrame(index=sessions)
    result["level"] = price
    log_price = np.log(price.where(price > 0))
    signed_log_price = np.arcsinh(price)
    for horizon in (1, 5, 20):
        result[f"return_{horizon}d"] = log_price.diff(horizon)
        result[f"signed_change_{horizon}d"] = signed_log_price.diff(horizon)
    result["realized_volatility_20d"] = result["return_1d"].rolling(
        20, min_periods=10
    ).std() * np.sqrt(TRADING_DAYS)
    result["realized_signed_change_volatility_20d"] = result["signed_change_1d"].rolling(
        20, min_periods=10
    ).std() * np.sqrt(TRADING_DAYS)
    result["drawdown_20d"] = price / price.rolling(20, min_periods=5).max() - 1.0
    return result


def _join_macro(
    context: pd.DataFrame,
    macro: pd.DataFrame,
    series_id: str,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    rows = macro[macro["series_id"] == series_id].copy()
    if rows.empty:
        empty = pd.Series(np.nan, index=context.index, dtype="float64")
        empty_datetime = pd.Series(pd.NaT, index=context.index, dtype="datetime64[ns, UTC]")
        empty_date = pd.Series(pd.NaT, index=context.index, dtype="datetime64[ns]")
        return empty, empty.copy(), empty_datetime, empty_date
    rows["available_at"] = pd.to_datetime(rows["available_at"], utc=True, errors="coerce")
    rows["date"] = pd.to_datetime(rows["date"], errors="coerce")
    rows["value"] = pd.to_numeric(rows["value"], errors="coerce")
    rows = (
        rows.dropna(subset=["available_at"])
        .sort_values(["available_at", "date"])
        .drop_duplicates("available_at", keep="last")
    )
    left = context[["decision_cutoff"]].reset_index().sort_values("decision_cutoff")
    right = rows[["available_at", "date", "value"]].rename(columns={"date": "observation_date"})
    joined = pd.merge_asof(
        left,
        right,
        left_on="decision_cutoff",
        right_on="available_at",
        direction="backward",
        allow_exact_matches=True,
    ).set_index("date")
    values = joined["value"].reindex(context.index).astype("float64")
    ages = (
        (joined.index.to_series() - joined["observation_date"])
        .dt.days.reindex(context.index)
        .astype("float64")
    )
    available_at = joined["available_at"].reindex(context.index)
    observation_date = joined["observation_date"].reindex(context.index)
    return values, ages, available_at, observation_date


def _event_frame(
    context: pd.DataFrame,
    events: pd.DataFrame,
    event_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    output = pd.DataFrame(index=context.index)
    availability = pd.DataFrame(index=context.index)
    availability["event_available_at"] = pd.Series(
        pd.NaT,
        index=context.index,
        dtype="datetime64[ns, UTC]",
    )
    output["event_present"] = 0.0
    output["event_count"] = 0.0
    output["event_scheduled"] = 0.0
    output["event_unscheduled"] = 0.0
    output["event_press_conference"] = 0.0
    output["event_sep"] = 0.0
    for column in event_columns:
        output[f"event_{column}"] = 0.0
    output["event_rate_magnitude"] = 0.0
    output["event_risk_magnitude"] = 0.0

    if events.empty:
        return (
            output,
            availability,
            {"source_events": 0, "mapped_events": 0, "event_sessions": 0},
        )
    source = events.copy()
    source["event_time_utc"] = pd.to_datetime(source["event_time_utc"], utc=True, errors="coerce")
    source = source.dropna(subset=["event_time_utc"]).sort_values("event_time_utc")
    first_session_start = context.index[0].tz_localize(NEW_YORK).tz_convert(UTC)
    source = source[source["event_time_utc"] >= first_session_start]
    cutoffs = context["decision_cutoff"].astype("int64").to_numpy()
    positions = np.searchsorted(
        cutoffs,
        source["event_time_utc"].astype("int64").to_numpy(),
        side="left",
    )
    source = source.assign(_position=positions)
    source = source[source["_position"] < len(context)].copy()
    if source.empty:
        return (
            output,
            availability,
            {
                "source_events": int(len(events)),
                "mapped_events": 0,
                "event_sessions": 0,
            },
        )
    source["mapped_session"] = context.index[source["_position"].to_numpy()]
    grouped = source.groupby("mapped_session", sort=True)
    output.loc[grouped.size().index, "event_present"] = 1.0
    output.loc[grouped.size().index, "event_count"] = grouped.size().astype(float)
    event_available_at = grouped["event_time_utc"].max()
    availability.loc[event_available_at.index, "event_available_at"] = event_available_at
    output.loc[grouped.size().index, "event_unscheduled"] = grouped["unscheduled"].max()
    output.loc[grouped.size().index, "event_press_conference"] = grouped["pc"].max()
    output.loc[grouped.size().index, "event_sep"] = grouped["sep"].max()
    output.loc[grouped.size().index, "event_scheduled"] = 1.0 - grouped["unscheduled"].max().clip(
        0, 1
    )
    for column in event_columns:
        numeric = pd.to_numeric(source[column], errors="coerce")
        source[column] = numeric
        aggregated = source.groupby("mapped_session")[column].sum(min_count=1)
        output.loc[aggregated.index, f"event_{column}"] = aggregated

    rate_columns = [
        f"event_{name}"
        for name in ("mp1", "mp2", "ff1", "ust2y", "ust10y")
        if f"event_{name}" in output
    ]
    risk_columns = [f"event_{name}" for name in ("sp500", "dxy") if f"event_{name}" in output]
    event_rows = output["event_present"].eq(1)
    output.loc[event_rows, "event_rate_magnitude"] = np.sqrt(
        output.loc[event_rows, rate_columns].pow(2).sum(axis=1, min_count=1)
    )
    output.loc[event_rows, "event_risk_magnitude"] = np.sqrt(
        output.loc[event_rows, risk_columns].pow(2).sum(axis=1, min_count=1)
    )
    return (
        output,
        availability,
        {
            "source_events": int(len(events)),
            "mapped_events": int(len(source)),
            "event_sessions": int(source["mapped_session"].nunique()),
            "first_mapped_session": source["mapped_session"].min().date().isoformat(),
            "last_mapped_session": source["mapped_session"].max().date().isoformat(),
        },
    )


def build_context_features(
    market_prices: pd.DataFrame,
    macro: pd.DataFrame,
    events: pd.DataFrame,
    stock_features: pd.DataFrame,
    *,
    as_of: date,
    config: dict[str, object],
    universe_size: int,
) -> ContextFeatureResult:
    market = market_prices.copy()
    market["date"] = pd.to_datetime(market["date"], errors="coerce")
    market = market[market["date"].notna() & (market["date"].dt.date <= as_of)].copy()
    spy_dates = market.loc[market["ticker"] == "SPY", "date"].drop_duplicates().sort_values()
    sessions = pd.DatetimeIndex(spy_dates)
    if sessions.empty:
        raise ValueError("SPY sessions are required to build context features")
    context = pd.DataFrame(index=sessions)
    context.index.name = "date"
    context["decision_cutoff"] = _decision_cutoffs(pd.Series(sessions, index=sessions))
    availability = pd.DataFrame(index=sessions)
    availability.index.name = "date"
    availability["decision_cutoff"] = context["decision_cutoff"]
    availability["market_features_available_at"] = context["decision_cutoff"]
    specs: list[FeatureSpec] = []

    def add(
        name: str,
        family: str,
        units: str,
        formula: str,
        *,
        source_group: str = "market_state",
        availability: str = "same_completed_session",
        binary: bool = False,
        fit_population: str = "all_observed",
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
                fit_population=fit_population,  # type: ignore[arg-type]
            )
        )

    asset_cache: dict[str, pd.DataFrame] = {}

    def asset(ticker: str) -> pd.DataFrame:
        if ticker not in asset_cache:
            asset_cache[ticker] = _asset_frame(market, ticker, sessions)
        return asset_cache[ticker]

    broad_tickers = [str(value) for value in config["broad_tickers"]]
    for ticker in broad_tickers:
        prefix = TICKER_NAMES[ticker]
        rows = asset(ticker)
        for horizon in (1, 5, 20):
            name = f"{prefix}_log_return_{horizon}d"
            context[name] = rows[f"return_{horizon}d"]
            add(
                name,
                "broad_market",
                "log_return",
                f"{ticker} trailing {horizon}-session log return",
            )
        name = f"{prefix}_realized_volatility_20d"
        context[name] = rows["realized_volatility_20d"]
        add(
            name,
            "broad_market",
            "annualized_log_return_std",
            f"{ticker} trailing 20-session realized volatility",
        )
        name = f"{prefix}_drawdown_20d"
        context[name] = rows["drawdown_20d"]
        add(
            name, "broad_market", "fraction", f"{ticker} close relative to trailing 20-session high"
        )
    for ticker in ("QQQ", "IWM", "DIA"):
        prefix = TICKER_NAMES[ticker]
        name = f"{prefix}_relative_to_spy_20d"
        context[name] = asset(ticker)["return_20d"] - asset("SPY")["return_20d"]
        add(name, "broad_market", "log_return_difference", f"{ticker} 20-session return minus SPY")

    sector_tickers = [str(value) for value in config["sector_tickers"]]
    sector_one_day = pd.DataFrame(index=sessions)
    sector_relative_20 = pd.DataFrame(index=sessions)
    for ticker in sector_tickers:
        prefix = TICKER_NAMES[ticker]
        rows = asset(ticker)
        sector_one_day[prefix] = rows["return_1d"]
        sector_relative_20[prefix] = rows["return_20d"] - asset("SPY")["return_20d"]
        for horizon in (1, 20):
            name = f"{prefix}_relative_to_spy_{horizon}d"
            context[name] = rows[f"return_{horizon}d"] - asset("SPY")[f"return_{horizon}d"]
            add(
                name,
                "sector_state",
                "log_return_difference",
                f"{ticker} return minus SPY over {horizon} sessions",
            )
    context["sector_median_return_1d"] = sector_one_day.median(axis=1)
    context["sector_dispersion_1d"] = sector_one_day.std(axis=1)
    context["sector_positive_fraction_1d"] = sector_one_day.gt(0).sum(
        axis=1
    ) / sector_one_day.notna().sum(axis=1).replace(0, np.nan)
    context["sector_relative_dispersion_20d"] = sector_relative_20.std(axis=1)
    context["sector_rotation_velocity_5d"] = (
        sector_relative_20.diff().abs().median(axis=1).rolling(5, min_periods=3).mean()
    )
    add(
        "sector_median_return_1d",
        "sector_state",
        "log_return",
        "cross-sector median one-session return",
    )
    add(
        "sector_dispersion_1d",
        "sector_state",
        "log_return_std",
        "cross-sector one-session return dispersion",
    )
    add(
        "sector_positive_fraction_1d",
        "sector_state",
        "fraction",
        "fraction of observed sector ETFs with positive one-session return",
    )
    add(
        "sector_relative_dispersion_20d",
        "sector_state",
        "log_return_std",
        "dispersion of sector 20-session returns relative to SPY",
    )
    add(
        "sector_rotation_velocity_5d",
        "sector_state",
        "log_return_change",
        "five-session mean absolute change in sector relative-strength states",
    )

    vix = asset("^VIX")
    vix3m = asset("^VIX3M")
    context["vix_log_level"] = np.log(vix["level"])
    context["vix3m_log_level"] = np.log(vix3m["level"])
    for horizon in (1, 5, 20):
        context[f"vix_log_change_{horizon}d"] = vix[f"return_{horizon}d"]
        add(
            f"vix_log_change_{horizon}d",
            "volatility_context",
            "log_change",
            f"VIX trailing {horizon}-session log change",
            source_group="volatility_state",
        )
    context["vix3m_log_change_5d"] = vix3m["return_5d"]
    context["vix_term_log_ratio"] = np.log(vix["level"] / vix3m["level"])
    context["vix_term_slope"] = (vix3m["level"] - vix["level"]) / vix3m["level"]
    add(
        "vix_log_level",
        "volatility_context",
        "log_index_points",
        "log VIX close",
        source_group="volatility_state",
    )
    add(
        "vix3m_log_level",
        "volatility_context",
        "log_index_points",
        "log VIX3M close",
        source_group="volatility_state",
    )
    add(
        "vix3m_log_change_5d",
        "volatility_context",
        "log_change",
        "VIX3M five-session log change",
        source_group="volatility_state",
    )
    add(
        "vix_term_log_ratio",
        "volatility_context",
        "log_ratio",
        "log(VIX/VIX3M)",
        source_group="volatility_state",
    )
    add(
        "vix_term_slope",
        "volatility_context",
        "ratio",
        "(VIX3M - VIX) / VIX3M",
        source_group="volatility_state",
    )

    for ticker in [str(value) for value in config["cross_asset_tickers"]]:
        prefix = TICKER_NAMES[ticker]
        rows = asset(ticker)
        value_prefix = "signed_change" if ticker == "CL=F" else "return"
        name_suffix = "signed_log_change" if ticker == "CL=F" else "log_return"
        for horizon in (1, 5, 20):
            name = f"{prefix}_{name_suffix}_{horizon}d"
            context[name] = rows[f"{value_prefix}_{horizon}d"]
            add(
                name,
                "cross_asset",
                "signed_log_change" if ticker == "CL=F" else "log_return",
                (
                    f"{ticker} trailing {horizon}-session "
                    + (
                        "asinh price change, valid through negative futures prices"
                        if ticker == "CL=F"
                        else "log return"
                    )
                ),
            )
        name = f"{prefix}_realized_volatility_20d"
        context[name] = rows[
            "realized_signed_change_volatility_20d"
            if ticker == "CL=F"
            else "realized_volatility_20d"
        ]
        add(
            name,
            "cross_asset",
            (
                "annualized_signed_log_change_std"
                if ticker == "CL=F"
                else "annualized_log_return_std"
            ),
            f"{ticker} 20-session realized change volatility",
        )

    for ticker in [str(value) for value in config["credit_tickers"]]:
        prefix = TICKER_NAMES[ticker]
        rows = asset(ticker)
        for horizon in (1, 20):
            name = f"{prefix}_log_return_{horizon}d"
            context[name] = rows[f"return_{horizon}d"]
            add(
                name,
                "credit_proxy",
                "log_return",
                f"{ticker} trailing {horizon}-session log return",
                source_group="stress_state",
            )
        name = f"{prefix}_realized_volatility_20d"
        context[name] = rows["realized_volatility_20d"]
        add(
            name,
            "credit_proxy",
            "annualized_log_return_std",
            f"{ticker} 20-session realized volatility",
            source_group="stress_state",
        )
    for horizon in (1, 20):
        name = f"hyg_minus_lqd_return_{horizon}d"
        context[name] = asset("HYG")[f"return_{horizon}d"] - asset("LQD")[f"return_{horizon}d"]
        add(
            name,
            "credit_proxy",
            "log_return_difference",
            f"HYG return minus LQD return over {horizon} sessions",
            source_group="stress_state",
        )
    context["hyg_minus_lqd_relative_volatility_20d"] = (
        asset("HYG")["realized_volatility_20d"] - asset("LQD")["realized_volatility_20d"]
    )
    add(
        "hyg_minus_lqd_relative_volatility_20d",
        "credit_proxy",
        "annualized_volatility_difference",
        "HYG realized volatility minus LQD; a proxy, not an OAS",
        source_group="stress_state",
    )

    macro_series = {
        "treasury_2y": ("rates_state", True),
        "treasury_10y": ("rates_state", True),
        "treasury_10y_real": ("rates_state", True),
        "fed_funds_effective": ("rates_state", True),
        "ofr_fsi": ("stress_state", True),
        "ofr_fsi_credit": ("stress_state", False),
        "ofr_fsi_equity_valuation": ("stress_state", False),
        "ofr_fsi_funding": ("stress_state", False),
        "ofr_fsi_safe_assets": ("stress_state", False),
        "ofr_fsi_volatility": ("stress_state", False),
    }
    macro_columns: dict[str, pd.Series] = {}
    for series_id, (source_group, include_change) in macro_series.items():
        values, ages, available_at, observation_date = _join_macro(context, macro, series_id)
        availability[f"{series_id}_available_at"] = available_at
        availability[f"{series_id}_observation_date"] = observation_date
        macro_columns[series_id] = values
        add(
            series_id,
            "macro_context",
            "source_units",
            f"latest {series_id} value whose available_at is no later than the decision cutoff",
            source_group=source_group,
            availability="source_available_at_no_later_than_session_cutoff",
        )
        if include_change:
            name = f"{series_id}_change_5d"
            macro_columns[name] = values.diff(5)
            add(
                name,
                "macro_context",
                "source_unit_change",
                f"five-session change in availability-aligned {series_id}",
                source_group=source_group,
                availability="source_available_at_no_later_than_session_cutoff",
            )
            age_name = f"{series_id}_age_log_days"
            macro_columns[age_name] = np.log1p(ages.clip(lower=0))
            add(
                age_name,
                "macro_availability",
                "log_days",
                f"log(1 + age of the {series_id} observation at decision time)",
                source_group=source_group,
                availability="source_available_at_no_later_than_session_cutoff",
            )

    derived_macro = {
        "treasury_10y_minus_2y": (macro_columns["treasury_10y"] - macro_columns["treasury_2y"]),
        "nominal_10y_minus_real_10y": (
            macro_columns["treasury_10y"] - macro_columns["treasury_10y_real"]
        ),
        "treasury_2y_minus_effr": (
            macro_columns["treasury_2y"] - macro_columns["fed_funds_effective"]
        ),
    }
    for name, values in derived_macro.items():
        macro_columns[name] = values
        macro_columns[f"{name}_change_5d"] = values.diff(5)
        add(
            name,
            "rates_derived",
            "percentage_points",
            f"availability-aligned {name.replace('_', ' ')}",
            source_group="rates_state",
            availability="all_components_available_by_session_cutoff",
        )
        add(
            f"{name}_change_5d",
            "rates_derived",
            "percentage_point_change",
            f"five-session change in {name}",
            source_group="rates_state",
            availability="all_components_available_by_session_cutoff",
        )
    context = pd.concat([context, pd.DataFrame(macro_columns, index=sessions)], axis=1)

    stock = stock_features.copy()
    stock["date"] = pd.to_datetime(stock["date"], errors="coerce")
    by_date = stock.groupby("date", sort=True)
    observed = by_date["log_return_1d"].count().reindex(sessions)
    positive = by_date["log_return_1d"].apply(lambda values: values.gt(0).sum()).reindex(sessions)
    negative = by_date["log_return_1d"].apply(lambda values: values.lt(0).sum()).reindex(sessions)
    panel_columns = {
        "panel_breadth_positive": positive / observed.replace(0, np.nan),
        "panel_downside_fraction": negative / observed.replace(0, np.nan),
        "panel_median_return_1d": by_date["log_return_1d"].median().reindex(sessions),
        "panel_return_dispersion_1d": by_date["log_return_1d"].std().reindex(sessions),
        "panel_robust_dispersion_1d": (
            by_date["log_return_1d"].apply(_robust_cross_sectional_dispersion).reindex(sessions)
        ),
        "panel_coverage_fraction": observed / float(universe_size),
        "panel_unusual_volume_fraction": (
            by_date["relative_dollar_volume_20d"]
            .apply(lambda values: values.gt(2.0).sum() / max(values.notna().sum(), 1))
            .reindex(sessions)
        ),
    }
    context = pd.concat([context, pd.DataFrame(panel_columns, index=sessions)], axis=1)
    for name, formula in {
        "panel_breadth_positive": "fraction of observed current-panel stocks with positive return",
        "panel_downside_fraction": "fraction of observed current-panel stocks with negative return",
        "panel_median_return_1d": "median current-panel one-session return",
        "panel_return_dispersion_1d": "standard deviation of current-panel one-session returns",
        "panel_robust_dispersion_1d": "MAD-based dispersion of current-panel one-session returns",
        "panel_coverage_fraction": (
            "observed stock returns divided by current snapshot universe size"
        ),
        "panel_unusual_volume_fraction": (
            "fraction of observed stocks above two times trailing dollar volume"
        ),
    }.items():
        add(
            name,
            "prototype_cross_section",
            "fraction" if "fraction" in name or "breadth" in name else "log_return",
            formula,
            source_group="cross_section_state",
            availability="same_completed_session_current_constituent_prototype",
        )

    event_columns = [str(value) for value in config["event_columns"]]
    event_values, event_availability, event_audit = _event_frame(context, events, event_columns)
    context = context.join(event_values)
    availability = availability.join(event_availability)
    event_binary = {
        "event_present",
        "event_count",
        "event_scheduled",
        "event_unscheduled",
        "event_press_conference",
        "event_sep",
    }
    for name in event_values.columns:
        add(
            name,
            "event_impulse",
            "binary" if name in event_binary else "source_units",
            (
                f"SF Fed USMPD {name.replace('_', ' ')} mapped to the first "
                "session cutoff after the event timestamp"
            ),
            source_group="event_impulse",
            availability="after_event_timestamp_and_before_session_decision_cutoff",
            binary=name in event_binary,
            fit_population="all_observed" if name in event_binary else "event_rows",
        )

    feature_names = [spec.name for spec in specs]
    output = context.reset_index()[["date", *feature_names]].copy()
    output[feature_names] = output[feature_names].replace([np.inf, -np.inf], np.nan)
    audit = {
        "rows": int(len(output)),
        "sessions": int(output["date"].nunique()),
        "start": output["date"].min().date().isoformat(),
        "end": output["date"].max().date().isoformat(),
        "feature_count": len(specs),
        "market_tickers_requested": int(len(asset_cache)),
        "macro_series": int(len(macro_series)),
        "events": event_audit,
        "cross_section_universe_mode": "current_constituent_prototype",
    }
    return ContextFeatureResult(
        frame=output,
        availability=availability.reset_index(),
        specs=specs,
        audit=audit,
    )
