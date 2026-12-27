"""Verified early-period market inputs; no later-period gate bypass or future data."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import write_json
from .cases import CaseBook, OutcomeBook
from .features import UNAVAILABLE, PricePanel, compile_features
from .formation import freeze_formation
from .qualification import panel_fingerprint
from .schema import digest
from .stock_data import build_panel, file_hash
from .transforms import FittedTransforms, fit_transforms
from .windows import SessionClock

CONFIG = "config/modeling/response_v2/market_pilot.json"
ROSTER = "artifacts/research/response_v2/issuer_2026-11-12/frozen_formation_roster.json"
ETF_SOURCE = "data/processed/prices/market_context.parquet"
PROBES = "data/raw/response_v2/free_source_probes_2026-11-12"
IDENTITIES = {
    "SPY": "https://www.sec.gov/Archives/edgar/data/884394/000119312513025642/d465941d497.htm",
    "TLT": "https://www.ishares.com/us/products/239454/ishares-20-year-treasury-bond-etf",
    "HYG": "https://www.ishares.com/us/products/239565/ishares-iboxx-high-yield-corporate-bond-etf",
    "LQD": "https://www.ishares.com/us/products/239566/ishares-iboxx-investment-grade-corporate-bond-etf",
}


def array_hash(value):
    x = np.ascontiguousarray(value)
    return hashlib.sha256(str((x.dtype, x.shape)).encode() + x.tobytes()).hexdigest()


def feature_fingerprint(features):
    return digest(
        {
            k: array_hash(getattr(features, k))
            for k in (
                "asset_indices",
                "values",
                "available_at",
                "age",
                "context",
                "context_available_at",
                "context_age",
                "raw_returns",
                "raw_factors",
                "segment",
                "issue_times",
                "active",
            )
        }
        | {"source_lag": features.source_lag}
    )


def load_panel(project: Path, protocol: dict, lag: int):
    if lag not in (0, 1) or protocol["end"] != "2018-03-27":
        raise ValueError("Only the explicitly authorized early-period study is admitted")
    roster = freeze_formation(project, project / ROSTER)
    sources = json.loads(
        (project / "data/raw/response_v2/stock_pilot_2026-11-12/primary_sources.json").read_text()
    )
    stocks = build_panel(project, protocol, roster, sources)
    # Arrow filters are applied before conversion to numerical arrays: never load
    # the reserved 2021 records from the multi-year locally retained cache.
    etfs = pd.read_parquet(
        project / ETF_SOURCE,
        filters=[
            ("date", ">=", pd.Timestamp(protocol["warmup_start"])),
            ("date", "<=", pd.Timestamp(protocol["end"])),
            ("ticker", "in", protocol["factor_ids"]),
        ],
    )
    if etfs.date.dt.year.eq(2021).any() or etfs.duplicated(["date", "ticker"]).any():
        raise ValueError("Reserved year or duplicate ETF records")
    etfs["session"] = etfs.date.dt.strftime("%Y-%m-%d")
    t, n = len(stocks.sessions), len(stocks.security_ids)
    prices = np.full((t, n + 4, 5), np.nan)
    prices[:, :n] = stocks.prices
    prices[..., 4] = np.nan
    splits = np.ones((t, n + 4))
    splits[:, :n] = stocks.splits
    comparisons, pinned = [], []
    for k, symbol in enumerate(protocol["factor_ids"]):
        frame = etfs.loc[etfs.ticker.eq(symbol)].set_index("session").reindex(stocks.sessions)
        close = frame.close.to_numpy(float)
        if not np.isfinite(close).all() or np.any(close <= 0):
            raise ValueError("Missing or nonpositive ETF close: " + symbol)
        if not frame.stock_splits.fillna(-1).eq(0).all():
            raise ValueError("ETF split requires separate primary-source reconciliation")
        prices[:, n + k, 3] = close
        path = project / PROBES / f"eastmoney_{symbol}_20180102_20180327.json"
        raw = json.loads(path.read_text())
        independent = (
            pd.DataFrame(
                [v.split(",")[:5] for v in raw["data"]["klines"]],
                columns=["session", "open", "close", "high", "low"],
            )
            .set_index("session")
            .astype(float)
        )
        own = frame.loc[independent.index]
        differences = {
            c: float(np.max(np.abs(own[c].to_numpy(float) - independent[c].to_numpy())))
            for c in ("open", "high", "low", "close")
        }
        if len(independent) != 59 or differences["close"] > 0.0001:
            raise ValueError("Independent raw-close basis check failed: " + symbol)
        pinned.append({"file": str(path.relative_to(project)), "sha256": file_hash(path)})
        comparisons.append(
            {
                "symbol": symbol,
                "sessions": t,
                "start": stocks.sessions[0],
                "end": stocks.sessions[-1],
                "missing_closes": 0,
                "cache_reported_splits": 0,
                "independent_quote_count": len(independent),
                "independent_max_absolute_difference": differences,
                "admitted_fields": ["close"],
                "retrieved_at": sorted(frame.retrieved_at.unique().tolist()),
                "primary_identity": IDENTITIES[symbol],
            }
        )
    clock = SessionClock()
    times = np.asarray(
        [pd.Timestamp(clock.issue(clock.shift(day, lag))).value for day in stocks.sessions],
        dtype=np.int64,
    )
    availability = np.broadcast_to(times[:, None], (t, n + 4)).copy()
    availability[~np.isfinite(prices[..., 3])] = UNAVAILABLE
    panel = PricePanel(
        stocks.sessions,
        (*stocks.security_ids, *protocol["factor_ids"]),
        (*stocks.issuer_ids, *("PROXY_" + v for v in protocol["factor_ids"])),
        prices,
        splits,
        availability,
        "retrospective",
        stocks.actions,
        {key: int(times[key[0]]) for key in stocks.actions},
    )
    audit = {
        "status": "qualified_for_retrospective_early_period_comparison",
        "source_lag_sessions": lag,
        "stocks": stocks.source_contract,
        "etf_file": ETF_SOURCE,
        "etf_sha256": file_hash(project / ETF_SOURCE),
        "etf_rows_loaded": len(etfs),
        "independent_sources": pinned,
        "etfs": comparisons,
        "rights_scope": "Existing locally retained local cache, private retrospective research only; "
        "no new automated Yahoo collection, redistribution, or cloud permission inferred",
        "limitations": [
            "Final-vintage data, assumed availability; not a historical vendor publication archive",
            "2018 independent close cross-check is not a complete vendor-wide revision audit",
            "No ETF splits reported in the admitted prefix; observed cache metadata only",
            "Ordinary ETF and company dividends excluded from capital-return targets",
            "ETF intraday fields disagree between feeds; only raw closes admitted",
            "Original later-period full-study gate remains unpassed",
        ],
        "numeric_reserved_2021_loaded": False,
    }
    return panel, stocks, audit


class MarketCaseBook(CaseBook):
    """Input-only serving object with explicit feed lag and original-security life."""

    def __init__(self, *args, active, source_lag, **kwargs):
        self.active = np.asarray(active, dtype=bool).copy()
        self.source_lag = int(source_lag)
        super().__init__(*args, **kwargs)
        self.history = lru_cache(maxsize=2048)(self.history.__wrapped__)

    def present(self, issue):
        known = issue - self.source_lag
        if known < 0:
            return np.zeros_like(self.fit_assets)
        f = self.features
        close = f.panel.prices[known, f.asset_indices, 3]
        admitted = f.panel.available_at[known, f.asset_indices] <= f.issue_times[issue]
        result = np.isfinite(close) & (close > 0) & admitted & self.active[issue]
        result &= self.history(issue)["mask"][..., 0].sum(1) >= 63
        if len(f.recent_factor_history(issue)) < 60:
            result[:] = False
        return result


def prepare(project: Path, output: Path, lag: int):
    protocol = json.loads((project / CONFIG).read_text())
    panel, stocks, audit = load_panel(project, protocol, lag)
    features = compile_features(
        panel, stocks.security_ids, tuple(protocol["factor_ids"]), stocks.fit_names, SessionClock()
    )
    features.source_lag, features.active = lag, stocks.active
    transform_file = output / "inputs/fit_transforms.json"
    if transform_file.exists():
        transforms = FittedTransforms.from_dict(json.loads(transform_file.read_text()))
    else:
        transforms = fit_transforms(
            features,
            stocks.fit_names,
            SessionClock(),
            formation=protocol["formation"],
            through=protocol["fit_through"],
        )
        write_json(transform_file, transforms.to_dict(), immutable=True)
    cases = MarketCaseBook(
        features,
        transforms,
        stocks.fit_names,
        formation=protocol["formation"],
        active=stocks.active,
        source_lag=lag,
    )
    contract = {
        "evidence": "retrospective",
        "qualification_kind": "market_response_pilot",
        "protocol_file": CONFIG,
        "protocol_sha256": file_hash(project / CONFIG),
        "source_lag": lag,
        "source_audit_hash": digest(audit),
        "panel_fingerprint": panel_fingerprint(panel),
        "feature_fingerprint": feature_fingerprint(features),
        "active_sha256": array_hash(stocks.active),
        "fit_permissions_sha256": array_hash(stocks.fit_names),
        "transforms_hash": transforms.content_hash,
    }
    write_json(output / "data_contract.json", contract, immutable=True)
    write_json(output / "data_gate.json", audit, immutable=True)
    write_json(output / "protocol.json", protocol, immutable=True)
    return cases, OutcomeBook(cases), contract, protocol


def authorize_market_fit(cases, data_contract, project):
    """Rebuild actual sources and fitted units; a caller's flag cannot admit data."""
    if data_contract.get("protocol_file") != CONFIG:
        raise ValueError("Unrecognized market-pilot protocol")
    protocol = json.loads((project / CONFIG).read_text())
    if file_hash(project / CONFIG) != data_contract["protocol_sha256"]:
        raise ValueError("Market-pilot protocol changed")
    panel, stocks, audit = load_panel(project, protocol, data_contract["source_lag"])
    if (
        not isinstance(cases, MarketCaseBook)
        or cases.source_lag != data_contract["source_lag"]
        or digest(audit) != data_contract["source_audit_hash"]
        or panel_fingerprint(panel) != data_contract["panel_fingerprint"]
        or panel_fingerprint(cases.features.panel) != panel_fingerprint(panel)
        or not np.array_equal(cases.fit_assets, stocks.fit_names)
        or not np.array_equal(cases.active, stocks.active)
    ):
        raise ValueError("Market-pilot sources, arrays or permissions differ")
    features = compile_features(
        panel, stocks.security_ids, tuple(protocol["factor_ids"]), stocks.fit_names, SessionClock()
    )
    features.source_lag, features.active = data_contract["source_lag"], stocks.active
    if (
        feature_fingerprint(features) != data_contract["feature_fingerprint"]
        or feature_fingerprint(cases.features) != feature_fingerprint(features)
        or array_hash(stocks.active) != data_contract["active_sha256"]
        or array_hash(stocks.fit_names) != data_contract["fit_permissions_sha256"]
        or cases.formation != protocol["formation"]
    ):
        raise ValueError("Market-pilot features or chronology differ")
    transforms = fit_transforms(
        features,
        stocks.fit_names,
        SessionClock(),
        formation=protocol["formation"],
        through=protocol["fit_through"],
    )
    if (
        transforms.content_hash != cases.transforms.content_hash
        or transforms.content_hash != data_contract["transforms_hash"]
    ):
        raise ValueError("Market-pilot fitted units differ from verified fit-only inputs")
