"""The separately authorized, factor-free WIKI-period financial pilot.

Raw quotes, original-security lifecycles and each scored horizon remain explicit.
The full-period financial qualification contract is not bypassed by this adapter.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import digest
from .windows import (
    CapitalStep,
    ClaimMark,
    DistributedClaim,
    SessionClock,
    capital_endpoint,
    capital_path,
)

HORIZONS = (1, 5, 20)
EXIT_DATES = {"DTV": "2015-07-24", "PCP": "2016-01-29", "MEG": "2014-12-19", "LMCA": "2016-04-18"}


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class StockPanel:
    sessions: tuple[str, ...]
    security_ids: tuple[str, ...]
    issuer_ids: tuple[str, ...]
    symbols: tuple[str, ...]
    prices: np.ndarray
    splits: np.ndarray
    fit_names: np.ndarray
    active: np.ndarray
    actions: dict
    source_contract: dict

    def __post_init__(self):
        self.units = np.cumprod(self.splits, axis=0)
        self.event_dates = [
            sorted(t for t, m in self.actions if m == n) for n in range(len(self.symbols))
        ]

    def value(self, start: int, end: int, n: int, *, daily: bool = False):
        if not 0 <= start <= end < len(self.sessions):
            raise ValueError("outside_archive")
        reference = self.prices[start, n, 3]
        if not np.isfinite(reference) or reference <= 0:
            raise ValueError("missing_start_quote")
        if start == end:
            return np.empty(0) if daily else reference
        events = self.event_dates[n]
        complex_interval = np.searchsorted(events, end, side="right") > np.searchsorted(
            events, start, side="right"
        )
        if not complex_interval:
            wealth = self.prices[start + 1 : end + 1, n, 3] * (
                self.units[start + 1 : end + 1, n] / self.units[start, n]
            )
            checked = wealth if daily else wealth[-1:]
            if not np.isfinite(checked).all() or np.any(checked <= 0):
                raise ValueError("missing_daily_quote" if daily else "missing_endpoint_quote")
            return wealth if daily else float(wealth[-1])
        children = sorted(
            {
                c.security_id
                for t in events
                if start < t <= end
                for c in self.actions[t, n].distributions
            }
        )
        steps = []
        for t in range(start + 1, end + 1):
            quote = self.prices[t, n, 3]
            base = self.actions.get((t, n), CapitalStep(None))
            step = replace(
                base,
                close=float(quote) if np.isfinite(quote) else None,
                split_ratio=float(self.splits[t, n]),
                claim_marks=tuple(ClaimMark(child, None) for child in children),
            )
            steps.append(step)
        return capital_path(reference, steps) if daily else capital_endpoint(reference, steps)

    def payoff(self, start: int, end: int, n: int) -> float:
        return self.value(start, end, n) / self.prices[start, n, 3] - 1

    def path_returns(self, start: int, end: int, n: int) -> np.ndarray:
        wealth = self.value(start, end, n, daily=True)
        previous = np.r_[self.prices[start, n, 3], wealth[:-1]]
        return np.divide(wealth - previous, previous, out=np.zeros_like(wealth), where=previous > 0)


def build_panel(project: Path, protocol: dict, roster: dict, sources: dict) -> StockPanel:
    raw = project / "data/raw/response_v2/wiki_archive"
    config = project / "config/modeling/response_v2/wiki_archive.json"
    import json

    archive_config = json.loads(config.read_text())
    assert file_hash(raw / "quandl_wiki_prices.zip") == archive_config["archive_sha256"]
    assert (
        file_hash(raw / "original_publisher_notice.html")
        == archive_config["publisher_notice_sha256"]
    )
    frame = pd.read_parquet(
        raw / "candidate_histories_2010_2018_audit_only.parquet",
        filters=[("date", ">=", protocol["warmup_start"]), ("date", "<=", protocol["end"])],
    )
    claims = {row["security_id"]: row for row in roster["claims"]}
    selected = [claims[name] for name in roster["selected_security_ids"]]
    security_ids = tuple(row["security_id"] for row in selected)
    symbols = tuple(row["formation_ticker"] for row in selected)
    issuer_ids = tuple(row["issuer_id"] for row in selected)
    clock = SessionClock()
    sessions = tuple(clock.span(protocol["warmup_start"], protocol["end"]))
    assert all(day[:4] != "2021" for day in sessions)
    shape = len(sessions), len(selected)
    prices = np.full((*shape, 5), np.nan)
    splits = np.ones(shape)
    active = np.ones(shape, dtype=bool)
    rejected, actions, input_rows = [], {}, []
    for n, symbol in enumerate(symbols):
        source_symbol = "GHC" if symbol == "WPO" else symbol
        rows = frame.loc[frame.ticker == source_symbol].copy()
        if symbol in EXIT_DATES:
            exit_day = EXIT_DATES[symbol]
            after = rows.loc[rows.date > exit_day]
            rejected.extend(
                {"symbol": symbol, "date": day, "reason": "post_original_security_exit"}
                for day in after.date
            )
            rows = rows.loc[rows.date <= exit_day]
            active[:, n] = np.asarray(sessions) < exit_day
        if rows.date.duplicated().any():
            raise ValueError("Duplicate source dates: " + symbol)
        aligned = rows.set_index("date").reindex(sessions)
        prices[:, n] = aligned[["open", "high", "low", "close", "volume"]].to_numpy(float)
        observed_split = aligned.split_ratio.to_numpy(float)
        splits[:, n] = np.where(np.isfinite(observed_split), observed_split, 1)
        bad = np.isfinite(prices[:, n, 3]) & (
            (prices[:, n, :4] <= 0).any(1)
            | (prices[:, n, 1] < prices[:, n, [0, 2, 3]].max(1))
            | (prices[:, n, 2] > prices[:, n, [0, 1, 3]].min(1))
        )
        for t in np.flatnonzero(bad):
            rejected.append({"symbol": symbol, "date": sessions[t], "reason": "invalid_raw_OHLC"})
        prices[bad, n] = np.nan
        input_rows.append(
            {
                "symbol": symbol,
                "source_symbol": source_symbol,
                "source_rows": len(rows),
                "invalid_OHLC_rows": int(bad.sum()),
                "exit": EXIT_DATES.get(symbol),
            }
        )
    name_index = {name: n for n, name in enumerate(symbols)}

    def action(symbol, day, step):
        actions[sessions.index(day), name_index[symbol]] = step

    action(
        "NOV",
        "2014-06-02",
        CapitalStep(
            None, distributions=(DistributedClaim("DNOW_2014", 0.25, "NOV_DNOW_20140530"),)
        ),
    )
    action(
        "WPO",
        "2015-07-01",
        CapitalStep(None, distributions=(DistributedClaim("CABO_2015", 1.0, "GHC_CABO_20150701"),)),
    )
    action(
        "LMCA",
        "2014-07-24",
        CapitalStep(
            None, distributions=(DistributedClaim("LMCK_2014", 2.0, "LMCA_SERIES_C_20140723"),)
        ),
    )
    for day in ("2014-11-04", "2014-11-05"):
        action(
            "LMCA",
            day,
            CapitalStep(
                None,
                unresolved_action_reason="Broadband_distribution_effective_date_and_child_marks",
            ),
        )
    action(
        "LMCA",
        EXIT_DATES["LMCA"],
        CapitalStep(
            None,
            unresolved_action_reason="original_LMCA_recapitalization_successor_quotes_unqualified",
        ),
    )
    action(
        "MEG",
        EXIT_DATES["MEG"],
        CapitalStep(
            None, unresolved_action_reason="old_MEG_conversion_successor_first_close_unqualified"
        ),
    )
    action("PCP", EXIT_DATES["PCP"], CapitalStep(None, terminal_cash=235.0))
    successor_path = (
        project / "data/raw/response_v2/stock_pilot_2026-11-12/wiki_successor_prices.parquet"
    )
    successor = pd.read_parquet(successor_path)
    mark = successor.loc[(successor.ticker == "T") & (successor.date == "2015-07-24")]
    if len(mark) != 1 or not np.isclose(mark.iloc[0].close, 34.29):
        raise ValueError("DTV successor mark does not reconcile to the issuer's actual close")
    action(
        "DTV",
        EXIT_DATES["DTV"],
        CapitalStep(None, terminal_cash=28.5, successor_ratio=1.892, successor_close=34.29),
    )
    # Special cash dividends are flagged until their target classification and
    # effective-date convention are separately reconciled. No invented payment.
    for day in ("2015-02-05", "2017-05-08", "2017-05-09", "2017-05-10"):
        action(
            "COST",
            day,
            CapitalStep(
                None,
                unresolved_action_reason="special_cash_dividend_classification_or_effective_date",
            ),
        )
    expected_splits = {
        ("MA", "2014-01-22"): 10.0,
        ("TMK", "2014-07-02"): 1.5,
        ("V", "2015-03-19"): 4.0,
    }
    for (symbol, day), ratio in expected_splits.items():
        if not np.isclose(splits[sessions.index(day), name_index[symbol]], ratio):
            raise ValueError("Raw split metadata disagrees with primary action review")
    required = (
        "wpo_rename",
        "ghc_cabo",
        "nov_dnow",
        "lmca_recap",
        "meg_conversion",
        "dtv_exit",
        "pcp_exit",
    )
    if any("sha256" not in sources.get(key, {}) for key in required):
        raise ValueError("Required primary identity/action source not pinned")
    for row in sources.values():
        if "sha256" in row and file_hash(project / row["file"]) != row["sha256"]:
            raise ValueError("Pinned primary action source changed")
    contract = {
        "scope": "WIKI-period exploratory financial pilot only",
        "evidence": "retrospective",
        "roster_hash": roster["roster_hash"],
        "archive_sha256": archive_config["archive_sha256"],
        "candidate_file_sha256": file_hash(
            raw / "candidate_histories_2010_2018_audit_only.parquet"
        ),
        "publisher_notice_sha256": archive_config["publisher_notice_sha256"],
        "successor_file_sha256": file_hash(successor_path),
        "primary_sources": sources,
        "input_rows": input_rows,
        "rejected_rows": rejected,
        "price_basis": "WIKI original raw OHLC; adjusted columns unused; volume unused",
        "action_review": "Dated formation common classes; WPO/GHC Class B rename; "
        "three signed splits; known distributions/exits and special-cash ambiguities. "
        "Other source rows assume vendor action metadata complete; final-vintage limits remain",
        "missing_session_action_policy": (
            "Known split/action inventory is independent of a missing quote; "
            "endpoints can span missing price marks only with known units/entitlements"
        ),
        "full_study_gate_passed": False,
    }
    return StockPanel(
        sessions,
        security_ids,
        issuer_ids,
        symbols,
        prices,
        splits,
        np.asarray([i not in roster["heldout_issuer_ids"] for i in issuer_ids]),
        active,
        actions,
        contract,
    )


@dataclass
class StockInputs:
    panel: StockPanel
    protocol: dict
    values: np.ndarray
    daily_returns: np.ndarray
    transforms: dict

    def input_present(self, t: int, lag: int = 0) -> np.ndarray:
        issue = t - lag
        if issue < 0:
            return np.zeros(len(self.panel.symbols), dtype=bool)
        observed = np.isfinite(self.daily_returns[max(0, issue - 125) : issue + 1]).sum(0)
        return (observed >= self.protocol["minimum_past_returns"]) & self.panel.active[t]

    def history(self, t: int, names: np.ndarray, lag: int = 0):
        issue = t - lag
        data = np.full((126, len(names), 12), np.nan, dtype=np.float32)
        if issue >= 0:
            block = self.values[max(0, issue - 125) : issue + 1, names]
            data[-len(block) :] = block
        mask = np.isfinite(data)
        mean, scale = (
            np.asarray(self.transforms["feature_mean"]),
            np.asarray(self.transforms["feature_std"]),
        )
        clean = np.clip(np.where(mask, (data - mean) / scale, 0), -10, 10).astype(np.float32)
        age = np.zeros_like(clean)
        last = np.full((len(names), 12), 252.0, dtype=np.float32)
        for i, observed in enumerate(mask):
            last = np.where(observed, 0, np.minimum(last + 1, 252))
            age[i] = last
        return tuple(np.swapaxes(x, 0, 1).copy() for x in (clean, mask, age))


@dataclass
class StockCases(StockInputs):
    targets: np.ndarray
    reasons: np.ndarray
    future: np.ndarray

    def __post_init__(self):
        self._batch_eligibility = {}

    def input_view(self):
        return StockInputs(
            self.panel, self.protocol, self.values, self.daily_returns, self.transforms
        )

    def content_hash(self):
        h = hashlib.sha256(
            digest(
                {
                    "protocol": self.protocol,
                    "transforms": self.transforms,
                    "sources": self.panel.source_contract,
                    "ids": self.panel.security_ids,
                    "sessions": self.panel.sessions,
                }
            ).encode()
        )
        for array in (
            self.values,
            self.targets,
            self.future,
            self.panel.fit_names,
            self.panel.active,
        ):
            h.update(np.ascontiguousarray(array).tobytes())
        h.update(digest(self.reasons.tolist()).encode())
        return h.hexdigest()

    def valid_targets(self, t: int, through: str) -> np.ndarray:
        valid = np.isfinite(self.targets[t]).copy()
        for j, h in enumerate(HORIZONS):
            end = t + h + self.protocol.get("bar_lag_sessions", 0)
            if end >= len(self.panel.sessions) or self.panel.sessions[end] > through:
                valid[:, j] = False
        return valid

    def batch(self, step: int, seed: int, *, lag: int = 0):
        if lag not in self._batch_eligibility:
            eligible_names = {}
            for t, day in enumerate(self.panel.sessions):
                if self.protocol["formation"] <= day <= self.protocol["fit_through"]:
                    valid = self.valid_targets(t, self.protocol["fit_through"])
                    names = np.flatnonzero(
                        valid.any(1) & self.panel.fit_names & self.input_present(t, lag)
                    )
                    if len(names):
                        eligible_names[t] = names
            self._batch_eligibility[lag] = eligible_names
        eligible_names = self._batch_eligibility[lag]
        days = list(eligible_names)
        rng = np.random.default_rng([seed, step, 61112501])
        selected = rng.choice(days, self.protocol["batch_dates"], replace=False)
        histories, targets, masks, packets, weights, batch_scales = [], [], [], [], [], []
        for t in selected:
            valid = self.valid_targets(int(t), self.protocol["fit_through"])
            eligible = eligible_names[int(t)]
            names = rng.choice(
                eligible, min(len(eligible), self.protocol["names_per_date"]), replace=False
            )
            histories.append(self.history(int(t), names, lag))
            targets.append(self.targets[t, names])
            masks.append(valid[names])
            batch_scales.append(
                np.asarray(self.transforms["target_scales"], dtype=np.float32)[names]
            )
            packet = self.future[t, names].copy()
            maturity = t + 20 + self.protocol.get("bar_lag_sessions", 0)
            if (
                maturity >= len(self.panel.sessions)
                or self.panel.sessions[maturity] > self.protocol["fit_through"]
            ):
                packet[:] = np.nan
            packets.append(packet)
            weights.extend([1 / (len(names) * len(selected))] * len(names))
        self._last_batch_scales = np.concatenate(batch_scales)
        return (
            tuple(np.concatenate([h[j] for h in histories]) for j in range(3)),
            np.concatenate(targets),
            np.concatenate(masks),
            np.concatenate(packets),
            np.asarray(weights, dtype=np.float32),
        )


def compile_stock_cases(panel: StockPanel, protocol: dict) -> StockCases:
    t_count, names = panel.prices.shape[:2]
    values = np.full((t_count, names, 12), np.nan, dtype=np.float32)
    targets = np.full((t_count, names, 3), np.nan)
    reasons = np.full((t_count, names, 3), "outside_forecast_population", dtype=object)
    future = np.full((t_count, names, 20), np.nan, dtype=np.float32)
    for n in range(names):
        for t in range(1, t_count):
            if not panel.active[t, n]:
                reasons[t, n] = "original_security_exited"
                continue
            o, high, low, close, _ = panel.prices[t, n]
            try:
                values[t, n, 0] = panel.payoff(t - 1, t, n)
            except ValueError:
                pass
            if (
                (t, n) not in panel.actions
                and np.isfinite(o)
                and np.isfinite(panel.prices[t - 1, n, 3])
            ):
                values[t, n, 1] = o * panel.splits[t, n] / panel.prices[t - 1, n, 3] - 1
            if np.isfinite(close) and np.isfinite(o):
                values[t, n, 2] = close / o - 1
            if np.isfinite(high) and np.isfinite(low):
                values[t, n, 3] = high / low - 1
            for h, channel in ((5, 4), (20, 5), (63, 6)):
                if t < h:
                    continue
                try:
                    path = panel.value(t - h, t, n, daily=True)
                    previous = np.r_[panel.prices[t - h, n, 3], path[:-1]]
                    daily = path / previous - 1
                    values[t, n, channel] = np.std(daily)
                    if h == 63:
                        wealth = np.r_[panel.prices[t - h, n, 3], path]
                        values[t, n, 9] = wealth[-1] / wealth.max() - 1
                except ValueError:
                    pass
            for h, channel in ((5, 7), (20, 8)):
                if t >= h:
                    try:
                        values[t, n, channel] = panel.payoff(t - h, t, n)
                    except ValueError:
                        pass
            if panel.sessions[t] < protocol["formation"]:
                continue
            for j, h in enumerate(HORIZONS):
                try:
                    targets[t, n, j] = panel.payoff(t, t + h, n)
                    reasons[t, n, j] = "supported_endpoint"
                except ValueError as error:
                    reasons[t, n, j] = str(error)
            if t + 20 < t_count:
                try:
                    future[t, n] = panel.path_returns(t, t + 20, n)
                except ValueError:
                    pass
    days = np.asarray(panel.sessions)
    lag = protocol.get("bar_lag_sessions", 0)
    fit_end = int(np.flatnonzero(days <= protocol["fit_through"])[-1]) - lag
    fit_dates = (days >= protocol["formation"]) & (np.arange(t_count) <= fit_end)
    fit_values = values[fit_dates][:, panel.fit_names]
    feature_mean, feature_std = [], []
    for c in range(12):
        x = fit_values[..., c]
        x = x[np.isfinite(x)]
        feature_mean.append(float(x.mean()) if len(x) else 0.0)
        feature_std.append(max(float(x.std()), 1e-6) if len(x) else 1.0)
    scales = np.full((names, 3), np.nan)
    signs = np.zeros(3)
    for j, h in enumerate(HORIZONS):
        maturity = np.asarray(
            [
                t + h + lag < t_count
                and panel.sessions[min(t + h + lag, t_count - 1)] <= protocol["fit_through"]
                for t in range(t_count)
            ]
        )
        y = targets[fit_dates & maturity, :, j]
        for n in np.flatnonzero(panel.fit_names):
            x = y[:, n]
            x = x[np.isfinite(x)]
            if len(x):
                scales[n, j] = max(float(np.mean(np.abs(x))), 1e-4)
        pooled = float(np.nanmean(scales[panel.fit_names, j]))
        scales[~np.isfinite(scales[:, j]), j] = pooled
        fractions = []
        for row in y[:, panel.fit_names]:
            good = row[np.isfinite(row)]
            if len(good):
                fractions.append(float((good > 0).mean()))
        signs[j] = np.mean(fractions)
    returns = values[..., 0].astype(float)
    unit = returns[fit_dates][:, panel.fit_names]
    unit = unit[np.isfinite(unit)]
    transforms = {
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "target_scales": scales.tolist(),
        "sign_base_rate": signs.tolist(),
        "return_unit": max(float(unit.std()), 1e-4),
        "fit_through": protocol["fit_through"],
        "fit_issuer_ids": [
            i for i, ok in zip(panel.issuer_ids, panel.fit_names, strict=True) if ok
        ],
    }
    transforms["hash"] = digest(transforms)
    return StockCases(panel, protocol, values, returns, transforms, targets, reasons, future)
