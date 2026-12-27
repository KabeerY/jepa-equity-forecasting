"""Causal shared feature construction; fixture and qualified prices use this path."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .schema import Evidence
from .windows import CapitalStep, SessionClock, capital_path

ASSET_FIELDS = (
    "capital_return_1",
    "split_comparable_quote_gap",
    "quote_intraday_return",
    "quote_range",
    "std_5",
    "std_20",
    "std_63",
    "capital_return_5",
    "capital_return_20",
    "capital_drawdown_63",
    "relative_log_dollar_volume_20",
    "amihud_20",
)
CONTEXT_FIELDS = (
    "market",
    "rates",
    "credit",
    "market_std20",
    "rates_std20",
    "credit_std20",
    "market_rates_corr20",
    "market_credit_corr20",
    "rates_credit_corr20",
    "permitted_breadth",
    "permitted_dispersion",
    "vix",
)
# Exactly representable through pandas' float64 rolling-max path, after the
# configured calendar, and below int64 overflow on conversion back to nanoseconds.
UNAVAILABLE = 8_000_000_000_000_000_000


@dataclass
class PricePanel:
    sessions: tuple[str, ...]
    security_ids: tuple[str, ...]
    issuer_ids: tuple[str, ...]
    prices: np.ndarray  # T,N,5 raw open/high/low/close/volume
    splits: np.ndarray  # T,N; explicit unknown is NaN, not one.
    available_at: np.ndarray  # T,N UTC nanoseconds
    evidence: Evidence
    actions: dict[tuple[int, int], CapitalStep] = field(default_factory=dict)
    action_available_at: dict[tuple[int, int], int] = field(default_factory=dict)
    # Above: maximum publication/availability over the action AND every child mark.

    def __post_init__(self) -> None:
        shape = (len(self.sessions), len(self.security_ids))
        if self.prices.shape != (*shape, 5) or self.splits.shape != shape:
            raise ValueError("Misaligned canonical price panel")
        if self.available_at.shape != shape or len(self.issuer_ids) != shape[1]:
            raise ValueError("Misaligned availability/issuer panel")
        if (
            len(set(self.security_ids)) != shape[1]
            or tuple(sorted(set(self.sessions))) != self.sessions
        ):
            raise ValueError("Duplicate or unordered canonical IDs/sessions")
        if any(day[:4] == "2021" for day in self.sessions):
            raise ValueError("Reserved 2021 records reached the new price panel")
        if self.evidence not in ("synthetic_fixture", "retrospective", "prospective"):
            raise ValueError("Unknown panel evidence kind")

    def step(self, index: int, security: int) -> CapitalStep:
        close = self.prices[index, security, 3]
        value = float(close) if np.isfinite(close) else None
        action = self.actions.get((index, security))
        if action is not None:
            return replace(action, close=value if action.terminal_cash is None else None)
        return CapitalStep(value, split_ratio=float(self.splits[index, security]))

    def realization(self, start: int, horizon: int, security: int, clock: SessionClock) -> tuple:
        """Outcome-only original-position path; never called by history/serving code."""
        if start + horizon >= len(self.sessions):
            return None, "not_matured_in_archive"
        if clock.shift(self.sessions[start], horizon) != self.sessions[start + horizon]:
            return None, "reserved_or_calendar_gap"
        reference = self.prices[start, security, 3]
        steps = [self.step(i, security) for i in range(start + 1, start + horizon + 1)]
        try:
            wealth = capital_path(float(reference), steps)
        except ValueError as error:
            return None, str(error)
        previous = np.concatenate([[reference], wealth[:-1]])
        daily = np.divide(
            wealth - previous, previous, out=np.zeros_like(wealth), where=previous > 0
        )
        return (wealth / reference - 1, daily), None

    def outcome_available_at(
        self, start: int, horizon: int, security: int, clock: SessionClock
    ) -> int:
        """Actually used source availability; final calendar maturity remains separate."""
        if start + horizon >= len(self.sessions):
            return UNAVAILABLE
        latest = int(self.available_at[start, security])
        terminated = False
        for i in range(start + 1, start + horizon + 1):
            if terminated:
                continue
            action = self.actions.get((i, security))
            if action is None or action.terminal_cash is None:
                latest = max(latest, int(self.available_at[i, security]))
            if action is not None:
                fallback = (
                    pd.Timestamp(clock.issue(self.sessions[i])).value
                    if self.evidence == "synthetic_fixture"
                    else UNAVAILABLE
                )
                latest = max(latest, self.action_available_at.get((i, security), fallback))
                terminated = action.terminal_cash is not None
        return latest


def panel_from_frame(
    frame: pd.DataFrame,
    security_ids: tuple[str, ...],
    issuer_ids: tuple[str, ...],
    clock: SessionClock,
    *,
    evidence: Evidence,
    actions: dict[tuple[int, int], CapitalStep] | None = None,
) -> PricePanel:
    required = {
        "session",
        "security_id",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "split_ratio",
        "available_at",
    }
    if required - set(frame):
        raise ValueError("Canonical price fields missing: " + str(sorted(required - set(frame))))
    # Filter dates before numeric arrays are constructed. Financial readers also push
    # this exclusion into Parquet scanning, so the reserve is never decoded there.
    dates = frame.session.astype(str).str[:10]
    data = frame.loc[dates.str[:4] != "2021"].copy()
    data["session"] = data.session.astype(str).str[:10]
    data = data.loc[data.security_id.isin(security_ids)]
    explicit_times = data.available_at.dropna().astype(str)
    if not explicit_times.str.contains(r"(?:Z|[+-]\d{2}:\d{2})$", regex=True).all():
        raise ValueError("Bar availability requires an explicit timezone")
    if data.duplicated(["session", "security_id"]).any():
        raise ValueError("A canonical panel needs one explicitly selected source vintage")
    sessions = tuple(
        day for day in clock.span(data.session.min(), data.session.max()) if day[:4] != "2021"
    )
    index = pd.MultiIndex.from_product([sessions, security_ids], names=["session", "security_id"])
    aligned = data.set_index(["session", "security_id"]).reindex(index)
    shape = (len(sessions), len(security_ids))
    prices = aligned[["open", "high", "low", "close", "volume"]].to_numpy(float).reshape(*shape, 5)
    splits = aligned.split_ratio.to_numpy(float).reshape(shape)
    times = pd.to_datetime(aligned.available_at, utc=True).astype("int64").to_numpy().reshape(shape)
    times = np.where(times == np.iinfo(np.int64).min, UNAVAILABLE, times)
    observed = np.asarray([pd.Timestamp(clock.close(day)).value for day in sessions])
    if np.any((times != UNAVAILABLE) & (times < observed[:, None])):
        raise ValueError("A closing bar cannot be available before its session closes")
    return PricePanel(
        sessions, security_ids, issuer_ids, prices, splits, times, evidence, actions or {}
    )


def _rolling(values: np.ndarray, width: int, operation: str) -> np.ndarray:
    rolling = pd.DataFrame(values).rolling(width, min_periods=width)
    if operation == "std":
        return rolling.std(ddof=0).to_numpy()
    return getattr(rolling, operation)().to_numpy()


def _ages(mask: np.ndarray, segment: np.ndarray) -> np.ndarray:
    result = np.zeros(mask.shape, dtype=np.float32)
    age = np.zeros(mask.shape[1:], dtype=np.float32)
    for i, present in enumerate(mask):
        if i == 0 or segment[i] != segment[i - 1]:
            age.fill(252)
        age = np.where(present, 0, np.minimum(age + 1, 252))
        result[i] = age
    return result


@dataclass
class FeaturePanel:
    panel: PricePanel
    asset_indices: np.ndarray
    values: np.ndarray
    available_at: np.ndarray
    age: np.ndarray
    context: np.ndarray
    context_available_at: np.ndarray
    context_age: np.ndarray
    raw_returns: np.ndarray
    raw_factors: np.ndarray
    segment: np.ndarray
    issue_times: np.ndarray
    source_lag: int = 0
    active: np.ndarray | None = None

    def history(self, issue: int, *, length: int = 126) -> dict[str, np.ndarray]:
        """Only the admitted prefix is materialized; no outcome method is invoked."""
        if issue < 0 or issue >= len(self.panel.sessions):
            raise ValueError("Issue outside archived history")
        start = max(0, issue - length + 1)
        while start < issue and self.segment[start] != self.segment[issue]:
            start += 1
        selected = slice(start, issue + 1)
        cutoff = self.issue_times[issue]
        x = self.values[selected]
        mask = np.isfinite(x) & (self.available_at[selected] <= cutoff)
        c = self.context[selected]
        cmask = np.isfinite(c) & (self.context_available_at[selected] <= cutoff)
        padding = length - len(x)
        # Ages are observable information too. A not-yet-admitted bar must not
        # reveal whether its value will be present or missing in the archive.
        prefix = slice(0, issue + 1)
        admitted = np.isfinite(self.values[prefix]) & (self.available_at[prefix] <= cutoff)
        context_admitted = np.isfinite(self.context[prefix]) & (
            self.context_available_at[prefix] <= cutoff
        )
        observed_age = _ages(admitted, self.segment[prefix])[selected]
        observed_context_age = _ages(context_admitted, self.segment[prefix])[selected]

        def pad(value: np.ndarray, fill: float | bool = 0) -> np.ndarray:
            return np.pad(value, [(padding, 0), *[(0, 0)] * (value.ndim - 1)], constant_values=fill)

        return {
            "values": pad(np.where(mask, x, 0)).transpose(1, 0, 2),
            "mask": pad(mask, False).transpose(1, 0, 2),
            "age": pad(observed_age, 252).transpose(1, 0, 2),
            "context": pad(np.where(cmask, c, 0)),
            "context_mask": pad(cmask, False),
            "context_age": pad(observed_context_age, 252),
            "raw_returns": pad(np.where(mask[..., 0], self.raw_returns[selected], 0)).T,
            "raw_factors": pad(np.where(cmask[..., :3], self.raw_factors[selected], 0)),
        }

    def recent_factor_history(self, issue: int, *, limit: int = 252) -> np.ndarray:
        if issue < 0 or issue >= len(self.panel.sessions):
            raise ValueError("Issue outside archived history")
        start = max(0, issue - limit + 1)
        while self.segment[start] != self.segment[issue]:
            start += 1
        valid = np.isfinite(self.raw_factors[start : issue + 1]).all(1)
        valid &= (self.context_available_at[start : issue + 1, :3] <= self.issue_times[issue]).all(
            1
        )
        # Delayed feeds have an unobserved suffix, not an empty past. Trim it
        # before finding the most recent internal gap in the admitted history.
        observed = np.flatnonzero(valid)
        if not len(observed):
            return np.empty((0, 3), dtype=self.raw_factors.dtype)
        end = start + int(observed[-1]) + 1
        valid = valid[: int(observed[-1]) + 1]
        invalid = np.flatnonzero(~valid)
        if len(invalid):
            start += int(invalid[-1]) + 1
        return self.raw_factors[start:end].copy()

    def input_mask(self, issue: int) -> np.ndarray:
        history = self.history(issue)
        known = issue - self.source_lag
        if known < 0:
            return np.zeros(len(self.asset_indices), dtype=bool)
        close = self.panel.prices[known, self.asset_indices, 3]
        present = np.isfinite(close) & (close > 0)
        present &= self.panel.available_at[known, self.asset_indices] <= self.issue_times[issue]
        if self.active is not None:
            present &= self.active[issue]
        present &= history["mask"][..., 0].sum(1) >= 63
        # Twenty-one forward steps support the lead-one operational interval.
        if len(self.recent_factor_history(issue)) < 60:
            present[:] = False
        return present


def compile_features(
    panel: PricePanel,
    asset_ids: tuple[str, ...],
    factor_ids: tuple[str, str, str, str],
    peer_eligible: np.ndarray,
    clock: SessionClock,
) -> FeaturePanel:
    """Fixed 12+12 fields, reset at calendar gaps; held-out prices never form peers."""
    lookup = {name: i for i, name in enumerate(panel.security_ids)}
    asset_indices = np.asarray([lookup[name] for name in asset_ids])
    factor_indices = np.asarray([lookup[name] for name in factor_ids])
    if peer_eligible.shape != (len(asset_ids),):
        raise ValueError("Peer permission mask is misaligned")
    total, all_names, _ = panel.prices.shape
    issue_times = np.asarray([pd.Timestamp(clock.issue(day)).value for day in panel.sessions])
    segment = np.zeros(total, dtype=int)
    for i in range(1, total):
        segment[i] = segment[i - 1] + (clock.shift(panel.sessions[i - 1], 1) != panel.sessions[i])
    full = np.full((total, all_names, 12), np.nan)
    available = np.full(full.shape, UNAVAILABLE, dtype=np.int64)
    for block in np.unique(segment):
        positions = np.flatnonzero(segment == block)
        left, right = positions[0], positions[-1] + 1
        prices = panel.prices[left:right]
        o, high, low, close, volume = np.moveaxis(prices, -1, 0)
        splits = panel.splits[left:right]
        valid_split = np.isfinite(splits) & (splits > 0)
        index = close * np.cumprod(np.where(valid_split, splits, 1), axis=0)
        previous = np.concatenate([np.full((1, all_names), np.nan), close[:-1]])
        returns = np.where(
            valid_split & (close > 0) & (previous > 0), close * splits / previous - 1, np.nan
        )
        cash_avail = panel.available_at[left:right].copy()
        for (t, n), action in panel.actions.items():
            if left < t < right:
                try:
                    returns[t - left, n] = (
                        capital_path(panel.prices[t - 1, n, 3], [panel.step(t, n)])[-1]
                        / panel.prices[t - 1, n, 3]
                        - 1
                    )
                except ValueError:
                    returns[t - left, n] = np.nan
                if (
                    action.distributions
                    or action.terminal_cash is not None
                    or action.capital_cash_distribution
                    or action.unresolved_action_reason
                ):
                    metadata_time = panel.action_available_at.get(
                        (t, n), 0 if panel.evidence == "synthetic_fixture" else UNAVAILABLE
                    )
                    cash_avail[t - left, n] = max(cash_avail[t - left, n], metadata_time)
        first = np.full((1, all_names), UNAVAILABLE, dtype=np.int64)
        daily_avail = np.maximum(cash_avail, np.concatenate([first, cash_avail[:-1]]))
        values = full[left:right]
        times = available[left:right]
        values[..., 0] = returns
        values[..., 1] = np.where(
            valid_split & (o > 0) & (previous > 0), o * splits / previous - 1, np.nan
        )
        values[..., 2] = np.where((o > 0) & (close > 0), close / o - 1, np.nan)
        values[..., 3] = np.where((low > 0) & (high >= low), high / low - 1, np.nan)
        times[..., :2] = daily_avail[..., None]
        times[..., 2:4] = cash_avail[..., None]
        for channel, width in ((4, 5), (5, 20), (6, 63)):
            values[..., channel] = _rolling(returns, width, "std")
            times[..., channel] = np.nan_to_num(
                _rolling(daily_avail.astype(float), width, "max"), nan=UNAVAILABLE
            ).astype(np.int64)
        for channel, width in ((7, 5), (8, 20)):
            endpoint = np.full_like(close, np.nan)
            endpoint[width:] = index[width:] / index[:-width] - 1
            complete = _rolling(np.isfinite(returns).astype(float), width, "sum") == width
            values[..., channel] = np.where(complete, endpoint, np.nan)
            times[..., channel] = np.nan_to_num(
                _rolling(daily_avail.astype(float), width, "max"), nan=UNAVAILABLE
            ).astype(np.int64)
        peak = _rolling(index, 63, "max")
        complete_peak = _rolling(np.isfinite(returns).astype(float), 62, "sum") == 62
        values[..., 9] = np.where(complete_peak, index / peak - 1, np.nan)
        times[..., 9] = np.nan_to_num(
            _rolling(cash_avail.astype(float), 63, "max"), nan=UNAVAILABLE
        ).astype(np.int64)
        # Only complex-action windows need the slower held-position ledger. No child
        # value is reinvested or silently omitted in rolling return/drawdown features.
        for (t, n), action in panel.actions.items():
            if not left < t < right or not (
                action.distributions
                or action.terminal_cash is not None
                or action.capital_cash_distribution
                or action.unresolved_action_reason
            ):
                continue
            for end in range(t, min(right, t + 63)):
                for channel, width in ((7, 5), (8, 20), (9, 62)):
                    start = end - width
                    if start < left or not start < t <= end:
                        continue
                    try:
                        wealth = capital_path(
                            panel.prices[start, n, 3],
                            [panel.step(i, n) for i in range(start + 1, end + 1)],
                        )
                        values[end - left, n, channel] = (
                            wealth[-1]
                            / (
                                max(panel.prices[start, n, 3], wealth.max())
                                if channel == 9
                                else panel.prices[start, n, 3]
                            )
                            - 1
                        )
                        additional = [
                            panel.action_available_at.get(
                                (i, n), 0 if panel.evidence == "synthetic_fixture" else UNAVAILABLE
                            )
                            for i in range(start + 1, end + 1)
                            if (i, n) in panel.actions
                        ]
                        times[end - left, n, channel] = max(
                            [times[end - left, n, channel], *additional]
                        )
                    except ValueError:
                        values[end - left, n, channel] = np.nan
        dollar = np.where((close > 0) & (volume > 0), close * volume, np.nan)
        values[..., 10] = np.log(dollar / _rolling(dollar, 20, "median"))
        values[..., 11] = _rolling(np.abs(returns) / np.maximum(dollar, 1.0), 20, "mean")
        times[..., 10] = np.nan_to_num(
            _rolling(cash_avail.astype(float), 20, "max"), nan=UNAVAILABLE
        ).astype(np.int64)
        times[..., 11] = np.nan_to_num(
            _rolling(daily_avail.astype(float), 20, "max"), nan=UNAVAILABLE
        ).astype(np.int64)
    full[~np.isfinite(full)] = np.nan
    factors = full[:, factor_indices, 0]
    raw_factors = np.column_stack([factors[:, 0], factors[:, 1], factors[:, 2] - factors[:, 3]])
    factor_times = available[:, factor_indices, 0]
    ftime = np.column_stack(
        [factor_times[:, 0], factor_times[:, 1], np.maximum(factor_times[:, 2], factor_times[:, 3])]
    )
    context = np.full((total, 12), np.nan)
    ctime = np.full((total, 12), UNAVAILABLE, dtype=np.int64)
    context[:, :3], ctime[:, :3] = raw_factors, ftime
    for block in np.unique(segment):
        use = segment == block
        factors = raw_factors[use]
        for j in range(3):
            context[use, 3 + j] = _rolling(factors[:, j : j + 1], 20, "std")[:, 0]
            ctime[use, 3 + j] = np.nan_to_num(
                _rolling(ftime[use, j : j + 1].astype(float), 20, "max")[:, 0], nan=UNAVAILABLE
            ).astype(np.int64)
        for channel, (a, b) in enumerate(((0, 1), (0, 2), (1, 2)), 6):
            context[use, channel] = (
                pd.Series(factors[:, a])
                .rolling(20, min_periods=20)
                .corr(pd.Series(factors[:, b]))
                .to_numpy()
            )
            ctime[use, channel] = np.nan_to_num(
                _rolling(
                    np.maximum(ftime[use, a], ftime[use, b])[:, None].astype(float), 20, "max"
                )[:, 0],
                nan=UNAVAILABLE,
            ).astype(np.int64)
    r = full[:, asset_indices, 0]
    rtime = available[:, asset_indices, 0]
    # Construct the observation at its source session, then admit it using ctime
    # at the requested issue. Comparing to the source session's issue time here
    # would permanently erase every peer feature on a uniformly delayed feed.
    admitted_peers = np.isfinite(r) & peer_eligible[None] & (rtime != UNAVAILABLE)
    count = admitted_peers.sum(1)
    mean = np.divide(
        np.where(admitted_peers, r, 0).sum(1), count, out=np.zeros(total), where=count > 0
    )
    context[:, 9] = np.divide(
        ((r > 0) & admitted_peers).sum(1), count, out=np.full(total, np.nan), where=count > 0
    )
    context[:, 10] = np.sqrt(
        np.divide(
            np.where(admitted_peers, (r - mean[:, None]) ** 2, 0).sum(1),
            count,
            out=np.full(total, np.nan),
            where=count > 0,
        )
    )
    ctime[:, 9:11] = np.max(np.where(admitted_peers, rtime, 0), axis=1)[:, None]
    # No entitled VIX input was supplied: value/mask stay missing across every arm.
    return FeaturePanel(
        panel,
        asset_indices,
        full[:, asset_indices],
        available[:, asset_indices],
        _ages(np.isfinite(full[:, asset_indices]), segment),
        context,
        ctime,
        _ages(np.isfinite(context), segment),
        r,
        raw_factors,
        segment,
        issue_times,
    )
