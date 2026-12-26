"""Exchange-session targets and capital accounting, independent of model inference."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from .ledger import ObservationLedger
from .schema import Evidence, ForecastCase, digest


class SessionClock:
    def __init__(self, start: str = "2009-01-01", end: str = "2030-12-31"):
        self.calendar = xcals.get_calendar("XNYS", start=start, end=end)
        self.sessions = self.calendar.sessions.tz_localize(None)

    def shift(self, session: str, steps: int) -> str:
        point = pd.Timestamp(session)
        if point not in self.sessions:
            raise ValueError(f"not_exchange_session:{session}")
        position = self.sessions.get_loc(point) + steps
        if position < 0 or position >= len(self.sessions):
            raise ValueError("Session outside configured calendar")
        return str(self.sessions[position].date())

    def issue(self, session: str) -> str:
        self.shift(session, 0)
        value = datetime.fromisoformat(session + "T18:00:00").replace(
            tzinfo=ZoneInfo("America/New_York")
        )
        return value.astimezone(ZoneInfo("UTC")).isoformat()

    def close(self, session: str) -> str:
        self.shift(session, 0)
        return self.calendar.session_close(session).isoformat()

    def span(self, start: str, end: str) -> list[str]:
        left = self.sessions.searchsorted(pd.Timestamp(start), side="left")
        right = self.sessions.searchsorted(pd.Timestamp(end), side="right")
        return [str(x.date()) for x in self.sessions[left:right]]


def build_case(
    clock: SessionClock,
    ledger: ObservationLedger,
    security_id: str,
    target_start: str,
    horizon: int,
    lead: int = 0,
    evidence: Evidence = "synthetic_fixture",
) -> ForecastCase:
    issue_session = clock.shift(target_start, -lead)
    end = clock.shift(target_start, horizon)
    # The entire input/target span must avoid the reserved year, including weekends.
    if int(issue_session[:4]) <= 2021 <= int(end[:4]):
        raise ValueError("reserved_2021_span")
    issue = clock.issue(issue_session)
    reference = None if lead else ledger.close(security_id, target_start, issue)
    target_id = digest(
        {
            "security_id": security_id,
            "start": target_start,
            "end": end,
            "basis": "split_neutral_capital_per_original_share",
            "calendar": "XNYS",
        }
    )
    return ForecastCase(
        security_id=security_id,
        issue_session=issue_session,
        issue_at=issue,
        target_start=target_start,
        target_end=end,
        maturity_at=clock.issue(end),
        horizon=horizon,
        lead=lead,
        target_id=target_id,
        snapshot_hash=ledger.snapshot_hash(issue, [security_id], ["close", "share_multiplier"]),
        reference_price=reference,
        evidence=evidence,
    )


@dataclass(frozen=True)
class DistributedClaim:
    """Stock received per current parent share; the parent continues to trade."""

    security_id: str
    ratio: float
    action_id: str


@dataclass(frozen=True)
class ClaimMark:
    """A held distributed security's raw close/actions at this valuation session."""

    security_id: str
    close: float | None
    split_ratio: float = 1.0
    terminal_cash: float | None = None
    price_basis: str = "as_traded_unadjusted"


@dataclass(frozen=True)
class CapitalStep:
    """Per-previous-share actions; close is an original as-traded quote, never adjusted."""

    close: float | None
    split_ratio: float = 1.0
    terminal_cash: float | None = None
    successor_ratio: float = 0.0
    successor_close: float | None = None
    ordinary_dividend: float = 0.0
    price_basis: str = "as_traded_unadjusted"
    distributions: tuple[DistributedClaim, ...] = ()
    claim_marks: tuple[ClaimMark, ...] = ()
    capital_cash_distribution: float = 0.0
    unresolved_action_reason: str | None = None


def capital_path(reference: float, steps: list[CapitalStep]) -> np.ndarray:
    return _capital_values(reference, steps, require_daily_marks=True)


def capital_endpoint(reference: float, steps: list[CapitalStep]) -> float:
    """Value final holdings without requiring unused intermediate quotes.

    Entitlements, split metadata and cash-conversion marks remain mandatory.
    An explicit child mark with an unknown close is permissible before the final
    session; an absent child action record is still unresolved.
    """
    if not steps:
        if not np.isfinite(reference) or reference <= 0:
            raise ValueError("Invalid original-share reference")
        return float(reference)
    return float(_capital_values(reference, steps, require_daily_marks=False)[-1])


def _capital_values(
    reference: float, steps: list[CapitalStep], *, require_daily_marks: bool
) -> np.ndarray:
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("Invalid original-share reference")
    shares, cash, terminal = 1.0, 0.0, False
    distributed: dict[str, float] = {}
    seen_actions: set[str] = set()
    values = []
    for index, step in enumerate(steps):
        if terminal:
            values.append(cash)
            continue
        if step.unresolved_action_reason:
            raise ValueError("unresolved_corporate_action:" + step.unresolved_action_reason)
        if step.price_basis != "as_traded_unadjusted":
            raise ValueError("Cannot apply share actions to an already adjusted quote")
        if step.terminal_cash is None and (
            step.successor_ratio != 0 or step.successor_close is not None
        ):
            raise ValueError("continuing_parent_requires_explicit_distributed_claim")
        if not np.isfinite(step.split_ratio) or step.split_ratio <= 0:
            raise ValueError("Invalid share multiplier")
        if not np.isfinite(step.capital_cash_distribution) or step.capital_cash_distribution < 0:
            raise ValueError("Invalid capital cash distribution")
        if step.split_ratio != 1 and (step.distributions or step.capital_cash_distribution):
            raise ValueError("compound_action_requires_ordered_ledger")
        if step.terminal_cash is not None and step.distributions:
            raise ValueError("compound_action_requires_ordered_ledger")
        shares *= step.split_ratio
        cash += shares * step.capital_cash_distribution
        for claim in step.distributions:
            if not claim.security_id or not claim.action_id or claim.action_id in seen_actions:
                raise ValueError("missing_or_repeated_distribution_action")
            if not np.isfinite(claim.ratio) or claim.ratio <= 0:
                raise ValueError("Invalid distributed-claim ratio")
            seen_actions.add(claim.action_id)
            distributed[claim.security_id] = distributed.get(claim.security_id, 0.0) + (
                shares * claim.ratio
            )
        marks = {mark.security_id: mark for mark in step.claim_marks}
        if len(marks) != len(step.claim_marks):
            raise ValueError("duplicate_distributed_claim_mark")
        # A quote alone creates no holding. Shared source rows may also contain
        # marks for children distributed before this particular position began.
        if set(distributed) - set(marks):
            raise ValueError("unresolved_distributed_claim_mark")
        child_value = 0.0
        need_value = (
            require_daily_marks or index == len(steps) - 1 or step.terminal_cash is not None
        )
        for security, quantity in list(distributed.items()):
            mark = marks[security]
            if mark.price_basis != "as_traded_unadjusted":
                raise ValueError("distributed_claim_adjusted_quote_requires_adapter")
            if not np.isfinite(mark.split_ratio) or mark.split_ratio <= 0:
                raise ValueError("Invalid distributed-claim share multiplier")
            if mark.split_ratio != 1 and any(
                claim.security_id == security for claim in step.distributions
            ):
                raise ValueError("compound_action_requires_ordered_ledger")
            quantity *= mark.split_ratio
            distributed[security] = quantity
            if mark.terminal_cash is not None:
                if not np.isfinite(mark.terminal_cash) or mark.terminal_cash < 0:
                    raise ValueError("Invalid distributed-claim terminal proceeds")
                cash += quantity * mark.terminal_cash
                del distributed[security]
            elif mark.close is None or not np.isfinite(mark.close) or mark.close <= 0:
                if need_value:
                    raise ValueError("unresolved_distributed_claim_mark")
                child_value = np.nan
            else:
                child_value += quantity * mark.close
        if step.terminal_cash is not None:
            if step.split_ratio != 1:
                raise ValueError("compound_action_requires_ordered_ledger")
            if not np.isfinite(step.terminal_cash) or step.terminal_cash < 0:
                raise ValueError("Invalid terminal proceeds")
            if not np.isfinite(step.successor_ratio) or step.successor_ratio < 0:
                raise ValueError("Invalid successor share multiplier")
            if step.successor_ratio and step.successor_close is None:
                raise ValueError("unresolved_successor_mark")
            cash += child_value + shares * (
                step.terminal_cash + step.successor_ratio * (step.successor_close or 0.0)
            )
            if not np.isfinite(cash) or cash < 0:
                raise ValueError("Invalid terminal proceeds")
            terminal = True
            values.append(cash)
        else:
            if step.close is None or not np.isfinite(step.close) or step.close < 0:
                if need_value:
                    raise ValueError("unresolved_active_bar")
                values.append(np.nan)
                continue
            values.append(shares * step.close + cash + child_value)
            if step.close == 0:
                raise ValueError("zero_requires_verified_terminal_event")
    return np.asarray(values, dtype=np.float64)
