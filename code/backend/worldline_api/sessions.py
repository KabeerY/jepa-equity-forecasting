from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from exchange_calendars import get_calendar


def latest_completed_session(
    requested: date | None = None,
    now: datetime | None = None,
    close_grace_minutes: int = 15,
) -> date:
    now_utc = (now or datetime.now(UTC)).astimezone(UTC)
    target = min(requested or now_utc.date(), now_utc.date())
    calendar = get_calendar("XNYS")
    schedule = calendar.schedule.loc[str(target - timedelta(days=20)):str(target)]
    if schedule.empty:
        raise RuntimeError(f"NYSE calendar returned no sessions through {target}")
    grace = timedelta(minutes=close_grace_minutes)
    completed = schedule[schedule["close"] + grace <= now_utc]
    if completed.empty:
        raise RuntimeError(f"no fully completed NYSE session is available through {target}")
    return completed.index[-1].date()
