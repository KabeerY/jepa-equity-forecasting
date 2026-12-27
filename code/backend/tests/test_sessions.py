from datetime import UTC, datetime

from worldline_api.sessions import latest_completed_session


def test_latest_session_waits_for_close_grace() -> None:
    before_close = datetime(2026, 8, 24, 19, 45, tzinfo=UTC)
    after_grace = datetime(2026, 8, 24, 20, 20, tzinfo=UTC)

    assert latest_completed_session(now=before_close).isoformat() == "2026-08-21"
    assert latest_completed_session(now=after_grace).isoformat() == "2026-08-24"
