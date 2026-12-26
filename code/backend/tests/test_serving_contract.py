from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from worldline_api.forecasts import ForecastRequest
from worldline_api.serving_refresh import latest_issue_session


def test_serving_waits_for_the_trained_issue_clock():
    # A completed cash-market session alone does not reach the 18:00 NY issue.
    assert latest_issue_session(datetime(2026,8,24,21,59,tzinfo=UTC)) == "2026-08-21"
    assert latest_issue_session(datetime(2026,8,24,22,0,tzinfo=UTC)) == "2026-08-24"
    assert latest_issue_session(datetime(2026,11,17,22,59,tzinfo=UTC)) == "2026-11-16"
    assert latest_issue_session(datetime(2026,11,17,23,0,tzinfo=UTC)) == "2026-11-17"


@pytest.mark.parametrize("payload", [
    {"ticker":"WFC"},
    {"model":"automatic_best","ticker":"WFC"},
    {"model":"hybrid","ticker":"../WFC"},
    {"model":"hybrid","ticker":"WFC","train":True},
    {"model":"hybrid","ticker":"WFC","as_of":"../../secret"},
])
def test_explicit_model_and_input_contract(payload):
    with pytest.raises(ValidationError):
        ForecastRequest(**payload)
