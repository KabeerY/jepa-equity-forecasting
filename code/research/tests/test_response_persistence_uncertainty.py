"""Regression checks for retaining short calendar segments in paired uncertainty."""

import numpy as np

from response_persistence.uncertainty import interval


def test_short_segment_is_not_dropped_from_its_population():
    origins = np.r_[np.arange(215), np.arange(217, 249)]
    values = np.r_[np.zeros(215), np.ones(32) * -1]
    out = interval(values, origins, draws=200)
    assert out["segments"] == [215, 32]
    np.testing.assert_allclose(out["interval95"], [-32 / 247, -32 / 247])
    assert out["complete_blocks"] == 3 and out["descriptive_only"]


def test_all_short_segments_are_retained_even_without_sixty_days():
    origins = np.r_[np.arange(10), np.arange(30, 50)]
    values = np.r_[np.ones(10), np.ones(20) * 2]
    out = interval(values, origins, draws=50)
    np.testing.assert_allclose(out["interval95"], [5 / 3, 5 / 3])
    assert out["complete_blocks"] == 0


def test_unsupported_calendar_origins_split_segments():
    values = np.ones(150)
    values[20:23] = np.nan
    out = interval(values, np.arange(150), draws=100)
    assert out["segments"] == [20, 127] and out["dates"] == 147
    np.testing.assert_allclose(out["interval95"], [1, 1])


def test_paired_zero_difference_cannot_gain_from_resampling():
    out = interval(np.zeros(300), np.arange(300), draws=100)
    assert out["interval95"] == [0, 0]


def test_empty_population_remains_unavailable():
    out = interval(np.full(30, np.nan), np.arange(30), draws=100)
    assert out["interval95"] is None and out["dates"] == 0
