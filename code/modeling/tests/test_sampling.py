from __future__ import annotations

import numpy as np

from worldline_models.data import (
    DateGroupedBatchSampler,
    EventBalancedBatchSampler,
    TickerBalancedBatchSampler,
)


def test_ticker_sampler_does_not_batch_contiguous_same_entity_rows() -> None:
    codes = np.repeat(np.arange(8), 20)
    sampler = TickerBalancedBatchSampler(codes, batch_size=64, seed=4, samples_per_epoch=64)
    batch = next(iter(sampler))

    assert len(np.unique(codes[batch])) >= 6


def test_event_sampler_preserves_declared_event_fraction() -> None:
    rows = np.zeros(1000, dtype=bool)
    rows[:50] = True
    sampler = EventBalancedBatchSampler(
        rows,
        batch_size=100,
        event_fraction=0.25,
        seed=5,
        samples_per_epoch=100,
    )
    batch = next(iter(sampler))

    assert int(rows[batch].sum()) == 25


def test_date_grouped_sampler_provides_cross_sectional_peer_groups() -> None:
    dates = np.repeat(np.arange(20), 50)
    available = np.ones_like(dates, dtype=bool)
    sampler = DateGroupedBatchSampler(
        dates,
        available,
        batch_size=128,
        dates_per_batch=8,
        seed=7,
        samples_per_epoch=128,
    )
    batch = next(iter(sampler))
    selected_dates, counts = np.unique(dates[batch], return_counts=True)

    assert len(selected_dates) == 8
    assert counts.min() >= 2
    assert len(np.unique(batch)) == len(batch)


def test_date_grouped_sampler_covers_date_before_repeating_rows() -> None:
    dates = np.repeat(np.arange(2), 5)
    available = np.ones_like(dates, dtype=bool)
    sampler = DateGroupedBatchSampler(
        dates,
        available,
        batch_size=12,
        dates_per_batch=2,
        seed=9,
        samples_per_epoch=12,
    )
    batch = np.asarray(next(iter(sampler)))

    for date in np.unique(dates[batch]):
        assert set(np.flatnonzero(dates == date)).issubset(set(batch[dates[batch] == date]))
