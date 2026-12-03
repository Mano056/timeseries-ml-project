"""Tests for future-return targets."""

from datetime import datetime, timedelta

import pytest

from core import Bar, PriceSeries
from targets.returns import calculate_future_returns


def make_series(closes: list[float]) -> PriceSeries:
    """Create a price series with the supplied closing prices."""
    bars = []

    for i, close in enumerate(closes):
        bars.append(
            Bar(
                timestamp=datetime(2024, 1, 1) + timedelta(minutes=i),
                open=close,
                high=close + 1,
                low=close - 1,
                close=close,
                volume=1000,
            )
        )
    return PriceSeries(bars)


def test_calculate_one_bar_future_return() -> None:
    series = make_series([100.0, 102.0, 101.0])

    targets = calculate_future_returns(series)

    assert targets[0] == pytest.approx(0.02)
    assert targets[1] == pytest.approx((101.0 / 102.0) - 1)
    assert targets[2] is None


def test_calculate_five_bars_future_return() -> None:
    series = make_series(
        [100.0, 102.0, 101.0, 103.0, 104.0, 105.0, 107.0]
    )

    targets = calculate_future_returns(series, horizon=5)

    assert targets[:2] == pytest.approx([0.05, 107.0 / 102.0 - 1])
    assert targets[2:] == [None, None, None, None, None]


def test_output_length_matches_input() -> None:
    series = make_series([100.0, 102.0, 101.0, 104.0])

    targets = calculate_future_returns(series)

    assert len(targets) == len(series)


def test_empty_series_returns_empty_list() -> None:
    series = make_series([])

    assert calculate_future_returns(series) == []


def test_horizon_larger_than_series_returns_none_values() -> None:
    series = make_series([100.0, 102.0, 105.0])

    targets = calculate_future_returns(series, horizon=5)

    assert targets == [None, None, None]


def test_rejects_zero_horizon() -> None:
    series = make_series([100.0, 102.0, 105.0])

    with pytest.raises(ValueError):
        calculate_future_returns(series, horizon=0)


def test_rejects_negative_horizon() -> None:
    series = make_series([100.0, 102.0, 105.0])

    with pytest.raises(ValueError):
        calculate_future_returns(series, horizon=-1)


def test_calculation_does_not_modify_price_series() -> None:
    series = make_series([100.0, 102.0, 101.0])
    original_closes = series.closes
    original_timestamps = series.timestamps

    calculate_future_returns(series)

    assert series.closes == original_closes
    assert series.timestamps == original_timestamps
