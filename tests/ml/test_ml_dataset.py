"""Tests for supervised-learning dataset construction."""
import pandas as pd
import pytest

from datetime import datetime, timedelta

from core import Bar, PriceSeries
from ml.dataset import build_ml_dataset


def make_series(closes: list[float]) -> PriceSeries:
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


def test_build_features_and_aligned_targets() -> None:
    series = make_series([100.0, 102.0, 101.0, 104.0])

    dataset = build_ml_dataset(
        series,
        horizon=1,
        threshold=0.01,
        return_periods=[1],
        atr_period=2,
    )

    assert list(dataset.columns) == [
        "return_1",
        "true_range",
        "atr_2",
        "future_return_1",
        "direction_1",
    ]
    assert len(dataset) == len(series)

    assert dataset["future_return_1"].iloc[0] == pytest.approx(0.02)
    assert dataset["direction_1"].iloc[0] == 1
    assert dataset["future_return_1"].iloc[-1] != dataset["future_return_1"].iloc[-1]


def test_supports_custom_horizon() -> None:
    series = make_series([100.0, 102.0, 105.0, 103.0])

    dataset = build_ml_dataset(
        series,
        horizon=2,
        threshold=0.01,
    )

    assert dataset["future_return_2"].iloc[0] == pytest.approx(0.05)
    assert dataset["direction_2"].iloc[0] == 1


def test_preserves_missing_targets_at_end() -> None:
    series = make_series([100.0, 102.0, 105.0, 103.0])

    dataset = build_ml_dataset(series, horizon=2)

    assert pd.isna(dataset["future_return_2"].iloc[-1])
    assert pd.isna(dataset["future_return_2"].iloc[-2])
    assert pd.isna(dataset["direction_2"].iloc[-1])
    assert pd.isna(dataset["direction_2"].iloc[-2])


def test_uses_custom_direction_threshold() -> None:
    series = make_series([100.0, 100.5, 102.0])

    dataset = build_ml_dataset(
        series,
        threshold=0.01,
    )

    assert dataset["direction_1"].iloc[0] == 0
    assert dataset["direction_1"].iloc[1] == 1


def test_builds_dataset_from_empty_series() -> None:
    dataset = build_ml_dataset(PriceSeries([]))

    assert dataset.empty
    assert list(dataset.columns) == [
        "return_1",
        "true_range",
        "atr_14",
        "future_return_1",
        "direction_1",
    ]