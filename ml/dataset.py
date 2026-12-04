"""Supervised-learning dataset construction."""

import pandas as pd

from core import PriceSeries
from features.dataset import build_feature_dataset
from indicators.base import Indicator
from targets.direction import calculate_direction_targets
from targets.returns import calculate_future_returns


def build_ml_dataset(
        price_series: PriceSeries,
        horizon: int = 1,
        threshold: float = 0.001,
        return_periods: list[int] | None = None,
        atr_period: int = 14,
        indicators: list[Indicator] | None = None,
) -> pd.DataFrame:
    """Build a dataset containing features and aligned targets.

    Feature and target rows remain aligned with the original price bars.
    The final 'horizon' rows have missing target values because future
    closing prices are unavailable.

    Args:
        price_series: Price data used to calculate features and targets.
        horizon: Number of bars ahead for the future-return target.
        threshold: Minimum absolute future return for a directional label.
        return_periods: Periods for percentage-return features.
        atr_period: Period used to calculate Average True Range.
        indicators: Additional technical indicators to calculate.

    Returns:
        A DataFrame containing feature, future-return, and direction columns.
    """
    dataset = build_feature_dataset(
        price_series,
        return_periods=return_periods,
        atr_period=atr_period,
        indicators=indicators,
    )

    future_returns = calculate_future_returns(
        price_series,
        horizon=horizon,
    )
    direction_targets = calculate_direction_targets(
        future_returns,
        threshold=threshold,
    )

    dataset[f"future_return_{horizon}"] = future_returns
    dataset[f"direction_{horizon}"] = direction_targets

    return dataset
