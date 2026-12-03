"""Target-generation functions for market data."""

from core import PriceSeries


def calculate_future_returns(
        price_series: PriceSeries,
        horizon: int = 1,
) -> list[float | None]:
    """Calculate percentage returns over a future number of bars.

    The final 'horizon' values are None because future closing
    prices are unavailable.

    Args:
        price_series: The price data used to calculate targets.
        horizon: Number of bars into the future.

    Returns:
        A list of future percentage returns aligned with the
        original price series.

    Raises:
        ValueError: If horizon is less than 1.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")

    closes = price_series.closes
    targets: list[float | None] = []

    for i in range(len(closes)):
        future_index = i + horizon

        if future_index >= len(closes):
            targets.append(None)
            continue

        current_close = closes[i]
        future_close = closes[future_index]

        targets.append((future_close / current_close) - 1)

    return targets
