"""Direction classification targets."""


def calculate_direction_targets(
        future_returns: list[float | None],
        threshold: float = 0.001,
) -> list[int | None]:
    """Convert future returns into up, neutral, and down labels.

    Values greater than the threshold are classified as 1 (up).
    Values less than the negative threshold are classified as -1 (down).
    Values within the threshold range are classified as 0 (neutral).
    Missing values remain None.

    Args:
        future_returns: Future returns to classify.
        threshold: Minimum absolute return required for a directional label.

    Returns:
        A list containing 1 (up), 0 (neutral), -1 (down), or None.

    Raises:
        ValueError: If threshold is not greater than zero.
    """
    if threshold <= 0:
        raise ValueError("threshold must be greater than 0")

    targets: list[int | None] = []

    for value in future_returns:
        if value is None:
            targets.append(None)
        elif value > threshold:
            targets.append(1)
        elif value < -threshold:
            targets.append(-1)
        else:
            targets.append(0)

    return targets
