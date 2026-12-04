"""Chronological splitting for time-series data."""

import pandas as pd


def split_time_series(
        X: pd.DataFrame,
        y: pd.Series,
        train_size: float = 0.70,
        validation_size: float = 0.15,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """Split features and targets into chronological subsets.

    The remaining observations are assigned to the test set.
    Data is never shuffled, and original indices are preserved.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        train_size: Proportion of observations for training.
        validation_size: Proportion of observations for validation.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test

    Raises:
        ValueError: If inputs are misaligned, split proportions are
            invalid, or fewer than three observations are provided.
    """
    if not X.index.equals(y.index):
        raise ValueError("X and y must have matching indices.")

    if train_size <= 0 or validation_size <= 0:
        raise ValueError("Training and validation sizes must be positive.")

    if train_size + validation_size >= 1:
        raise ValueError(
            "Training and validation sizes must sum to less than 1."
        )

    if len(X) < 3:
        raise ValueError("At least three observations are required.")

    train_end = int(len(X) * train_size)
    validation_end = train_end + int(len(X) * validation_size)

    if (
        train_end < 1
        or validation_end <= train_end
        or validation_end >= len(X)
    ):
        raise ValueError(
            "Split sizes must produce non-empty training, validation, "
            "and test sets."
        )

    X_train = X.iloc[:train_end]
    X_val = X.iloc[train_end:validation_end]
    X_test = X.iloc[validation_end:]

    y_train = y.iloc[:train_end]
    y_val = y.iloc[train_end:validation_end]
    y_test = y.iloc[validation_end:]

    return X_train, X_val, X_test, y_train, y_val, y_test
