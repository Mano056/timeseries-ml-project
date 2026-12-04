"""Training data preparation."""

import pandas as pd


def prepare_training_data(
        dataset: pd.DataFrame,
        target_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features and target, removing rows with missing values.

    Args:
        dataset: DataFrame containing feature and target columns.
        target_column: Name of the column to use as the target.

    Returns:
        A tuple containing the feature DataFrame (X) and target Series (y).
        Rows with missing values are removed, while original indices
        and chronological order are preserved.

    Raises:
        ValueError: If the target column does not exist or no feature
            columns remain.
    """
    if target_column not in dataset.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in dataset."
        )

    feature_columns = [
        column for column in dataset.columns
        if column != target_column
    ]

    if not feature_columns:
        raise ValueError("Dataset must contain at least one feature column.")

    clean_dataset = dataset.dropna(
        subset=feature_columns + [target_column]
    )

    X = clean_dataset[feature_columns]
    y = clean_dataset[target_column]

    return X, y
