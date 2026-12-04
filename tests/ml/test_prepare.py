"""Tests for preparing supervised-learning data."""

import pandas as pd
import pytest

from ml.prepare import prepare_training_data


def test_separates_features_and_target() -> None:
    dataset = pd.DataFrame({
        "return_1": [0.01, 0.02, 0.03],
        "atr_14": [1.0, 1.2, 1.4],
        "direction_1": [1, 0, -1],
    })

    X, y = prepare_training_data(
        dataset,
        target_column="direction_1",
    )

    assert list(X.columns) == ["return_1", "atr_14"]
    assert y.name == "direction_1"
    assert y.tolist() == [1, 0, -1]


def test_removes_rows_with_missing_values() -> None:
    dataset = pd.DataFrame({
        "return_1": [0.01, None, 0.03, 0.04],
        "atr_14": [1.0, 1.2, None, 1.4],
        "direction_1": [1, 0, -1, None],
    })

    X, y = prepare_training_data(
        dataset,
        target_column="direction_1",
    )

    assert len(X) == 1
    assert len(y) == 1
    assert X.index.tolist() == [0]
    assert y.tolist() == [1]


def test_preserves_chronological_order_and_indices() -> None:
    dataset = pd.DataFrame({
        "return_1": [0.01, None, 0.03, 0.04],
        "direction_1": [1, 0, -1, 1],
    })

    X, y = prepare_training_data(
        dataset,
        target_column="direction_1",
    )

    assert X.index.tolist() == [0, 2, 3]
    assert y.index.tolist() == [0, 2, 3]


def test_does_not_modify_original_dataset() -> None:
    dataset = pd.DataFrame({
        "return_1": [0.01, None, 0.03],
        "direction_1": [1, 0, -1],
    })
    original = dataset.copy(deep=True)

    prepare_training_data(
        dataset,
        target_column="direction_1",
    )

    pd.testing.assert_frame_equal(dataset, original)


def test_rejects_missing_target_column() -> None:
    dataset = pd.DataFrame({
        "return_1": [0.01, 0.02],
    })

    with pytest.raises(ValueError):
        prepare_training_data(
            dataset,
            target_column="direction_1",
        )


def test_rejects_dataset_without_feature_columns() -> None:
    dataset = pd.DataFrame({
        "direction_1": [1, 0, -1],
    })

    with pytest.raises(ValueError):
        prepare_training_data(
            dataset,
            target_column="direction_1",
        )
