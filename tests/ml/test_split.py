"""Tests for chronological time-series splitting."""

import pandas as pd
import pytest

from ml.split import split_time_series


def test_splits_data_chronologically() -> None:
    X = pd.DataFrame({"return_1": range(100)})
    y = pd.Series(range(100), name="target")

    X_train, X_val, X_test, y_train, y_val, y_test = (
        split_time_series(X, y)
    )

    assert len(X_train) == 70
    assert len(X_val) == 15
    assert len(X_test) == 15

    assert X_train.index.tolist() == list(range(70))
    assert X_val.index.tolist() == list(range(70, 85))
    assert X_test.index.tolist() == list(range(85, 100))

    assert y_train.tolist() == list(range(70))
    assert y_val.tolist() == list(range(70, 85))
    assert y_test.tolist() == list(range(85, 100))


def test_supports_custom_split_sizes() -> None:
    X = pd.DataFrame({"return_1": range(20)})
    y = pd.Series(range(20))

    X_train, X_val, X_test, y_train, y_val, y_test = (
        split_time_series(
            X,
            y,
            train_size=0.6,
            validation_size=0.2,
        )
    )

    assert len(X_train) == 12
    assert len(X_val) == 4
    assert len(X_test) == 4


def test_preserves_original_indices() -> None:
    index = [10, 20, 30, 40, 50, 60]
    X = pd.DataFrame({"return_1": range(6)}, index=index)
    y = pd.Series(range(6), index=index)

    X_train, X_val, X_test, y_train, y_val, y_test = (
        split_time_series(
            X,
            y,
            train_size=0.5,
            validation_size=0.25,
        )
    )

    assert X_train.index.tolist() == [10, 20, 30]
    assert X_val.index.tolist() == [40]
    assert X_test.index.tolist() == [50, 60]

    assert X_train.index.equals(y_train.index)
    assert X_val.index.equals(y_val.index)
    assert X_test.index.equals(y_test.index)


def test_does_not_modify_original_data() -> None:
    X = pd.DataFrame({"return_1": range(10)})
    y = pd.Series(range(10))

    original_X = X.copy(deep=True)
    original_y = y.copy(deep=True)

    split_time_series(X, y)

    pd.testing.assert_frame_equal(X, original_X)
    pd.testing.assert_series_equal(y, original_y)


def test_rejects_mismatched_indices() -> None:
    X = pd.DataFrame({"return_1": range(5)})
    y = pd.Series(range(5), index=[1, 2, 3, 4, 5])

    with pytest.raises(ValueError):
        split_time_series(X, y)


@pytest.mark.parametrize(
    ("train_size", "validation_size"),
    [
        (0, 0.2),
        (-0.1, 0.2),
        (0.7, 0),
        (0.7, -0.1),
        (0.8, 0.3),
        (1.0, 0.0),
    ]
)
def test_rejects_invalid_split_sizEs(
    train_size: float,
    validation_size: float,
) -> None:
    X = pd.DataFrame({"return_1": range(10)})
    y = pd.Series(range(10))

    with pytest.raises(ValueError):
        split_time_series(
            X,
            y,
            train_size=train_size,
            validation_size=validation_size,
        )


def test_rejects_fewer_than_three_observations() -> None:
    X = pd.DataFrame({"return_1": [0.01, 0.02]})
    y = pd.Series([1, 0])

    with pytest.raises(ValueError):
        split_time_series(X, y)
