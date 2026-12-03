"""Tests for direction classification targets."""

import pytest

from targets.direction import calculate_direction_targets


def test_classifies_up_down_and_neutral_returns() -> None:
    returns = [0.005, -0.005, 0.0005, -0.0005, 0.0]

    targets = calculate_direction_targets(returns)

    assert targets == [1, -1, 0, 0, 0]


def test_uses_custom_threshold() -> None:
    returns = [0.02, -0.02, 0.005, -0.005]

    targets = calculate_direction_targets(
        returns,
        threshold=0.01,
    )

    assert targets == [1, -1, 0, 0]


def test_values_equal_to_threshold_are_neutral() -> None:
    returns = [0.001, -0.001]

    targets = calculate_direction_targets(
        returns,
        threshold=0.001,
    )

    assert targets == [0, 0]


def test_preserves_none_values() -> None:
    returns = [0.005, None, -0.005, None]

    targets = calculate_direction_targets(returns)

    assert targets == [1, None, -1, None]


def test_empty_returns_produce_empty_targets() -> None:
    assert calculate_direction_targets([]) == []


def test_rejects_negative_threshold() -> None:
    with pytest.raises(ValueError):
        calculate_direction_targets([0.01, -0.01], threshold=-0.001)


def test_rejects_zero_threshold() -> None:
    with pytest.raises(ValueError):
        calculate_direction_targets([0.01, -0.01], threshold=0)
        