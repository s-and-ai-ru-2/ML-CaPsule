"""Small explicit metric implementations for deterministic pipeline tests."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from numbers import Real


@dataclass(frozen=True)
class BinaryMetrics:
    precision: float
    recall: float
    true_positives: int
    false_positives: int
    false_negatives: int
    averaging: str = "binary"
    positive_label: int = 1
    zero_division: float = 0.0


def binary_precision_recall(
    truth: Sequence[int], predictions: Sequence[int]
) -> BinaryMetrics:
    """Compute binary metrics for positive label 1; undefined ratios equal 0.0."""
    if len(truth) != len(predictions):
        raise ValueError("truth and predictions must have equal length")
    if not truth:
        raise ValueError("classification metrics require at least one label")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1)
        for value in truth
    ):
        raise ValueError("truth labels must be binary integers 0 or 1")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1)
        for value in predictions
    ):
        raise ValueError("predicted labels must be binary integers 0 or 1")

    true_positives = sum(
        actual == 1 and predicted == 1
        for actual, predicted in zip(truth, predictions)
    )
    false_positives = sum(
        actual == 0 and predicted == 1
        for actual, predicted in zip(truth, predictions)
    )
    false_negatives = sum(
        actual == 1 and predicted == 0
        for actual, predicted in zip(truth, predictions)
    )
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives

    precision = (
        true_positives / precision_denominator if precision_denominator else 0.0
    )
    recall = true_positives / recall_denominator if recall_denominator else 0.0
    return BinaryMetrics(
        precision=precision,
        recall=recall,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
    )


def mean_absolute_error(
    truth: Sequence[Real], predictions: Sequence[Real]
) -> float:
    if len(truth) != len(predictions):
        raise ValueError("truth and predictions must have equal length")
    if not truth:
        raise ValueError("MAE requires at least one value")
    errors = []
    for actual, predicted in zip(truth, predictions):
        if (
            isinstance(actual, bool)
            or isinstance(predicted, bool)
            or not isinstance(actual, Real)
            or not isinstance(predicted, Real)
        ):
            raise ValueError("MAE values must be real numeric scalars")
        if not math.isfinite(actual) or not math.isfinite(predicted):
            raise ValueError("MAE values must be finite")
        errors.append(abs(float(actual) - float(predicted)))
    return sum(errors) / len(errors)
