"""A constant regression baseline fitted only from explicitly selected IDs."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
from numbers import Real


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a real numeric scalar")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return float(value)


@dataclass(frozen=True)
class TrainingMeanBaseline:
    mean: float
    training_ids: tuple[str, ...]

    @classmethod
    def fit(
        cls, records: Iterable[dict[str, object]], training_ids: Sequence[str]
    ) -> "TrainingMeanBaseline":
        ids = tuple(training_ids)
        if not ids:
            raise ValueError("training IDs must not be empty")
        if len(ids) != len(set(ids)):
            raise ValueError("training IDs must be unique")

        wanted = set(ids)
        selected_targets = {}
        seen_ids = set()
        for record in records:
            record_id = record.get("record_id")
            if not isinstance(record_id, str) or not record_id.strip():
                raise ValueError("each record must have a non-empty string record_id")
            if record_id in seen_ids:
                raise ValueError(f"duplicate record ID: {record_id}")
            seen_ids.add(record_id)
            if record_id in wanted:
                if "target" not in record:
                    raise ValueError(f"training target missing for {record_id}")
                selected_targets[record_id] = _finite_number(
                    record["target"], f"training target for {record_id}"
                )

        missing = [record_id for record_id in ids if record_id not in selected_targets]
        if missing:
            raise ValueError(f"training records not found: {', '.join(missing)}")
        mean = sum(selected_targets[record_id] for record_id in ids) / len(ids)
        return cls(mean=mean, training_ids=ids)

    def predict(self, row_count: int) -> tuple[float, ...]:
        if isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 0:
            raise ValueError("row_count must be a non-negative integer")
        return (self.mean,) * row_count


def mean_absolute_error(
    actual: Sequence[Real], predicted: Sequence[Real]
) -> float:
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted values must have equal length")
    if not actual:
        raise ValueError("MAE requires at least one value")
    errors = [
        abs(_finite_number(actual_value, "actual target") -
            _finite_number(predicted_value, "prediction"))
        for actual_value, predicted_value in zip(actual, predicted)
    ]
    return sum(errors) / len(errors)
