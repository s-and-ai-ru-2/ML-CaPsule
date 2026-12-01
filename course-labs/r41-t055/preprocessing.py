"""Training-only standardization with a transform-only held-out API."""

from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
from numbers import Real

from fixture import SYNTHETIC_POINTS, TRAIN_IDS


def _numeric_pair(values: Sequence[Real]) -> tuple[float, float]:
    if len(values) != 2:
        raise ValueError("each point must contain exactly two features")
    pair = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("features must be real numeric scalars")
        if not math.isfinite(value):
            raise ValueError("features must be finite")
        pair.append(float(value))
    return pair[0], pair[1]


@dataclass(frozen=True)
class TransformedBatch:
    values: array
    shape: tuple[int, int]

    @property
    def dtype(self) -> str:
        return "float64" if self.values.typecode == "d" else "unknown"

    def rows(self) -> tuple[tuple[float, float], ...]:
        return tuple(
            (self.values[index], self.values[index + 1])
            for index in range(0, len(self.values), 2)
        )


@dataclass(frozen=True)
class FittedStandardizer:
    means: tuple[float, float]
    scales: tuple[float, float]
    training_ids: tuple[str, ...]

    def transform(self, points: Iterable[Sequence[Real]]) -> TransformedBatch:
        transformed = array("d")
        row_count = 0
        for point in points:
            x1, x2 = _numeric_pair(point)
            transformed.append((x1 - self.means[0]) / self.scales[0])
            transformed.append((x2 - self.means[1]) / self.scales[1])
            row_count += 1
        return TransformedBatch(values=transformed, shape=(row_count, 2))


def fit_standardizer(
    records: Iterable[dict[str, object]],
    training_ids: Sequence[str] = TRAIN_IDS,
) -> FittedStandardizer:
    """Fit from the fixture's training IDs only; reject held-out IDs as fit input."""
    ids = tuple(training_ids)
    if len(ids) != len(TRAIN_IDS) or set(ids) != set(TRAIN_IDS):
        raise ValueError("fit IDs must be exactly the fixture's training IDs")

    wanted = set(ids)
    training_points = {}
    seen_ids = set()
    for record in records:
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError("each point must have a non-empty string record_id")
        if record_id in seen_ids:
            raise ValueError(f"duplicate record ID: {record_id}")
        seen_ids.add(record_id)
        if record_id not in wanted:
            continue
        if "x1" not in record or "x2" not in record:
            raise ValueError(f"training features missing for {record_id}")
        training_points[record_id] = _numeric_pair((record["x1"], record["x2"]))

    missing = [record_id for record_id in ids if record_id not in training_points]
    if missing:
        raise ValueError(f"training points not found: {', '.join(missing)}")

    columns = tuple(
        tuple(training_points[record_id][column] for record_id in ids)
        for column in range(2)
    )
    means = tuple(sum(column) / len(column) for column in columns)
    scales = tuple(
        math.sqrt(sum((value - mean) ** 2 for value in column) / len(column))
        or 1.0
        for column, mean in zip(columns, means)
    )
    return FittedStandardizer(means=means, scales=scales, training_ids=ids)
