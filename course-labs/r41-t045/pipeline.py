"""Explicit training-only numeric preprocessing contract for Iris - k-NN (R41-T045).

This module implements the bounded preprocessing-contract component for task R41-T045:
- Validates record schema (`record_id`, `group_id`, `x1`, `x2`, `label`), explicit
  `feature_order=("x1", "x2")`, allowed label set `{0, 1}`, and missing-value rejection.
- Enforces stratified, group-disjoint train/validation/test separation and rejects
  contamination fixtures where held-out IDs/groups leak into training or vice versa.
- Implements `NumericPreprocessor`, which fits standardization statistics (`mean_`,
  `scale_`) strictly on training rows, locks fitted parameters, and prevents fitting on
  held-out data through the public `transform` interface.
- Evaluates a CPU-only deterministic `KNNClassifier(k=3)` on transformed `float64` arrays.

Note: The included eight-row fixture is synthetic data for pipeline verification only,
not observations from the UCI Iris dataset.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np

REQUIRED_FIELDS: tuple[str, ...] = ("record_id", "group_id", "x1", "x2", "label")
FEATURE_ORDER: tuple[str, str] = ("x1", "x2")
ALLOWED_LABELS: frozenset[int] = frozenset({0, 1})
MISSING_VALUE_POLICY: str = "reject"
SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")
DEFAULT_FIXTURE_PATH: Path = Path(__file__).resolve().parent / "fixture.json"


class ContaminationError(ValueError):
    """Raised when held-out records/groups contaminate training or violate split isolation."""


def _validate_finite_float(value: Any, *, field: str, rec_id: str) -> float:
    """Enforce strict finite numeric scalar under the 'reject' missing-value policy."""
    if value is None:
        raise ValueError(f"{rec_id}.{field}: missing value rejected under policy '{MISSING_VALUE_POLICY}'")
    if isinstance(value, bool):
        raise ValueError(f"{rec_id}.{field}: bool is not valid numeric input")
    if isinstance(value, str):
        raise ValueError(f"{rec_id}.{field}: text value {value!r} is not valid numeric input")
    if not isinstance(value, (int, float)):
        raise ValueError(
            f"{rec_id}.{field}: expected scalar int or float, got {type(value).__name__}"
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(
            f"{rec_id}.{field}: non-finite value {value!r} rejected under policy '{MISSING_VALUE_POLICY}'"
        )
    return fval


def validate_records(
    records: Sequence[Mapping[str, Any]],
    *,
    allowed_labels: frozenset[int] = ALLOWED_LABELS,
    require_labels: bool = True,
) -> list[dict[str, Any]]:
    """Validate schema, numeric missing-value policy, and allowed label set."""
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be a sequence of mappings")

    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"row {idx}: record must be a mapping")

        expected_keys = set(REQUIRED_FIELDS) if require_labels else set(REQUIRED_FIELDS) - {"label"}
        missing = sorted(expected_keys - set(rec.keys()))
        if missing:
            raise ValueError(f"row {idx}: missing required field(s) {missing}")

        extra = sorted(set(rec.keys()) - set(REQUIRED_FIELDS))
        if extra:
            raise ValueError(f"row {idx}: unexpected field(s) {extra}")

        rec_id = rec["record_id"]
        if not isinstance(rec_id, str) or not rec_id.strip():
            raise ValueError(f"row {idx}: record_id must be a non-empty string")
        if rec_id in seen_ids:
            raise ValueError(f"row {idx}: duplicate record_id '{rec_id}'")
        seen_ids.add(rec_id)

        group_id = rec["group_id"]
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"row {idx} ({rec_id}): group_id must be a non-empty string")

        x1 = _validate_finite_float(rec["x1"], field="x1", rec_id=rec_id)
        x2 = _validate_finite_float(rec["x2"], field="x2", rec_id=rec_id)

        row_out: dict[str, Any] = {
            "record_id": rec_id,
            "group_id": group_id,
            "x1": x1,
            "x2": x2,
        }
        if "label" in rec:
            lbl = rec["label"]
            if isinstance(lbl, bool) or not isinstance(lbl, int) or lbl not in allowed_labels:
                raise ValueError(
                    f"row {idx} ({rec_id}): label {lbl!r} not in allowed label set {sorted(allowed_labels)}"
                )
            row_out["label"] = lbl

        validated.append(row_out)
    return validated


def validate_stratified_splits(
    records: Sequence[Mapping[str, Any]],
    splits: Mapping[str, Sequence[str]],
) -> dict[str, list[dict[str, Any]]]:
    """Enforce disjoint, group-isolated, stratified train/validation/test splits."""
    by_id = {rec["record_id"]: dict(rec) for rec in records}
    assigned_records: dict[str, str] = {}
    assigned_groups: dict[str, str] = {}
    partitioned: dict[str, list[dict[str, Any]]] = {}

    for split_name in SPLIT_NAMES:
        if split_name not in splits:
            raise ContaminationError(f"Missing required split '{split_name}'")
        ids = list(splits[split_name])
        if not ids:
            raise ContaminationError(f"Split '{split_name}' must not be empty")

        rows: list[dict[str, Any]] = []
        for rec_id in ids:
            if rec_id not in by_id:
                raise ContaminationError(
                    f"Split '{split_name}' references unknown record_id '{rec_id}'"
                )
            if rec_id in assigned_records:
                raise ContaminationError(
                    f"Contamination: record_id '{rec_id}' appears in both "
                    f"'{assigned_records[rec_id]}' and '{split_name}'"
                )
            row = by_id[rec_id]
            grp = str(row["group_id"])
            if grp in assigned_groups and assigned_groups[grp] != split_name:
                raise ContaminationError(
                    f"Contamination: group_id '{grp}' appears in both "
                    f"'{assigned_groups[grp]}' and '{split_name}'"
                )
            assigned_records[rec_id] = split_name
            assigned_groups[grp] = split_name
            rows.append(row)
        partitioned[split_name] = rows

    unassigned = sorted(set(by_id.keys()) - set(assigned_records.keys()))
    if unassigned:
        raise ContaminationError(f"Unassigned record_id(s) omitted from splits: {unassigned}")
    return partitioned


def assert_no_split_contamination(
    train_records: Sequence[Mapping[str, Any]],
    heldout_records: Sequence[Mapping[str, Any]],
) -> None:
    """Reject any overlap of record_id or group_id between training and held-out records."""
    train_ids = {r["record_id"] for r in train_records}
    train_groups = {r["group_id"] for r in train_records}
    for rec in heldout_records:
        if rec["record_id"] in train_ids:
            raise ContaminationError(
                f"Contamination detected: held-out record_id '{rec['record_id']}' is present in training data"
            )
        if rec["group_id"] in train_groups:
            raise ContaminationError(
                f"Contamination detected: held-out group_id '{rec['group_id']}' is present in training data"
            )


class NumericPreprocessor:
    """Training-only standardization preprocessor with immutable fitted state.

    The public `transform` method strictly reads frozen `mean_` and `scale_` arrays
    and cannot refit or mutate statistics from held-out data.
    """

    def __init__(
        self,
        *,
        feature_order: tuple[str, ...] = FEATURE_ORDER,
        missing_policy: str = MISSING_VALUE_POLICY,
    ) -> None:
        if tuple(feature_order) != FEATURE_ORDER:
            raise ValueError(
                f"Invalid feature_order {feature_order!r}; expected exact order {FEATURE_ORDER}"
            )
        if missing_policy != MISSING_VALUE_POLICY:
            raise ValueError(f"Unsupported missing_policy {missing_policy!r}")
        self.feature_order: tuple[str, ...] = tuple(feature_order)
        self.missing_policy: str = missing_policy
        self._mean: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._fitted_record_ids: frozenset[str] = frozenset()
        self._fitted_group_ids: frozenset[str] = frozenset()

    @property
    def is_fitted(self) -> bool:
        """Return True once training statistics have been frozen."""
        return self._mean is not None and self._scale is not None

    @property
    def mean_(self) -> np.ndarray:
        """Return a read-only copy of the training feature means (float64)."""
        if self._mean is None:
            raise RuntimeError("NumericPreprocessor is not fitted")
        return self._mean.copy()

    @property
    def scale_(self) -> np.ndarray:
        """Return a read-only copy of the training feature scales (float64)."""
        if self._scale is None:
            raise RuntimeError("NumericPreprocessor is not fitted")
        return self._scale.copy()

    def _extract_matrix(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        feature_order: Sequence[str],
    ) -> np.ndarray:
        """Validate feature order and convert validated records into float64 matrix."""
        if tuple(feature_order) != self.feature_order:
            raise ValueError(
                f"Feature order mismatch: got {tuple(feature_order)!r}, expected {self.feature_order!r}"
            )
        validated = validate_records(records, require_labels=False)
        if not validated:
            raise ValueError("Cannot extract matrix from empty records")
        matrix = np.array(
            [[row[col] for col in self.feature_order] for row in validated],
            dtype=np.float64,
        )
        return matrix

    def fit(
        self,
        train_records: Sequence[Mapping[str, Any]],
        *,
        split_name: str = "train",
        feature_order: Sequence[str] = FEATURE_ORDER,
    ) -> "NumericPreprocessor":
        """Fit mean and population std strictly on training rows, then freeze parameters."""
        if split_name != "train":
            raise ContaminationError(
                f"Refusing to fit preprocessor on non-training split '{split_name}'"
            )
        if self.is_fitted:
            raise RuntimeError("NumericPreprocessor is already fitted and frozen")

        validated = validate_records(train_records, require_labels=True)
        matrix = self._extract_matrix(validated, feature_order=feature_order)

        mean = matrix.mean(axis=0).astype(np.float64)
        std = matrix.std(axis=0).astype(np.float64)
        scale = np.where(std == 0.0, 1.0, std).astype(np.float64)

        mean.setflags(write=False)
        scale.setflags(write=False)
        self._mean = mean
        self._scale = scale
        self._fitted_record_ids = frozenset(r["record_id"] for r in validated)
        self._fitted_group_ids = frozenset(r["group_id"] for r in validated)
        return self

    def transform(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        feature_order: Sequence[str] = FEATURE_ORDER,
    ) -> np.ndarray:
        """Transform records using frozen training parameters (never fits on inputs)."""
        if not self.is_fitted or self._mean is None or self._scale is None:
            raise RuntimeError("NumericPreprocessor must be fitted on training data before transform")
        matrix = self._extract_matrix(records, feature_order=feature_order)
        transformed = ((matrix - self._mean) / self._scale).astype(np.float64)
        return transformed


class KNNClassifier:
    """Minimal CPU-only Euclidean k-NN classifier on preprocessed float64 arrays."""

    def __init__(self, *, k: int = 3) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self._X_train: np.ndarray | None = None
        self._y_train: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, y_train: Sequence[int]) -> "KNNClassifier":
        """Store preprocessed training array and integer labels."""
        if X_train.ndim != 2 or X_train.shape[0] < self.k:
            raise ValueError(f"Need at least k={self.k} training rows in 2D array")
        if len(y_train) != X_train.shape[0]:
            raise ValueError("X_train and y_train row counts must match")
        self._X_train = np.array(X_train, dtype=np.float64, copy=True)
        self._y_train = np.array(y_train, dtype=np.int64, copy=True)
        return self

    def predict(self, X: np.ndarray) -> list[int]:
        """Predict labels via k-nearest Euclidean neighbors (ties break to smallest label)."""
        if self._X_train is None or self._y_train is None:
            raise RuntimeError("KNNClassifier must be fitted before predict")
        preds: list[int] = []
        for row in X:
            dists = np.linalg.norm(self._X_train - row, axis=1)
            nearest_idx = np.argsort(dists, kind="stable")[: self.k]
            counts = Counter(int(self._y_train[idx]) for idx in nearest_idx)
            winner = min(counts.keys(), key=lambda lbl: (-counts[lbl], lbl))
            preds.append(winner)
        return preds


def load_fixture(fixture_path: Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    """Load the synthetic eight-row Iris k-NN preprocessing fixture."""
    with Path(fixture_path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or "records" not in payload or "splits" not in payload:
        raise ValueError("Fixture JSON must contain 'records' and 'splits'")
    return payload


def run_pipeline(
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Run training-only preprocessing and k-NN verification on the synthetic fixture."""
    rng = random.Random(seed)
    _ = rng.random()

    payload = load_fixture(fixture_path)
    validated = validate_records(payload["records"])
    splits = validate_stratified_splits(validated, payload["splits"])
    assert_no_split_contamination(splits["train"], splits["validation"] + splits["test"])

    prep = NumericPreprocessor(feature_order=tuple(payload["feature_order"]))
    prep.fit(splits["train"], split_name="train", feature_order=FEATURE_ORDER)

    transformed = {
        split_name: prep.transform(splits[split_name], feature_order=FEATURE_ORDER)
        for split_name in SPLIT_NAMES
    }
    knn = KNNClassifier(k=3).fit(
        transformed["train"], [r["label"] for r in splits["train"]]
    )

    split_reports: dict[str, Any] = {}
    for split_name in SPLIT_NAMES:
        rows = splits[split_name]
        y_true = [int(r["label"]) for r in rows]
        y_pred = knn.predict(transformed[split_name])
        correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
        split_reports[split_name] = {
            "count": len(rows),
            "shape": list(transformed[split_name].shape),
            "dtype": str(transformed[split_name].dtype),
            "values": [[round(float(v), 9) for v in row] for row in transformed[split_name]],
            "truth": y_true,
            "prediction": y_pred,
            "accuracy": correct / len(rows),
        }

    return {
        "task_id": "R41-T045",
        "fixture_name": payload.get("fixture_name"),
        "fixture_label": payload.get("fixture_label"),
        "is_synthetic": bool(payload.get("is_synthetic", False)),
        "evaluation_scope": "pipeline_verification_only_not_real_world_performance",
        "seed": seed,
        "feature_order": list(FEATURE_ORDER),
        "missing_value_policy": MISSING_VALUE_POLICY,
        "split_ids": {k: [r["record_id"] for r in v] for k, v in splits.items()},
        "fitted_params": {
            "mean": [float(v) for v in prep.mean_],
            "scale": [float(v) for v in prep.scale_],
        },
        "splits": split_reports,
    }


def main() -> int:
    """CLI entrypoint printing preprocessing verification JSON output."""
    print(json.dumps(run_pipeline(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
