"""Metric correctness verification for Fashion-MNIST RF baseline (R41-T044).

This module implements the bounded metric-correctness component for task R41-T044:
- Validates the 4x4 grayscale image fixture (`record_id`, `group_id`, `pixels`, `label`)
  and enforces group-disjoint train/validation/test separation.
- Implements classification metrics (`accuracy`, `precision`, `recall`, `f1`) with
  explicit `average` (`"binary"`, `"macro"`, `"micro"`) and explicit `zero_division`
  behavior (`0.0`, `1.0`, or `"raise"`), plus independent cross-check calculation.
- Implements `compute_regression_mae` for the canonical regression metric sanity check.
- Implements a minimal deterministic CPU-only `DecisionStumpForest` fit strictly on
  training rows for offline smoke verification.

Note: The included six-image 4x4 fixture is a CPU smoke fixture for pipeline and
metric verification only, not real Fashion-MNIST data.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any, Literal, Mapping, Sequence, Union

REQUIRED_FIELDS: tuple[str, ...] = ("record_id", "group_id", "pixels", "label")
SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")
DEFAULT_FIXTURE_PATH: Path = Path(__file__).resolve().parent / "fixture.json"

AverageMode = Literal["binary", "macro", "micro"]
ZeroDivisionPolicy = Union[float, Literal["raise"]]


def _safe_divide(
    numerator: float,
    denominator: float,
    *,
    zero_division: ZeroDivisionPolicy = 0.0,
    metric_name: str = "metric",
) -> float:
    """Divide numerator by denominator with explicit zero-denominator policy."""
    if denominator == 0:
        if zero_division == "raise":
            raise ZeroDivisionError(f"{metric_name} undefined: zero denominator")
        if isinstance(zero_division, bool) or not isinstance(zero_division, (int, float)):
            raise ValueError(f"Invalid zero_division policy: {zero_division!r}")
        return float(zero_division)
    return float(numerator) / float(denominator)


def compute_classification_metrics(
    truth: Sequence[int],
    prediction: Sequence[int],
    *,
    average: AverageMode = "binary",
    pos_label: int = 1,
    zero_division: ZeroDivisionPolicy = 0.0,
) -> dict[str, Any]:
    """Compute precision, recall, F1, and accuracy with explicit averaging and zero-denom policy.

    Averaging modes:
    - `"binary"`: evaluates `pos_label` (default `1`) against all other labels.
    - `"macro"`: unweighted arithmetic mean across all sorted unique labels appearing in
      `truth` or `prediction`.
    - `"micro"`: pools TP, FP, FN across all sorted unique labels before dividing.
    """
    if len(truth) != len(prediction):
        raise ValueError(
            f"truth and prediction must have equal length ({len(truth)} != {len(prediction)})"
        )
    if not truth:
        raise ValueError("truth and prediction must not be empty")
    if average not in ("binary", "macro", "micro"):
        raise ValueError(f"Unsupported average mode: {average!r}")

    y_true = [int(y) for y in truth]
    y_pred = [int(y) for y in prediction]
    labels = sorted(set(y_true) | set(y_pred))
    accuracy = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true)

    per_label: dict[int, dict[str, float | int]] = {}
    for lbl in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp == lbl)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != lbl and yp == lbl)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp != lbl)
        prec = _safe_divide(tp, tp + fp, zero_division=zero_division, metric_name="precision")
        rec = _safe_divide(tp, tp + fn, zero_division=zero_division, metric_name="recall")
        f1 = _safe_divide(
            2.0 * prec * rec,
            prec + rec,
            zero_division=zero_division,
            metric_name="f1",
        )
        per_label[lbl] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

    if average == "binary":
        if pos_label not in per_label:
            tp = fp = fn = 0
            precision = _safe_divide(0, 0, zero_division=zero_division, metric_name="precision")
            recall = _safe_divide(0, 0, zero_division=zero_division, metric_name="recall")
            f1 = _safe_divide(0, 0, zero_division=zero_division, metric_name="f1")
        else:
            stats = per_label[pos_label]
            precision = float(stats["precision"])
            recall = float(stats["recall"])
            f1 = float(stats["f1"])
    elif average == "macro":
        precision = sum(float(per_label[lbl]["precision"]) for lbl in labels) / len(labels)
        recall = sum(float(per_label[lbl]["recall"]) for lbl in labels) / len(labels)
        f1 = sum(float(per_label[lbl]["f1"]) for lbl in labels) / len(labels)
    else:  # micro
        total_tp = sum(int(per_label[lbl]["tp"]) for lbl in labels)
        total_fp = sum(int(per_label[lbl]["fp"]) for lbl in labels)
        total_fn = sum(int(per_label[lbl]["fn"]) for lbl in labels)
        precision = _safe_divide(
            total_tp, total_tp + total_fp, zero_division=zero_division, metric_name="precision"
        )
        recall = _safe_divide(
            total_tp, total_tp + total_fn, zero_division=zero_division, metric_name="recall"
        )
        f1 = _safe_divide(
            2.0 * precision * recall,
            precision + recall,
            zero_division=zero_division,
            metric_name="f1",
        )

    return {
        "average": average,
        "zero_division": zero_division,
        "labels": labels,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_label": {str(k): v for k, v in per_label.items()},
    }


def independent_binary_metric_crosscheck(
    truth: Sequence[int],
    prediction: Sequence[int],
    *,
    pos_label: int = 1,
    zero_division: ZeroDivisionPolicy = 0.0,
) -> dict[str, float]:
    """Independent confusion-matrix formulation to cross-check binary metrics."""
    if len(truth) != len(prediction) or not truth:
        raise ValueError("truth and prediction must be non-empty and equal length")

    tp = sum(1 for t, p in zip(truth, prediction) if t == pos_label and p == pos_label)
    fp = sum(1 for t, p in zip(truth, prediction) if t != pos_label and p == pos_label)
    fn = sum(1 for t, p in zip(truth, prediction) if t == pos_label and p != pos_label)
    tn = sum(1 for t, p in zip(truth, prediction) if t != pos_label and p != pos_label)

    precision = _safe_divide(tp, tp + fp, zero_division=zero_division, metric_name="precision")
    recall = _safe_divide(tp, tp + fn, zero_division=zero_division, metric_name="recall")
    f1 = _safe_divide(
        2 * tp, 2 * tp + fp + fn, zero_division=zero_division, metric_name="f1"
    )
    accuracy = (tp + tn) / len(truth)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def compute_regression_mae(truth: Sequence[float], prediction: Sequence[float]) -> float:
    """Compute Mean Absolute Error (MAE) for regression metric cross-checks."""
    if len(truth) != len(prediction) or not truth:
        raise ValueError("truth and prediction must be non-empty and equal length")
    errors = []
    for y_t, y_p in zip(truth, prediction):
        if isinstance(y_t, bool) or isinstance(y_p, bool):
            raise ValueError("Regression inputs must not be bool")
        ft, fp = float(y_t), float(y_p)
        if not (math.isfinite(ft) and math.isfinite(fp)):
            raise ValueError("Regression inputs must be finite")
        errors.append(abs(ft - fp))
    return sum(errors) / len(errors)


def validate_image_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate 4x4 grayscale image records (`record_id`, `group_id`, `pixels`, `label`)."""
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be a sequence of mappings")

    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"row {idx}: record must be a mapping")
        for field in REQUIRED_FIELDS:
            if field not in rec:
                raise ValueError(f"row {idx}: missing required field '{field}'")

        rec_id = rec["record_id"]
        if not isinstance(rec_id, str) or not rec_id.strip():
            raise ValueError(f"row {idx}: record_id must be a non-empty string")
        if rec_id in seen_ids:
            raise ValueError(f"row {idx}: duplicate record_id '{rec_id}'")
        seen_ids.add(rec_id)

        group_id = rec["group_id"]
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"row {idx} ({rec_id}): group_id must be a non-empty string")

        pixels = rec["pixels"]
        if not isinstance(pixels, Sequence) or isinstance(pixels, (str, bytes)) or len(pixels) != 4:
            raise ValueError(f"row {idx} ({rec_id}): pixels must be a 4x4 matrix")

        flat_pixels: list[int] = []
        for r_idx, row in enumerate(pixels):
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != 4:
                raise ValueError(f"row {idx} ({rec_id}): pixels row {r_idx} must have length 4")
            for val in row:
                if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= 255):
                    raise ValueError(
                        f"row {idx} ({rec_id}): pixel values must be ints in [0, 255], got {val!r}"
                    )
                flat_pixels.append(val)

        label = rec["label"]
        if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
            raise ValueError(f"row {idx} ({rec_id}): label must be 0 or 1, got {label!r}")

        validated.append(
            {
                "record_id": rec_id,
                "group_id": group_id,
                "pixels": [list(r) for r in pixels],
                "features": flat_pixels,
                "label": label,
            }
        )
    return validated


def validate_group_disjoint_splits(
    records: Sequence[Mapping[str, Any]],
    splits: Mapping[str, Sequence[str]],
) -> dict[str, list[dict[str, Any]]]:
    """Verify explicit disjoint train/validation/test splits with zero group leakage."""
    by_id = {rec["record_id"]: dict(rec) for rec in records}
    assigned_records: dict[str, str] = {}
    assigned_groups: dict[str, str] = {}
    partitioned: dict[str, list[dict[str, Any]]] = {}

    for split_name in SPLIT_NAMES:
        if split_name not in splits:
            raise ValueError(f"Missing required split '{split_name}'")
        ids = list(splits[split_name])
        if not ids:
            raise ValueError(f"Split '{split_name}' must not be empty")

        rows: list[dict[str, Any]] = []
        for rec_id in ids:
            if rec_id not in by_id:
                raise ValueError(f"Split '{split_name}' references unknown record_id '{rec_id}'")
            if rec_id in assigned_records:
                raise ValueError(
                    f"Record leakage: '{rec_id}' in '{assigned_records[rec_id]}' and '{split_name}'"
                )
            row = by_id[rec_id]
            grp = str(row["group_id"])
            if grp in assigned_groups and assigned_groups[grp] != split_name:
                raise ValueError(
                    f"Group leakage: group_id '{grp}' in '{assigned_groups[grp]}' and '{split_name}'"
                )
            assigned_records[rec_id] = split_name
            assigned_groups[grp] = split_name
            rows.append(row)
        partitioned[split_name] = rows

    unassigned = sorted(set(by_id.keys()) - set(assigned_records.keys()))
    if unassigned:
        raise ValueError(f"Unassigned record_id(s): {unassigned}")
    return partitioned


class DecisionStumpForest:
    """Minimal CPU-only seeded random-forest-style ensemble of pixel decision stumps."""

    def __init__(self, *, n_estimators: int = 5, seed: int = 42) -> None:
        self.n_estimators = n_estimators
        self.seed = seed
        self.stumps: list[tuple[int, float, int, int]] = []

    def fit(self, train_records: Sequence[Mapping[str, Any]]) -> "DecisionStumpForest":
        """Fit seeded decision stumps strictly on training pixel features."""
        if not train_records:
            raise ValueError("Cannot fit DecisionStumpForest on empty training records")
        rng = random.Random(self.seed)
        n_features = len(train_records[0]["features"])
        self.stumps = []

        for _ in range(self.n_estimators):
            sample = (
                list(train_records)
                if len(train_records) <= 2
                else [rng.choice(train_records) for _ in range(len(train_records))]
            )
            candidate_features = rng.sample(range(n_features), k=min(8, n_features))

            best_stump = (0, 127.5, 0, 1)
            best_correct = -1
            for feat_idx in candidate_features:
                vals = sorted({row["features"][feat_idx] for row in sample})
                thresholds = (
                    [(vals[i] + vals[i + 1]) / 2.0 for i in range(len(vals) - 1)]
                    if len(vals) > 1
                    else [float(vals[0])]
                )
                for thresh in thresholds:
                    for left_lbl, right_lbl in ((0, 1), (1, 0)):
                        correct = sum(
                            1
                            for row in sample
                            if (left_lbl if row["features"][feat_idx] <= thresh else right_lbl)
                            == row["label"]
                        )
                        if correct > best_correct:
                            best_correct = correct
                            best_stump = (feat_idx, thresh, left_lbl, right_lbl)
            self.stumps.append(best_stump)
        return self

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[int]:
        """Predict labels via majority vote over fitted training stumps."""
        if not self.stumps:
            raise RuntimeError("DecisionStumpForest must be fit before predict")
        preds: list[int] = []
        for row in records:
            feats = row["features"]
            votes_1 = sum(
                1
                for feat_idx, thresh, left_lbl, right_lbl in self.stumps
                if (left_lbl if feats[feat_idx] <= thresh else right_lbl) == 1
            )
            preds.append(1 if votes_1 * 2 >= len(self.stumps) else 0)
        return preds


def load_fixture(fixture_path: Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    """Load the synthetic 4x4 grayscale image fixture from disk."""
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
    """Verify canonical metric examples and evaluate CPU smoke fixture."""
    payload = load_fixture(fixture_path)
    validated = validate_image_records(payload["records"])
    splits = validate_group_disjoint_splits(validated, payload["splits"])

    clf = DecisionStumpForest(n_estimators=5, seed=seed).fit(splits["train"])
    split_evals: dict[str, Any] = {}
    for split_name in SPLIT_NAMES:
        rows = splits[split_name]
        y_true = [int(r["label"]) for r in rows]
        y_pred = clf.predict(rows)
        binary_metrics = compute_classification_metrics(
            y_true, y_pred, average="binary", zero_division=0.0
        )
        macro_metrics = compute_classification_metrics(
            y_true, y_pred, average="macro", zero_division=0.0
        )
        crosscheck = independent_binary_metric_crosscheck(y_true, y_pred, zero_division=0.0)
        split_evals[split_name] = {
            "count": len(rows),
            "truth": y_true,
            "prediction": y_pred,
            "binary": binary_metrics,
            "macro": macro_metrics,
            "crosscheck": crosscheck,
        }

    cls_sanity = compute_classification_metrics(
        [1, 1, 0, 0], [1, 0, 1, 0], average="binary", zero_division=0.0
    )
    reg_sanity_mae = compute_regression_mae([1, 2, 3], [1, 3, 2])

    return {
        "task_id": "R41-T044",
        "fixture_name": payload.get("fixture_name"),
        "fixture_label": payload.get("fixture_label"),
        "is_synthetic": bool(payload.get("is_synthetic", False)),
        "evaluation_scope": "pipeline_verification_only_not_real_world_performance",
        "seed": seed,
        "split_ids": {k: [r["record_id"] for r in v] for k, v in splits.items()},
        "canonical_metric_checks": {
            "classification_truth_1100_pred_1010": {
                "precision": cls_sanity["precision"],
                "recall": cls_sanity["recall"],
                "f1": cls_sanity["f1"],
                "accuracy": cls_sanity["accuracy"],
            },
            "regression_truth_123_pred_132_mae": reg_sanity_mae,
        },
        "smoke_fixture_metrics": split_evals,
    }


def main() -> int:
    """CLI entrypoint printing metric verification JSON output."""
    print(json.dumps(run_pipeline(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
