"""Bounded offline CPU-only minimal baseline comparison pipeline (pure Python stdlib).

Task: R41-T033 (Palmer penguins - logistic regression; regression contract baseline).

Implements:
1. Strict schema validation for (record_id, x1, x2, target) and explicit disjoint
   train / validation / test split enforcement (r1..r4 train, r5 validation, r6 test).
2. TrainingMeanBaseline: simplest honest regression baseline predicting the mean of
   training targets only (mean([1, 3, 5, 7]) = 4.0).
3. SimpleTrainLinearModel: ordinary least squares linear model (target ~ w1 * x1 + b * x2)
   fitted strictly on training records for baseline-vs-model comparison on held-out splits.
4. Held-out MAE / RMSE evaluation without ever fitting parameters on validation or test rows.

All synthetic datasets here are strictly for pipeline verification only and are NOT a
substitute for the Palmer Penguins dataset or real-world/clinical performance evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "deterministic_formula_fixture.json"
)
SYNTHETIC_PIPELINE_DISCLAIMER = (
    "Synthetic deterministic formula fixture results are for pipeline verification only, "
    "not evidence of Palmer Penguins real-world or clinical performance."
)


class BaselineContractError(ValueError):
    """Raised on schema, split-separation, or baseline-fitting contract violations."""


@dataclass(frozen=True)
class RegressionRecord:
    """Validated record for the (record_id, x1, x2, target) contract."""

    record_id: str
    x1: float
    x2: float
    target: float


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_regression_records(
    records: Sequence[Mapping[str, Any]],
) -> list[RegressionRecord]:
    """Validate records for (record_id, x1, x2, target) without silent drops."""
    if isinstance(records, Mapping) or not isinstance(records, Sequence) or not records:
        raise BaselineContractError("records must be a non-empty sequence of mappings")

    validated: list[RegressionRecord] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(records):
        if not isinstance(raw, Mapping):
            raise BaselineContractError(f"record[{idx}] must be a mapping")
        rid = raw.get("record_id")
        if not isinstance(rid, str) or not rid or rid.strip() != rid:
            raise BaselineContractError(
                f"record[{idx}] field 'record_id' must be a non-empty trimmed string"
            )
        if rid in seen_ids:
            raise BaselineContractError(f"duplicate record_id {rid!r}")
        seen_ids.add(rid)

        for field_name in ("x1", "x2", "target"):
            if field_name not in raw:
                raise BaselineContractError(
                    f"record {rid!r} missing required field {field_name!r}"
                )
            if not _is_finite_real(raw[field_name]):
                raise BaselineContractError(
                    f"record {rid!r} field {field_name!r} must be finite numeric, got {raw[field_name]!r}"
                )

        validated.append(
            RegressionRecord(
                record_id=rid,
                x1=float(raw["x1"]),
                x2=float(raw["x2"]),
                target=float(raw["target"]),
            )
        )
    return validated


def load_fixture(path: Path | str = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    """Load and validate the explicit deterministic formula fixture."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("data_origin") != "synthetic" or data.get("is_synthetic") is not True:
        raise BaselineContractError("Fixture must be explicitly labeled synthetic")
    if data.get("fixture_label") != "deterministic_formula_fixture":
        raise BaselineContractError("Fixture must carry deterministic_formula_fixture label")
    validate_regression_records(data["records"])
    return data


def partition_explicit_splits(
    records: Sequence[Mapping[str, Any]],
    split_spec: Mapping[str, Sequence[str]],
) -> dict[str, list[RegressionRecord]]:
    """Partition validated records according to explicit disjoint train/validation/test IDs."""
    validated = validate_regression_records(records)
    by_id = {r.record_id: r for r in validated}
    required_splits = ("train", "validation", "test")

    seen: dict[str, str] = {}
    out: dict[str, list[RegressionRecord]] = {}
    for split_name in required_splits:
        ids = split_spec.get(split_name)
        if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)) or not ids:
            raise BaselineContractError(f"Split {split_name!r} must be a non-empty ID sequence")
        split_rows: list[RegressionRecord] = []
        for rid in ids:
            if rid not in by_id:
                raise BaselineContractError(
                    f"Split {split_name!r} references unknown record_id {rid!r}"
                )
            if rid in seen:
                raise BaselineContractError(
                    f"Split leakage: record_id {rid!r} appears in both {seen[rid]!r} and {split_name!r}"
                )
            seen[rid] = split_name
            split_rows.append(by_id[rid])
        out[split_name] = split_rows

    if len(seen) != len(by_id):
        missing = sorted(set(by_id.keys()) - set(seen.keys()))
        raise BaselineContractError(f"Unassigned record IDs in split spec: {missing}")
    return out


class TrainingMeanBaseline:
    """Simplest honest regression baseline: constant prediction equal to training target mean."""

    def __init__(self) -> None:
        self.training_mean_: float | None = None
        self.train_record_ids_: tuple[str, ...] = ()

    def fit(self, train_records: Sequence[RegressionRecord]) -> "TrainingMeanBaseline":
        if not train_records:
            raise BaselineContractError("Cannot fit TrainingMeanBaseline on empty train split")
        self.train_record_ids_ = tuple(r.record_id for r in train_records)
        self.training_mean_ = sum(r.target for r in train_records) / len(train_records)
        return self

    def predict(self, records: Sequence[RegressionRecord]) -> list[float]:
        if self.training_mean_ is None:
            raise RuntimeError("TrainingMeanBaseline must be fitted before predict")
        return [self.training_mean_ for _ in records]


class SimpleTrainLinearModel:
    """Ordinary least squares linear regression on (x1, x2) fitted strictly on training rows."""

    def __init__(self) -> None:
        self.weights_: tuple[float, float] | None = None
        self.train_record_ids_: tuple[str, ...] = ()

    def fit(self, train_records: Sequence[RegressionRecord]) -> "SimpleTrainLinearModel":
        if len(train_records) < 2:
            raise BaselineContractError("Need at least 2 training rows to fit linear model")
        # Solve 2x2 normal equations (X^T X) w = X^T y for features (x1, x2)
        s11 = sum(r.x1 * r.x1 for r in train_records)
        s12 = sum(r.x1 * r.x2 for r in train_records)
        s22 = sum(r.x2 * r.x2 for r in train_records)
        t1 = sum(r.x1 * r.target for r in train_records)
        t2 = sum(r.x2 * r.target for r in train_records)
        det = s11 * s22 - s12 * s12
        if abs(det) <= 1e-12:
            raise BaselineContractError("Collinear design matrix in training split")
        w1 = (s22 * t1 - s12 * t2) / det
        w2 = (s11 * t2 - s12 * t1) / det
        self.weights_ = (w1, w2)
        self.train_record_ids_ = tuple(r.record_id for r in train_records)
        return self

    def predict(self, records: Sequence[RegressionRecord]) -> list[float]:
        if self.weights_ is None:
            raise RuntimeError("SimpleTrainLinearModel must be fitted before predict")
        w1, w2 = self.weights_
        return [w1 * r.x1 + w2 * r.x2 for r in records]


def compute_regression_metrics(
    y_true: Sequence[float], y_pred: Sequence[float]
) -> dict[str, float]:
    """Compute MAE and RMSE on finite predictions."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be equal non-empty sequences")
    abs_errs = [abs(t - p) for t, p in zip(y_true, y_pred)]
    sq_errs = [(t - p) ** 2 for t, p in zip(y_true, y_pred)]
    return {
        "n": float(len(y_true)),
        "mae": sum(abs_errs) / len(abs_errs),
        "rmse": math.sqrt(sum(sq_errs) / len(sq_errs)),
    }


def run_baseline_comparison(fixture: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Fit training-mean baseline and linear model on train (r1..r4) and compare on validation/test."""
    data = dict(fixture) if fixture is not None else load_fixture()
    splits = partition_explicit_splits(data["records"], data["splits"])

    baseline = TrainingMeanBaseline().fit(splits["train"])
    linear = SimpleTrainLinearModel().fit(splits["train"])

    results: dict[str, Any] = {
        "task_id": "R41-T033",
        "fixture_label": data["fixture_label"],
        "data_origin": "synthetic",
        "pipeline_verification_only": True,
        "fit_scope": "train_only",
        "train_ids": [r.record_id for r in splits["train"]],
        "validation_ids": [r.record_id for r in splits["validation"]],
        "test_ids": [r.record_id for r in splits["test"]],
        "training_mean_baseline_value": baseline.training_mean_,
        "linear_model_weights": list(linear.weights_) if linear.weights_ else None,
        "evaluations": {},
        "disclaimer": SYNTHETIC_PIPELINE_DISCLAIMER,
    }

    for split_name in ("train", "validation", "test"):
        rows = splits[split_name]
        y_true = [r.target for r in rows]
        base_pred = baseline.predict(rows)
        lin_pred = linear.predict(rows)
        results["evaluations"][split_name] = {
            "y_true": y_true,
            "baseline_predictions": base_pred,
            "baseline_metrics": compute_regression_metrics(y_true, base_pred),
            "linear_model_predictions": lin_pred,
            "linear_model_metrics": compute_regression_metrics(y_true, lin_pred),
        }

    return results
