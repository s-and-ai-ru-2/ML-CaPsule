"""Bounded CPU regression error-analysis pipeline for R41-T048.

Project/section: Medical insurance costs - regression.
This module provides a small, offline, CPU-only regression and error-analysis
report generator implemented with the Python standard library on a 6-row
deterministic formula fixture (target = 2 * x1 + 1, x2 = 1).
"""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_SAMPLES = 32
DEFAULT_SEED = 42
DEFAULT_TOLERANCE = 1e-6
REQUIRED_COLUMNS = ("record_id", "x1", "x2", "target")
SPLIT_ASSIGNMENT = {
    "r1": "train",
    "r2": "train",
    "r3": "train",
    "r4": "train",
    "r5": "validation",
    "r6": "test",
}
SPLIT_NAMES = ("train", "validation", "test")

SYNTHETIC_ORIGIN_LABEL = "deterministic_formula_fixture_not_real_medical_insurance_data"
CLAIM_SCOPE_LABEL = "pipeline_interface_verification_only_not_real_world_or_clinical_performance"

FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.csv"


@dataclass(frozen=True)
class FormulaRecord:
    """Single row from the 6-row deterministic formula fixture."""

    record_id: str
    x1: float
    x2: float
    target: float
    data_origin: str = SYNTHETIC_ORIGIN_LABEL


@dataclass(frozen=True)
class ErrorAnalysisRow:
    """Single flagged prediction error in the regression error-analysis report."""

    record_id: str
    split: str
    expected_value: float
    predicted_value: float
    residual: float
    abs_error: float
    reason_category: str
    error_direction: str

    def to_dict(self) -> dict[str, Any]:
        """Convert row to JSON-serializable dict."""
        return {
            "record_id": self.record_id,
            "split": self.split,
            "expected_value": round(self.expected_value, 6),
            "predicted_value": round(self.predicted_value, 6),
            "residual": round(self.residual, 6),
            "abs_error": round(self.abs_error, 6),
            "reason_category": self.reason_category,
            "error_direction": self.error_direction,
        }


def load_fixture(path: Path | str = FIXTURE_PATH) -> list[FormulaRecord]:
    """Load and validate the 6-row deterministic formula CSV fixture."""
    fixture_path = Path(path)
    if not fixture_path.exists():
        raise FileNotFoundError(f"Fixture file not found: {fixture_path}")

    with fixture_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Fixture CSV is missing header row")
        missing = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"Fixture CSV missing required column(s): {missing}")

        rows: list[FormulaRecord] = []
        seen_ids: set[str] = set()
        for raw in reader:
            record_id = (raw.get("record_id") or "").strip()
            if not record_id:
                raise ValueError("record_id must be non-empty")
            if record_id in seen_ids:
                raise ValueError(f"Duplicate record_id detected: {record_id}")
            seen_ids.add(record_id)

            x1 = float(raw["x1"])
            x2 = float(raw["x2"])
            target = float(raw["target"])
            if not (math.isfinite(x1) and math.isfinite(x2) and math.isfinite(target)):
                raise ValueError(f"Non-finite numeric value in record {record_id}")

            origin = (raw.get("data_origin") or SYNTHETIC_ORIGIN_LABEL).strip()
            rows.append(
                FormulaRecord(
                    record_id=record_id,
                    x1=x1,
                    x2=x2,
                    target=target,
                    data_origin=origin,
                )
            )

    if not rows or len(rows) > MAX_SAMPLES:
        raise ValueError(f"Row count must be in [1, {MAX_SAMPLES}], got {len(rows)}")
    return rows


def build_formula_split(
    records: list[FormulaRecord],
    assignment: dict[str, str] | None = None,
) -> dict[str, list[FormulaRecord]]:
    """Partition records into explicit train (r1..r4), validation (r5), and test (r6)."""
    mapping = assignment if assignment is not None else SPLIT_ASSIGNMENT
    splits: dict[str, list[FormulaRecord]] = {name: [] for name in SPLIT_NAMES}
    for rec in records:
        target_split = mapping.get(rec.record_id)
        if target_split not in splits:
            raise ValueError(f"Unmapped or invalid split for record_id '{rec.record_id}'")
        splits[target_split].append(rec)
    validate_split_separation(splits)
    return splits


def validate_split_separation(splits: dict[str, list[FormulaRecord]]) -> None:
    """Ensure every split is non-empty and record_ids never overlap across splits."""
    seen: dict[str, str] = {}
    for split_name in SPLIT_NAMES:
        part = splits.get(split_name, [])
        if not part:
            raise ValueError(f"Split '{split_name}' must not be empty")
        for rec in part:
            if rec.record_id in seen:
                raise ValueError(
                    f"Record leakage: '{rec.record_id}' appears in both "
                    f"'{seen[rec.record_id]}' and '{split_name}'"
                )
            seen[rec.record_id] = split_name


class DeterministicLinearRegressor:
    """Closed-form OLS regressor (x1 -> target) fitted strictly on training records."""

    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        self.slope = 0.0
        self.intercept = 0.0
        self._is_fitted = False

    def fit(self, train_records: list[FormulaRecord]) -> "DeterministicLinearRegressor":
        """Fit exact linear relationship target = slope * x1 + intercept on train."""
        if len(train_records) < 2:
            raise ValueError("At least 2 training records are required to fit OLS")
        xs = [rec.x1 for rec in train_records]
        ys = [rec.target for rec in train_records]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        denom = sum((x - mean_x) ** 2 for x in xs)
        if denom == 0.0:
            raise ValueError("Training feature x1 has zero variance; cannot fit slope")
        self.slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
        self.intercept = mean_y - self.slope * mean_x
        self._is_fitted = True
        return self

    def predict_one(self, record: FormulaRecord) -> float:
        """Predict scalar target for a single FormulaRecord."""
        if not self._is_fitted:
            raise RuntimeError("Regressor must be fitted before calling predict")
        return self.slope * record.x1 + self.intercept

    def predict(self, records: list[FormulaRecord]) -> list[float]:
        """Predict scalar targets for a list of FormulaRecord instances."""
        return [self.predict_one(rec) for rec in records]


def build_error_analysis_report(
    splits: dict[str, list[FormulaRecord]],
    predictions_by_id: dict[str, float],
    injected_error_ids: set[str] | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Build error-analysis report listing only erroneous predictions and matching aggregates.

    Correct predictions (abs_error <= tolerance) are counted in ``correct_count`` and
    excluded from ``error_rows`` so the report highlights actionable error cases only.
    """
    if tolerance < 0.0 or not math.isfinite(tolerance):
        raise ValueError(f"tolerance must be finite and >= 0, got {tolerance}")

    injected_ids = set(injected_error_ids or set())
    all_record_ids = {
        rec.record_id for split_name in SPLIT_NAMES for rec in splits[split_name]
    }
    unknown_injected = sorted(injected_ids - all_record_ids)
    if unknown_injected:
        raise ValueError(f"Unknown record_id(s) in injected_error_ids: {unknown_injected}")

    error_rows: list[ErrorAnalysisRow] = []
    counts_by_reason: dict[str, int] = {}
    counts_by_split: dict[str, int] = {name: 0 for name in SPLIT_NAMES}
    abs_errors: list[float] = []
    sq_errors: list[float] = []
    total_evaluated = 0
    correct_count = 0

    for split_name in SPLIT_NAMES:
        for rec in splits[split_name]:
            if rec.record_id not in predictions_by_id:
                raise ValueError(f"Missing prediction for record_id '{rec.record_id}'")
            pred = float(predictions_by_id[rec.record_id])
            if not math.isfinite(pred):
                raise ValueError(f"Non-finite prediction for record_id '{rec.record_id}'")

            total_evaluated += 1
            residual = rec.target - pred
            abs_err = abs(residual)
            abs_errors.append(abs_err)
            sq_errors.append(residual ** 2)

            if abs_err <= tolerance:
                correct_count += 1
                continue

            direction = "overprediction" if pred > rec.target else "underprediction"
            if rec.record_id in injected_ids:
                reason = "injected_wrong_prediction"
            elif pred > rec.target:
                reason = "model_overprediction"
            else:
                reason = "model_underprediction"

            error_rows.append(
                ErrorAnalysisRow(
                    record_id=rec.record_id,
                    split=split_name,
                    expected_value=rec.target,
                    predicted_value=pred,
                    residual=residual,
                    abs_error=abs_err,
                    reason_category=reason,
                    error_direction=direction,
                )
            )
            counts_by_reason[reason] = counts_by_reason.get(reason, 0) + 1
            counts_by_split[split_name] += 1

    error_count = len(error_rows)
    if sum(counts_by_reason.values()) != error_count:
        raise RuntimeError("Internal aggregate mismatch: counts_by_reason != error_count")
    if sum(counts_by_split.values()) != error_count:
        raise RuntimeError("Internal aggregate mismatch: counts_by_split != error_count")
    if correct_count + error_count != total_evaluated:
        raise RuntimeError("Internal aggregate mismatch: correct + error != total")

    mae = sum(abs_errors) / total_evaluated
    rmse = math.sqrt(sum(sq_errors) / total_evaluated)
    max_abs = max(abs_errors)

    return {
        "tolerance": tolerance,
        "error_rows": [row.to_dict() for row in error_rows],
        "aggregate": {
            "total_evaluated": total_evaluated,
            "correct_count": correct_count,
            "error_count": error_count,
            "counts_by_reason": counts_by_reason,
            "counts_by_split": counts_by_split,
            "mae": round(mae, 6),
            "rmse": round(rmse, 6),
            "max_abs_error": round(max_abs, 6),
        },
    }


def run_error_analysis_smoke(
    fixture_path: Path | str = FIXTURE_PATH,
    injected_overrides: dict[str, float] | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute the regression smoke pipeline and error-analysis report."""
    records = load_fixture(fixture_path)
    splits = build_formula_split(records)
    model = DeterministicLinearRegressor(seed=seed).fit(splits["train"])

    clean_preds: dict[str, float] = {}
    for split_name in SPLIT_NAMES:
        for rec in splits[split_name]:
            clean_preds[rec.record_id] = model.predict_one(rec)

    overrides = (
        {"r6": 17.0} if injected_overrides is None else dict(injected_overrides)
    )
    unknown_override = sorted(set(overrides.keys()) - set(clean_preds.keys()))
    if unknown_override:
        raise ValueError(f"Unknown record_id(s) in injected_overrides: {unknown_override}")

    injected_preds = dict(clean_preds)
    for rid, val in overrides.items():
        injected_preds[rid] = float(val)

    clean_report = build_error_analysis_report(
        splits=splits,
        predictions_by_id=clean_preds,
        injected_error_ids=set(),
    )
    injected_report = build_error_analysis_report(
        splits=splits,
        predictions_by_id=injected_preds,
        injected_error_ids=set(overrides.keys()),
    )

    return {
        "task": "R41-T048",
        "project_section": "Medical insurance costs - regression",
        "data_origin": SYNTHETIC_ORIGIN_LABEL,
        "claim_scope": CLAIM_SCOPE_LABEL,
        "runtime": {
            "python_version": sys.version.split()[0],
            "device": "cpu",
            "offline": True,
            "seed": seed,
            "external_dependencies": "none (Python standard library only)",
        },
        "fitted_model": {
            "train_record_ids": [r.record_id for r in splits["train"]],
            "validation_record_ids": [r.record_id for r in splits["validation"]],
            "test_record_ids": [r.record_id for r in splits["test"]],
            "slope": round(model.slope, 6),
            "intercept": round(model.intercept, 6),
        },
        "clean_baseline_report": clean_report,
        "injected_error_report": injected_report,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_error_analysis_smoke(), indent=2))
