"""Input-perturbation & robustness smoke pipeline for R41-T049.

Project/section: Avocado prices - regression.
This module verifies a bounded, offline, CPU-only regression interface under
valid and invalid input perturbations on a 6-row deterministic formula fixture
(target = 2 * x1 + 1, x2 = 1):
  - Valid transformation: permuting physical record order with stable record_ids
    while preserving chronological train (r1..r4) / validation (r5) / test (r6)
    split membership and aligning predictions by record_id.
  - Rejected unsupported inputs: missing required field, feature shape mismatch,
    unseen non-numeric token, and temporal-order split violation.
"""

from __future__ import annotations

import csv
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_SAMPLES = 32
DEFAULT_SEED = 42
REQUIRED_COLUMNS = ("record_id", "x1", "x2", "target")
CANONICAL_ORDER = ("r1", "r2", "r3", "r4", "r5", "r6")
SPLIT_ASSIGNMENT = {
    "r1": "train",
    "r2": "train",
    "r3": "train",
    "r4": "train",
    "r5": "validation",
    "r6": "test",
}
TIME_RANK = {rid: idx for idx, rid in enumerate(CANONICAL_ORDER)}
SPLIT_NAMES = ("train", "validation", "test")

SYNTHETIC_ORIGIN_LABEL = "deterministic_formula_fixture_not_real_avocado_prices_data"
CLAIM_SCOPE_LABEL = "pipeline_interface_verification_only_not_real_world_or_clinical_performance"
ROBUSTNESS_SCOPE_LABEL = (
    "id_aligned_record_order_invariance_and_malformed_input_rejection_only_"
    "does_not_claim_broad_adversarial_robustness"
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.csv"


class MissingFieldError(ValueError):
    """Raised when an input CSV or record dict is missing a required field."""


class ShapeMismatchError(ValueError):
    """Raised when a feature matrix or row vector has an incompatible shape."""


class InvalidFeatureValueError(ValueError):
    """Raised when a numeric feature contains an unseen token or non-finite value."""


class TemporalOrderError(ValueError):
    """Raised when a split violates chronological train < validation < test order."""


@dataclass(frozen=True)
class FormulaRecord:
    """Single row from the 6-row deterministic formula fixture."""

    record_id: str
    x1: float
    x2: float
    target: float
    data_origin: str = SYNTHETIC_ORIGIN_LABEL

    def features(self) -> tuple[float, float]:
        """Return ordered numeric feature vector (x1, x2)."""
        return (self.x1, self.x2)


def _parse_numeric_field(raw_val: Any, field_name: str, record_id: str) -> float:
    """Parse finite float or raise InvalidFeatureValueError on unseen/non-numeric token."""
    if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
        raise MissingFieldError(f"Missing value for field '{field_name}' in record '{record_id}'")
    try:
        parsed = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise InvalidFeatureValueError(
            f"Unsupported non-numeric token {raw_val!r} in field '{field_name}' "
            f"for record '{record_id}'"
        ) from exc
    if not math.isfinite(parsed):
        raise InvalidFeatureValueError(
            f"Non-finite value {raw_val!r} in field '{field_name}' for record '{record_id}'"
        )
    return parsed


def load_records_from_dicts(raw_rows: list[dict[str, Any]]) -> list[FormulaRecord]:
    """Validate and parse raw record dictionaries without mutating temporal semantics."""
    if not raw_rows or len(raw_rows) > MAX_SAMPLES:
        raise ShapeMismatchError(
            f"Record count must be in [1, {MAX_SAMPLES}], got {len(raw_rows)}"
        )

    rows: list[FormulaRecord] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(raw_rows):
        if not isinstance(raw, dict):
            raise ShapeMismatchError(f"Row {idx} must be a dict, got {type(raw).__name__}")
        missing = [col for col in REQUIRED_COLUMNS if col not in raw]
        if missing:
            raise MissingFieldError(f"Row {idx} missing required field(s): {missing}")

        record_id = str(raw["record_id"]).strip()
        if not record_id:
            raise MissingFieldError(f"Row {idx} has empty record_id")
        if record_id in seen_ids:
            raise ValueError(f"Duplicate record_id detected: {record_id}")
        seen_ids.add(record_id)

        x1 = _parse_numeric_field(raw["x1"], "x1", record_id)
        x2 = _parse_numeric_field(raw["x2"], "x2", record_id)
        target = _parse_numeric_field(raw["target"], "target", record_id)
        origin = str(raw.get("data_origin") or SYNTHETIC_ORIGIN_LABEL).strip()
        rows.append(
            FormulaRecord(
                record_id=record_id,
                x1=x1,
                x2=x2,
                target=target,
                data_origin=origin,
            )
        )
    return rows


def load_fixture(path: Path | str = FIXTURE_PATH) -> list[FormulaRecord]:
    """Load and validate the 6-row deterministic formula CSV fixture."""
    fixture_path = Path(path)
    if not fixture_path.exists():
        raise FileNotFoundError(f"Fixture file not found: {fixture_path}")

    with fixture_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise MissingFieldError("Fixture CSV is missing header row")
        missing = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise MissingFieldError(f"Fixture CSV missing required column(s): {missing}")
        raw_rows = list(reader)

    return load_records_from_dicts(raw_rows)


def permute_record_order(
    records: list[FormulaRecord],
    seed: int = DEFAULT_SEED,
) -> list[FormulaRecord]:
    """Deterministically permute physical record order while preserving stable record_ids.

    This tests input-serialization order invariance for tabular rows that carry
    explicit stable IDs; chronological split assignment is never randomized.
    """
    if len(records) < 2:
        return list(records)
    rng = random.Random(seed)
    permuted = list(records)
    rng.shuffle(permuted)
    if permuted == records:
        permuted = records[1:] + records[:1]
    return permuted


def build_chronological_splits(
    records: list[FormulaRecord],
    assignment: dict[str, str] | None = None,
) -> dict[str, list[FormulaRecord]]:
    """Assign records to train/validation/test by stable ID and sort chronologically."""
    mapping = assignment if assignment is not None else SPLIT_ASSIGNMENT
    splits: dict[str, list[FormulaRecord]] = {name: [] for name in SPLIT_NAMES}
    for rec in records:
        target_split = mapping.get(rec.record_id)
        if target_split not in splits:
            raise ValueError(f"Unknown record_id '{rec.record_id}' for split assignment")
        splits[target_split].append(rec)

    for split_name in SPLIT_NAMES:
        splits[split_name].sort(key=lambda r: TIME_RANK.get(r.record_id, 10**6))

    validate_chronological_splits(splits)
    return splits


def validate_chronological_splits(splits: dict[str, list[FormulaRecord]]) -> None:
    """Enforce non-empty, disjoint splits strictly preserving train < validation < test order."""
    seen: dict[str, str] = {}
    for split_name in SPLIT_NAMES:
        part = splits.get(split_name, [])
        if not part:
            raise ValueError(f"Split '{split_name}' must not be empty")
        for rec in part:
            if rec.record_id in seen:
                raise TemporalOrderError(
                    f"Split leakage: '{rec.record_id}' in both '{seen[rec.record_id]}' and '{split_name}'"
                )
            seen[rec.record_id] = split_name

    max_train = max(TIME_RANK[r.record_id] for r in splits["train"])
    min_val = min(TIME_RANK[r.record_id] for r in splits["validation"])
    max_val = max(TIME_RANK[r.record_id] for r in splits["validation"])
    min_test = min(TIME_RANK[r.record_id] for r in splits["test"])

    if not (max_train < min_val and max_val < min_test):
        raise TemporalOrderError(
            "Temporal order violation: training records must strictly precede "
            "validation and test records"
        )


class DeterministicLinearRegressor:
    """Closed-form OLS regressor (x1 -> target) fitted strictly on chronological train."""

    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        self.slope = 0.0
        self.intercept = 0.0
        self._is_fitted = False

    def fit(self, train_records: list[FormulaRecord]) -> "DeterministicLinearRegressor":
        """Fit OLS parameters from training records (invariant to record order)."""
        if len(train_records) < 2:
            raise ValueError("At least 2 training records are required")
        # Sort by record_id to guarantee floating-point summation determinism.
        ordered = sorted(train_records, key=lambda r: r.record_id)
        xs = [rec.x1 for rec in ordered]
        ys = [rec.target for rec in ordered]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        denom = sum((x - mean_x) ** 2 for x in xs)
        if denom == 0.0:
            raise ValueError("Zero variance in x1; cannot fit slope")
        self.slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
        self.intercept = mean_y - self.slope * mean_x
        self._is_fitted = True
        return self

    def predict_batch(self, feature_rows: list[tuple[float, ...]] | list[list[float]]) -> list[float]:
        """Predict targets for explicit (N, 2) numeric feature matrix."""
        if not self._is_fitted:
            raise RuntimeError("Regressor must be fitted before calling predict_batch")
        if not isinstance(feature_rows, list) or not feature_rows:
            raise ShapeMismatchError("Feature batch must be a non-empty list of rows")
        preds: list[float] = []
        for idx, row in enumerate(feature_rows):
            if not isinstance(row, (tuple, list)) or len(row) != 2:
                got = len(row) if isinstance(row, (tuple, list)) else type(row).__name__
                raise ShapeMismatchError(
                    f"Shape mismatch at row {idx}: expected 2 features (x1, x2), got {got}"
                )
            x1 = _parse_numeric_field(row[0], "x1", f"row-{idx}")
            _ = _parse_numeric_field(row[1], "x2", f"row-{idx}")
            preds.append(self.slope * x1 + self.intercept)
        return preds

    def predict_aligned(self, records: list[FormulaRecord]) -> dict[str, float]:
        """Predict on arbitrary-ordered records and return predictions keyed/aligned by record_id."""
        if not self._is_fitted:
            raise RuntimeError("Regressor must be fitted before calling predict_aligned")
        if not records:
            raise ShapeMismatchError("Input record list must not be empty")
        batch = [rec.features() for rec in records]
        raw_preds = self.predict_batch(batch)
        mapped = {rec.record_id: pred for rec, pred in zip(records, raw_preds)}
        return {rid: mapped[rid] for rid in sorted(mapped.keys(), key=lambda r: TIME_RANK.get(r, 10**6))}


def _evaluate_aligned(
    model: DeterministicLinearRegressor,
    records: list[FormulaRecord],
) -> dict[str, Any]:
    """Evaluate model and return ID-aligned predictions and finite MAE."""
    aligned = model.predict_aligned(records)
    ordered_records = sorted(records, key=lambda r: TIME_RANK.get(r.record_id, 10**6))
    preds = [round(aligned[r.record_id], 6) for r in ordered_records]
    targets = [round(r.target, 6) for r in ordered_records]
    mae = sum(abs(p - y) for p, y in zip(preds, targets)) / len(targets)
    return {
        "input_row_order": [r.record_id for r in records],
        "aligned_record_ids": [r.record_id for r in ordered_records],
        "targets": targets,
        "predictions": preds,
        "prediction_shape": [len(preds)],
        "mae": round(mae, 6),
    }


def _probe_rejected_perturbations(model: DeterministicLinearRegressor) -> dict[str, dict[str, str]]:
    """Verify unsupported perturbations raise explicit domain errors."""
    probes: dict[str, dict[str, str]] = {}

    try:
        load_records_from_dicts([{"record_id": "r1", "x1": 0, "target": 1}])
    except MissingFieldError as exc:
        probes["missing_field"] = {"status": "rejected", "error_type": type(exc).__name__, "detail": str(exc)}

    try:
        model.predict_batch([(0.0, 1.0, 99.0)])
    except ShapeMismatchError as exc:
        probes["shape_mismatch"] = {"status": "rejected", "error_type": type(exc).__name__, "detail": str(exc)}

    try:
        load_records_from_dicts([{"record_id": "r1", "x1": "unseen_token", "x2": 1, "target": 1}])
    except InvalidFeatureValueError as exc:
        probes["unseen_non_numeric_token"] = {"status": "rejected", "error_type": type(exc).__name__, "detail": str(exc)}

    try:
        records = load_fixture()
        validate_chronological_splits(
            {
                "train": [records[0], records[1], records[2], records[5]],
                "validation": [records[4]],
                "test": [records[3]],
            }
        )
    except TemporalOrderError as exc:
        probes["temporal_order_randomization"] = {"status": "rejected", "error_type": type(exc).__name__, "detail": str(exc)}

    return probes


def run_perturbation_smoke(
    fixture_path: Path | str = FIXTURE_PATH,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run baseline vs ID-aligned record-order perturbation plus rejected input probes."""
    baseline_records = load_fixture(fixture_path)
    permuted_records = permute_record_order(baseline_records, seed=seed)

    base_splits = build_chronological_splits(baseline_records)
    perm_splits = build_chronological_splits(permuted_records)

    base_model = DeterministicLinearRegressor(seed=seed).fit(base_splits["train"])
    perm_model = DeterministicLinearRegressor(seed=seed).fit(perm_splits["train"])

    base_aligned = base_model.predict_aligned(baseline_records)
    perm_aligned = perm_model.predict_aligned(permuted_records)
    max_diff = max(abs(base_aligned[rid] - perm_aligned[rid]) for rid in base_aligned)

    return {
        "task": "R41-T049",
        "project_section": "Avocado prices - regression",
        "data_origin": SYNTHETIC_ORIGIN_LABEL,
        "claim_scope": CLAIM_SCOPE_LABEL,
        "robustness_scope": ROBUSTNESS_SCOPE_LABEL,
        "runtime": {
            "python_version": sys.version.split()[0],
            "device": "cpu",
            "offline": True,
            "seed": seed,
            "external_dependencies": "none (Python standard library only)",
        },
        "valid_perturbation": {
            "transformation": "physical_record_order_permutation_with_stable_ids",
            "baseline_input_order": [r.record_id for r in baseline_records],
            "perturbed_input_order": [r.record_id for r in permuted_records],
            "temporal_split_preserved": True,
            "baseline_params": {"slope": round(base_model.slope, 6), "intercept": round(base_model.intercept, 6)},
            "perturbed_params": {"slope": round(perm_model.slope, 6), "intercept": round(perm_model.intercept, 6)},
            "max_id_aligned_prediction_diff": round(max_diff, 12),
            "invariance_preserved": max_diff == 0.0,
            "splits": {
                split_name: _evaluate_aligned(perm_model, perm_splits[split_name])
                for split_name in SPLIT_NAMES
            },
        },
        "rejected_unsupported_inputs": _probe_rejected_perturbations(base_model),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_perturbation_smoke(), indent=2))
