"""Bounded CPU gradient-boosting smoke pipeline for R41-T046.

Project/section: Taiwan credit default - gradient boosting.
This module provides a small, offline, CPU-only binary classification smoke test
implemented with the Python standard library. It verifies pipeline interfaces,
split isolation, finite loss/probability outputs, prediction shapes, and bounded
step counts on an explicit 8-row synthetic fixture.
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
MAX_UPDATE_STEPS = 20
DEFAULT_SEED = 42
DEFAULT_N_STEPS = 5
DEFAULT_LEARNING_RATE = 0.5
REQUIRED_COLUMNS = ("record_id", "group_id", "x1", "x2", "label")
SYNTHETIC_ORIGIN_LABEL = "synthetic_smoke_fixture_not_real_taiwan_credit_dataset"
CLAIM_SCOPE_LABEL = "pipeline_interface_verification_only_not_real_world_performance"
FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.csv"

# Fixed stratified split keyed by stable group_id so train/val/test never overlap.
DEFAULT_GROUP_SPLIT = {
    "grp-0": "train",
    "grp-1": "train",
    "grp-2": "validation",
    "grp-3": "test",
}


@dataclass(frozen=True)
class SampleRecord:
    """Single bounded tabular observation from the synthetic fixture."""

    record_id: str
    group_id: str
    x1: float
    x2: float
    label: int
    data_origin: str = SYNTHETIC_ORIGIN_LABEL

    def features(self) -> tuple[float, float]:
        """Return numeric feature vector (x1, x2)."""
        return (self.x1, self.x2)


@dataclass(frozen=True)
class DecisionStump:
    """Depth-1 regression stump used as weak learner in gradient boosting."""

    feature_index: int
    threshold: float
    left_value: float
    right_value: float

    def predict_one(self, row: tuple[float, float]) -> float:
        """Predict scalar leaf value for a single feature vector."""
        if row[self.feature_index] <= self.threshold:
            return self.left_value
        return self.right_value


def _sigmoid(logit: float) -> float:
    """Numerically stable logistic sigmoid."""
    if logit >= 0.0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def binary_log_loss(labels: list[int], probabilities: list[float]) -> float:
    """Compute mean binary cross-entropy with probability clipping."""
    if not labels or len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must be non-empty and equal length")
    eps = 1e-12
    total = 0.0
    for y, p in zip(labels, probabilities):
        p_clipped = min(max(p, eps), 1.0 - eps)
        total -= y * math.log(p_clipped) + (1 - y) * math.log(1.0 - p_clipped)
    return total / len(labels)


def load_fixture(path: Path | str = FIXTURE_PATH) -> list[SampleRecord]:
    """Load and validate the bounded synthetic CSV fixture."""
    fixture_path = Path(path)
    if not fixture_path.exists():
        raise FileNotFoundError(f"Fixture file not found: {fixture_path}")

    with fixture_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Fixture CSV is missing header row")
        missing = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"Fixture CSV missing required columns: {missing}")

        rows: list[SampleRecord] = []
        seen_ids: set[str] = set()
        for raw in reader:
            record_id = (raw.get("record_id") or "").strip()
            group_id = (raw.get("group_id") or "").strip()
            if not record_id or not group_id:
                raise ValueError("record_id and group_id must be non-empty")
            if record_id in seen_ids:
                raise ValueError(f"Duplicate record_id detected: {record_id}")
            seen_ids.add(record_id)

            x1 = float(raw["x1"])
            x2 = float(raw["x2"])
            if not (math.isfinite(x1) and math.isfinite(x2)):
                raise ValueError(f"Non-finite feature value in record {record_id}")

            label_raw = int(raw["label"])
            if label_raw not in (0, 1):
                raise ValueError(f"Label must be 0 or 1, got {label_raw}")

            origin = (raw.get("data_origin") or SYNTHETIC_ORIGIN_LABEL).strip()
            rows.append(
                SampleRecord(
                    record_id=record_id,
                    group_id=group_id,
                    x1=x1,
                    x2=x2,
                    label=label_raw,
                    data_origin=origin,
                )
            )

    validate_sample_budget(rows)
    return rows


def validate_sample_budget(records: list[SampleRecord]) -> None:
    """Ensure sample count stays strictly within the bounded smoke-run limit."""
    if not records:
        raise ValueError("Dataset must contain at least one sample")
    if len(records) > MAX_SAMPLES:
        raise ValueError(
            f"Sample budget exceeded: got {len(records)}, max allowed is {MAX_SAMPLES}"
        )


def build_fixed_stratified_split(
    records: list[SampleRecord],
    group_split: dict[str, str] | None = None,
) -> dict[str, list[SampleRecord]]:
    """Partition records into explicit, group-disjoint train/validation/test splits."""
    validate_sample_budget(records)
    mapping = group_split if group_split is not None else DEFAULT_GROUP_SPLIT
    splits: dict[str, list[SampleRecord]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    for rec in records:
        target = mapping.get(rec.group_id)
        if target not in splits:
            raise ValueError(
                f"Unknown or unmapped group_id '{rec.group_id}' for split assignment"
            )
        splits[target].append(rec)

    validate_split_separation(splits)
    return splits


def validate_split_separation(splits: dict[str, list[SampleRecord]]) -> None:
    """Verify non-empty splits, zero record/group leakage, and stratified labels."""
    seen_records: dict[str, str] = {}
    seen_groups: dict[str, str] = {}

    for split_name in ("train", "validation", "test"):
        part = splits.get(split_name, [])
        if not part:
            raise ValueError(f"Split '{split_name}' must not be empty")
        labels = {rec.label for rec in part}
        if labels != {0, 1}:
            raise ValueError(
                f"Stratified split '{split_name}' must contain both classes {{0, 1}}, got {labels}"
            )
        for rec in part:
            if rec.record_id in seen_records:
                raise ValueError(
                    f"Record leakage: '{rec.record_id}' appears in both "
                    f"'{seen_records[rec.record_id]}' and '{split_name}'"
                )
            seen_records[rec.record_id] = split_name

            if rec.group_id in seen_groups and seen_groups[rec.group_id] != split_name:
                raise ValueError(
                    f"Group leakage: '{rec.group_id}' appears in both "
                    f"'{seen_groups[rec.group_id]}' and '{split_name}'"
                )
            seen_groups[rec.group_id] = split_name


def _fit_best_stump(
    features: list[tuple[float, float]],
    residuals: list[float],
    hessians: list[float],
    feature_order: list[int],
) -> DecisionStump:
    """Fit one depth-1 Newton-boosting stump on (residuals, hessians)."""
    best_gain = -math.inf
    best_stump = DecisionStump(feature_index=0, threshold=0.0, left_value=0.0, right_value=0.0)
    reg_lambda = 1.0

    for feat_idx in feature_order:
        values = sorted({row[feat_idx] for row in features})
        if len(values) == 1:
            candidates = [values[0]]
        else:
            candidates = [0.5 * (values[i] + values[i + 1]) for i in range(len(values) - 1)]

        for thresh in candidates:
            left_g = left_h = 0.0
            right_g = right_h = 0.0
            for row, g, h in zip(features, residuals, hessians):
                if row[feat_idx] <= thresh:
                    left_g += g
                    left_h += h
                else:
                    right_g += g
                    right_h += h

            gain = (left_g * left_g) / (left_h + reg_lambda) + (
                right_g * right_g
            ) / (right_h + reg_lambda)
            if gain > best_gain:
                best_gain = gain
                left_val = left_g / (left_h + reg_lambda)
                right_val = right_g / (right_h + reg_lambda)
                best_stump = DecisionStump(
                    feature_index=feat_idx,
                    threshold=thresh,
                    left_value=left_val,
                    right_value=right_val,
                )
    return best_stump


class GradientBoostingSmokeClassifier:
    """Tiny CPU-only binary gradient boosting classifier with bounded steps."""

    model_kind = "gradient_boosting_stumps"
    is_constant_naive_baseline = False

    def __init__(
        self,
        n_steps: int = DEFAULT_N_STEPS,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        seed: int = DEFAULT_SEED,
    ) -> None:
        if not isinstance(n_steps, int) or n_steps < 1 or n_steps > MAX_UPDATE_STEPS:
            raise ValueError(
                f"n_steps must be an integer in [1, {MAX_UPDATE_STEPS}], got {n_steps}"
            )
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0, got {learning_rate}")

        self.n_steps = n_steps
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)
        self.base_score = 0.0
        self.stumps: list[DecisionStump] = []
        self.step_count = 0
        self.loss_history: list[float] = []
        self._is_fitted = False

    def fit(self, records: list[SampleRecord]) -> "GradientBoostingSmokeClassifier":
        """Train up to n_steps <= 20 boosting stumps on bounded CPU data."""
        validate_sample_budget(records)
        features = [rec.features() for rec in records]
        labels = [rec.label for rec in records]
        if set(labels) != {0, 1}:
            raise ValueError("Training records must include both labels 0 and 1")

        pos_rate = sum(labels) / len(labels)
        self.base_score = math.log(pos_rate / (1.0 - pos_rate))
        raw_scores = [self.base_score for _ in records]

        rng = random.Random(self.seed)
        self.stumps = []
        self.loss_history = []
        self.step_count = 0

        for _ in range(self.n_steps):
            probs = [_sigmoid(score) for score in raw_scores]
            residuals = [y - p for y, p in zip(labels, probs)]
            hessians = [max(p * (1.0 - p), 1e-6) for p in probs]

            feature_order = [0, 1]
            rng.shuffle(feature_order)
            stump = _fit_best_stump(features, residuals, hessians, feature_order)
            self.stumps.append(stump)

            for idx, row in enumerate(features):
                raw_scores[idx] += self.learning_rate * stump.predict_one(row)

            step_probs = [_sigmoid(score) for score in raw_scores]
            loss = binary_log_loss(labels, step_probs)
            if not math.isfinite(loss):
                raise RuntimeError("Non-finite training loss encountered")
            self.loss_history.append(loss)
            self.step_count += 1

        self._is_fitted = True
        return self

    def predict_proba(self, features: list[tuple[float, float]]) -> list[list[float]]:
        """Predict [P(y=0), P(y=1)] pairs with explicit shape (N, 2)."""
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before calling predict_proba")
        outputs: list[list[float]] = []
        for row in features:
            score = self.base_score
            for stump in self.stumps:
                score += self.learning_rate * stump.predict_one(row)
            p1 = _sigmoid(score)
            p0 = 1.0 - p1
            if not (math.isfinite(p0) and math.isfinite(p1)):
                raise RuntimeError("Non-finite probability output")
            outputs.append([p0, p1])
        return outputs

    def predict(self, features: list[tuple[float, float]]) -> list[int]:
        """Predict binary labels {0, 1} of length N."""
        return [1 if probs[1] >= 0.5 else 0 for probs in self.predict_proba(features)]


class ConstantBaselineClassifier:
    """Explicitly labelled constant/naive prior baseline for comparison."""

    model_kind = "constant_naive_prior_baseline"
    is_constant_naive_baseline = True

    def __init__(self) -> None:
        self.prior_p1 = 0.5
        self.step_count = 1
        self._is_fitted = False

    def fit(self, records: list[SampleRecord]) -> "ConstantBaselineClassifier":
        """Record empirical positive class rate in a single pass."""
        validate_sample_budget(records)
        self.prior_p1 = sum(rec.label for rec in records) / len(records)
        self._is_fitted = True
        return self

    def predict_proba(self, features: list[tuple[float, float]]) -> list[list[float]]:
        """Return constant class probabilities for each sample."""
        if not self._is_fitted:
            raise RuntimeError("Constant baseline must be fitted before predict_proba")
        p1 = self.prior_p1
        p0 = 1.0 - p1
        return [[p0, p1] for _ in features]

    def predict(self, features: list[tuple[float, float]]) -> list[int]:
        """Return constant thresholded class predictions."""
        pred = 1 if self.prior_p1 >= 0.5 else 0
        return [pred for _ in features]


def _evaluate_split(
    model: GradientBoostingSmokeClassifier | ConstantBaselineClassifier,
    records: list[SampleRecord],
) -> dict[str, Any]:
    """Compute predictions, shapes, and finite log-loss for one split."""
    features = [rec.features() for rec in records]
    labels = [rec.label for rec in records]
    proba = model.predict_proba(features)
    preds = model.predict(features)
    loss = binary_log_loss(labels, [pair[1] for pair in proba])
    accuracy = sum(int(p == y) for p, y in zip(preds, labels)) / len(labels)
    return {
        "record_ids": [rec.record_id for rec in records],
        "group_ids": [rec.group_id for rec in records],
        "labels": labels,
        "predictions": preds,
        "probabilities": [[round(p0, 6), round(p1, 6)] for p0, p1 in proba],
        "prediction_shape": [len(preds)],
        "probability_shape": [len(proba), 2],
        "log_loss": round(loss, 6),
        "accuracy": round(accuracy, 6),
    }


def run_smoke_pipeline(
    fixture_path: Path | str = FIXTURE_PATH,
    n_steps: int = DEFAULT_N_STEPS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute the full bounded CPU smoke run and return structured evidence."""
    records = load_fixture(fixture_path)
    splits = build_fixed_stratified_split(records)

    model = GradientBoostingSmokeClassifier(
        n_steps=n_steps,
        learning_rate=learning_rate,
        seed=seed,
    ).fit(splits["train"])

    naive_baseline = ConstantBaselineClassifier().fit(splits["train"])

    return {
        "task": "R41-T046",
        "project_section": "Taiwan credit default - gradient boosting",
        "data_origin": SYNTHETIC_ORIGIN_LABEL,
        "claim_scope": CLAIM_SCOPE_LABEL,
        "runtime": {
            "python_version": sys.version.split()[0],
            "device": "cpu",
            "offline": True,
            "external_dependencies": "none (Python standard library only)",
        },
        "bounds": {
            "max_samples": MAX_SAMPLES,
            "actual_samples": len(records),
            "max_update_steps": MAX_UPDATE_STEPS,
            "seed": seed,
            "n_steps_requested": n_steps,
            "recorded_step_count": model.step_count,
            "learning_rate": learning_rate,
        },
        "model": {
            "model_kind": model.model_kind,
            "is_constant_naive_baseline": model.is_constant_naive_baseline,
            "loss_history": [round(val, 6) for val in model.loss_history],
            "splits": {
                name: _evaluate_split(model, part) for name, part in splits.items()
            },
        },
        "naive_baseline": {
            "model_kind": naive_baseline.model_kind,
            "is_constant_naive_baseline": naive_baseline.is_constant_naive_baseline,
            "recorded_step_count": naive_baseline.step_count,
            "splits": {
                name: _evaluate_split(naive_baseline, part)
                for name, part in splits.items()
            },
        },
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_smoke_pipeline(), indent=2))
