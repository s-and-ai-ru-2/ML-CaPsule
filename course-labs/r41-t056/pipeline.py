"""Bounded CPU-only classification smoke pipeline for R41-T056 (Car evaluation - decision tree).

Note: Operates strictly on a synthetic verification fixture; not evidence of real-world performance.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_SCHEMA = ("record_id", "group_id", "x1", "x2", "label")
MAX_SAMPLES = 32
MAX_EPOCHS = 1
MAX_STEPS = 20
DEFAULT_SEED = 42


def load_fixture(path: Path | None = None) -> dict[str, Any]:
    """Load the synthetic fixture JSON and validate its top-level contract."""
    fixture_path = path or (Path(__file__).resolve().parent / "fixture.json")
    with fixture_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not payload.get("is_synthetic", False):
        raise ValueError("Fixture must be explicitly marked is_synthetic=true.")
    validate_records(payload.get("records", []))
    return payload


def validate_records(records: list[dict[str, Any]]) -> None:
    """Validate bounded sample count, required schema, finite numerics, and unique IDs."""
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("records must be a non-empty list.")
    if len(records) > MAX_SAMPLES:
        raise ValueError(f"Sample count {len(records)} exceeds bounded limit {MAX_SAMPLES}.")

    seen_ids: set[str] = set()
    for idx, row in enumerate(records):
        if not isinstance(row, dict):
            raise ValueError(f"Row {idx} must be a dict.")
        missing = [field for field in REQUIRED_SCHEMA if field not in row]
        if missing:
            raise ValueError(f"Row {idx} missing required fields: {missing}")

        record_id = row["record_id"]
        group_id = row["group_id"]
        if not isinstance(record_id, str) or not record_id:
            raise ValueError(f"Row {idx} record_id must be a non-empty string.")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError(f"Row {idx} group_id must be a non-empty string.")
        if record_id in seen_ids:
            raise ValueError(f"Duplicate record_id: {record_id}")
        seen_ids.add(record_id)

        for feat in ("x1", "x2"):
            val = row[feat]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Row {record_id} feature {feat} must be numeric.")
            if not math.isfinite(float(val)):
                raise ValueError(f"Row {record_id} feature {feat} must be finite.")

        label = row["label"]
        if isinstance(label, bool) or label not in (0, 1):
            raise ValueError(f"Row {record_id} label must be binary 0 or 1.")


def split_records(
    records: list[dict[str, Any]],
    split_spec: dict[str, list[str]],
) -> dict[str, list[dict[str, Any]]]:
    """Partition records into explicit, disjoint train/validation/test splits with zero group overlap."""
    validate_records(records)
    by_id = {row["record_id"]: row for row in records}
    required_splits = ("train", "validation", "test")
    if set(split_spec.keys()) != set(required_splits):
        raise ValueError(f"split_spec must contain exactly {required_splits}.")

    assigned_ids: set[str] = set()
    groups_by_split: dict[str, set[str]] = {}
    splits: dict[str, list[dict[str, Any]]] = {}

    for split_name in required_splits:
        id_list = split_spec[split_name]
        if not id_list:
            raise ValueError(f"Split '{split_name}' must not be empty.")
        split_rows: list[dict[str, Any]] = []
        split_groups: set[str] = set()
        for rid in id_list:
            if rid not in by_id:
                raise ValueError(f"Unknown record_id '{rid}' in split '{split_name}'.")
            if rid in assigned_ids:
                raise ValueError(f"Record '{rid}' appears in multiple splits (leakage detected).")
            assigned_ids.add(rid)
            row = by_id[rid]
            split_rows.append(row)
            split_groups.add(row["group_id"])
        splits[split_name] = split_rows
        groups_by_split[split_name] = split_groups

    if len(assigned_ids) != len(records):
        raise ValueError("All fixture records must be assigned to a split.")

    for i, s1 in enumerate(required_splits):
        for s2 in required_splits[i + 1 :]:
            overlap = groups_by_split[s1] & groups_by_split[s2]
            if overlap:
                raise ValueError(f"Group leakage between {s1} and {s2}: {sorted(overlap)}")

    return splits


def _gini_impurity(labels: list[int]) -> float:
    if not labels:
        return 0.0
    p1 = sum(labels) / len(labels)
    p0 = 1.0 - p1
    return 1.0 - (p0 * p0 + p1 * p1)


def _binary_log_loss(y_true: list[int], probs_pos: list[float]) -> float:
    eps = 1e-6
    total = 0.0
    for y, p in zip(y_true, probs_pos):
        pc = min(max(p, eps), 1.0 - eps)
        total += -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
    return total / len(y_true)


@dataclass
class DecisionStumpClassifier:
    """Tiny 1-level CPU-only decision tree classifier bounded to 1 epoch and <= 20 steps."""

    seed: int = DEFAULT_SEED
    max_epochs: int = MAX_EPOCHS
    max_steps: int = MAX_STEPS
    feature_name: str = "x1"
    threshold: float = 0.0
    left_label: int = 0
    right_label: int = 1
    left_prob: float = 0.0
    right_prob: float = 1.0
    step_count: int = 0
    train_gini_loss: float = 0.0
    train_log_loss: float = 0.0
    model_label: str = "decision_stump_cpu_smoke"

    def fit(self, train_records: list[dict[str, Any]]) -> "DecisionStumpClassifier":
        """Fit a single decision stump in 1 deterministic pass (<= 20 threshold steps)."""
        validate_records(train_records)
        if self.max_epochs < 1 or self.max_epochs > MAX_EPOCHS:
            raise ValueError(f"max_epochs must be in [1, {MAX_EPOCHS}].")
        if self.max_steps < 1 or self.max_steps > MAX_STEPS:
            raise ValueError(f"max_steps must be in [1, {MAX_STEPS}].")

        rng = random.Random(self.seed)
        features = ["x1", "x2"]
        rng.shuffle(features)

        best_gini = float("inf")
        best_params: tuple[str, float, int, int, float, float] | None = None
        steps = 0

        # Single bounded epoch over candidate split thresholds
        for feat in features:
            values = sorted({float(r[feat]) for r in train_records})
            candidates = [(values[i] + values[i + 1]) / 2.0 for i in range(len(values) - 1)]
            for thr in candidates:
                steps += 1
                if steps > self.max_steps:
                    raise ValueError(f"Training exceeded max_steps={self.max_steps}.")
                left = [r["label"] for r in train_records if float(r[feat]) <= thr]
                right = [r["label"] for r in train_records if float(r[feat]) > thr]
                if not left or not right:
                    continue
                weighted_gini = (
                    len(left) * _gini_impurity(left) + len(right) * _gini_impurity(right)
                ) / len(train_records)
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    lp = sum(left) / len(left)
                    rp = sum(right) / len(right)
                    best_params = (
                        feat,
                        thr,
                        1 if lp >= 0.5 else 0,
                        1 if rp >= 0.5 else 0,
                        lp,
                        rp,
                    )

        if best_params is None:
            raise ValueError("No valid split threshold found in training records.")

        (
            self.feature_name,
            self.threshold,
            self.left_label,
            self.right_label,
            self.left_prob,
            self.right_prob,
        ) = best_params
        self.step_count = steps
        self.train_gini_loss = best_gini
        probs = self.predict_proba(train_records)
        self.train_log_loss = _binary_log_loss([r["label"] for r in train_records], probs)
        return self

    def predict_proba(self, records: list[dict[str, Any]]) -> list[float]:
        """Return finite positive-class probabilities matching len(records)."""
        validate_records(records)
        probs: list[float] = []
        for row in records:
            prob = self.left_prob if float(row[self.feature_name]) <= self.threshold else self.right_prob
            if not math.isfinite(prob):
                raise ValueError("Non-finite probability produced.")
            probs.append(prob)
        return probs

    def predict(self, records: list[dict[str, Any]]) -> list[int]:
        """Return class predictions (0/1) with shape (len(records),)."""
        validate_records(records)
        return [
            self.left_label if float(row[self.feature_name]) <= self.threshold else self.right_label
            for row in records
        ]


@dataclass
class NaiveConstantBaseline:
    """Explicitly labelled constant/naive majority-class baseline (1 step)."""

    seed: int = DEFAULT_SEED
    majority_label: int = 0
    majority_prob: float = 0.0
    step_count: int = 1
    model_label: str = "constant_naive_majority_baseline"
    is_naive_constant_baseline: bool = True

    def fit(self, train_records: list[dict[str, Any]]) -> "NaiveConstantBaseline":
        validate_records(train_records)
        ones = sum(r["label"] for r in train_records)
        self.majority_prob = ones / len(train_records)
        self.majority_label = 1 if self.majority_prob > 0.5 else 0
        self.step_count = 1
        return self

    def predict(self, records: list[dict[str, Any]]) -> list[int]:
        validate_records(records)
        return [self.majority_label for _ in records]

    def predict_proba(self, records: list[dict[str, Any]]) -> list[float]:
        validate_records(records)
        return [self.majority_prob for _ in records]


def run_smoke_pipeline(seed: int = DEFAULT_SEED, fixture_path: Path | None = None) -> dict[str, Any]:
    """Execute the full offline, CPU-only bounded classification smoke test."""
    payload = load_fixture(fixture_path)
    splits = split_records(payload["records"], payload["fixed_stratified_split"])

    stump = DecisionStumpClassifier(seed=seed).fit(splits["train"])
    naive = NaiveConstantBaseline(seed=seed).fit(splits["train"])

    val_preds = stump.predict(splits["validation"])
    val_probs = stump.predict_proba(splits["validation"])
    test_preds = stump.predict(splits["test"])
    test_probs = stump.predict_proba(splits["test"])

    val_loss = _binary_log_loss([r["label"] for r in splits["validation"]], val_probs)
    test_loss = _binary_log_loss([r["label"] for r in splits["test"]], test_probs)

    return {
        "task_id": "R41-T056",
        "is_synthetic": True,
        "pipeline_verification_only": True,
        "seed": seed,
        "sample_count": len(payload["records"]),
        "max_samples": MAX_SAMPLES,
        "max_epochs": MAX_EPOCHS,
        "max_steps": MAX_STEPS,
        "model": {
            "label": stump.model_label,
            "feature_name": stump.feature_name,
            "threshold": stump.threshold,
            "step_count": stump.step_count,
            "train_gini_loss": stump.train_gini_loss,
            "train_log_loss": stump.train_log_loss,
        },
        "naive_baseline": {
            "label": naive.model_label,
            "is_naive_constant_baseline": naive.is_naive_constant_baseline,
            "step_count": naive.step_count,
            "constant_prediction": naive.majority_label,
            "test_predictions": naive.predict(splits["test"]),
        },
        "splits": {
            name: [r["record_id"] for r in rows] for name, rows in splits.items()
        },
        "validation": {
            "expected_labels": [r["label"] for r in splits["validation"]],
            "predicted_labels": val_preds,
            "predicted_probs": val_probs,
            "prediction_shape": [len(val_preds)],
            "log_loss": val_loss,
        },
        "test": {
            "expected_labels": [r["label"] for r in splits["test"]],
            "predicted_labels": test_preds,
            "predicted_probs": test_probs,
            "prediction_shape": [len(test_preds)],
            "log_loss": test_loss,
        },
    }
