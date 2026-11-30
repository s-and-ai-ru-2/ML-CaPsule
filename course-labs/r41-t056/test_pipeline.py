"""Unit tests for R41-T056 bounded classification smoke pipeline."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (  # noqa: E402
    MAX_EPOCHS,
    MAX_SAMPLES,
    MAX_STEPS,
    DecisionStumpClassifier,
    NaiveConstantBaseline,
    load_fixture,
    run_smoke_pipeline,
    split_records,
    validate_records,
)


def assert_expected_test_predictions(actual: list[int], expected: list[int]) -> None:
    """Explicit comparison helper used both in normal tests and mismatch checks."""
    if actual != expected:
        raise AssertionError(f"Expected predictions {expected}, got {actual}")


class TestR41T056ClassificationSmoke(unittest.TestCase):
    def test_literal_fixture_values_and_stratified_splits(self) -> None:
        payload = load_fixture()
        self.assertTrue(payload["is_synthetic"])
        records = payload["records"]
        self.assertEqual(len(records), 8)
        self.assertEqual([r["x1"] for r in records], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(r["x2"] == 1 for r in records))
        self.assertEqual([r["label"] for r in records], [0, 0, 0, 0, 1, 1, 1, 1])

        splits = split_records(records, payload["fixed_stratified_split"])
        train_ids = {r["record_id"] for r in splits["train"]}
        val_ids = {r["record_id"] for r in splits["validation"]}
        test_ids = {r["record_id"] for r in splits["test"]}
        self.assertEqual(len(train_ids), 4)
        self.assertEqual(len(val_ids), 2)
        self.assertEqual(len(test_ids), 2)
        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(val_ids.isdisjoint(test_ids))
        # Each split is stratified 50/50 across binary labels
        for name, rows in splits.items():
            labels = [r["label"] for r in rows]
            self.assertEqual(labels.count(0), labels.count(1), f"{name} split not stratified")

    def test_smoke_pipeline_finite_bounded_and_reproducible(self) -> None:
        res1 = run_smoke_pipeline(seed=42)
        res2 = run_smoke_pipeline(seed=42)
        self.assertEqual(res1, res2)

        self.assertLessEqual(res1["sample_count"], MAX_SAMPLES)
        self.assertLessEqual(res1["max_epochs"], MAX_EPOCHS)
        self.assertGreater(res1["model"]["step_count"], 0)
        self.assertLessEqual(res1["model"]["step_count"], MAX_STEPS)

        self.assertTrue(math.isfinite(res1["model"]["train_gini_loss"]))
        self.assertTrue(math.isfinite(res1["model"]["train_log_loss"]))
        self.assertTrue(math.isfinite(res1["validation"]["log_loss"]))
        self.assertTrue(math.isfinite(res1["test"]["log_loss"]))

        self.assertEqual(res1["validation"]["prediction_shape"], [2])
        self.assertEqual(res1["test"]["prediction_shape"], [2])
        assert_expected_test_predictions(res1["test"]["predicted_labels"], [0, 1])
        self.assertTrue(res1["naive_baseline"]["is_naive_constant_baseline"])
        self.assertEqual(res1["naive_baseline"]["label"], "constant_naive_majority_baseline")

    def test_naive_constant_baseline_is_explicitly_labelled(self) -> None:
        payload = load_fixture()
        splits = split_records(payload["records"], payload["fixed_stratified_split"])
        naive = NaiveConstantBaseline(seed=42).fit(splits["train"])
        self.assertTrue(naive.is_naive_constant_baseline)
        preds = naive.predict(splits["test"])
        self.assertEqual(len(preds), 2)
        self.assertEqual(len(set(preds)), 1)

    def test_failure_cases_schema_non_finite_and_bounds(self) -> None:
        with self.assertRaises(ValueError):
            validate_records([])

        with self.assertRaises(ValueError):
            validate_records([{"record_id": "r1", "x1": 0, "x2": 1, "label": 0}])

        with self.assertRaises(ValueError):
            validate_records(
                [{"record_id": "r1", "group_id": "g1", "x1": float("nan"), "x2": 1, "label": 0}]
            )

        too_many = [
            {"record_id": f"r{i}", "group_id": f"g{i}", "x1": i, "x2": 1, "label": i % 2}
            for i in range(MAX_SAMPLES + 1)
        ]
        with self.assertRaises(ValueError):
            validate_records(too_many)

        with self.assertRaises(ValueError):
            DecisionStumpClassifier(max_steps=MAX_STEPS + 1).fit(load_fixture()["records"][:4])

        with self.assertRaises(ValueError):
            split_records(
                load_fixture()["records"],
                {
                    "train": ["car_01", "car_02"],
                    "validation": ["car_02", "car_07"],
                    "test": ["car_04", "car_05"],
                },
            )

    def test_deliberate_expected_change_fails(self) -> None:
        res = run_smoke_pipeline(seed=42)
        with self.assertRaises(AssertionError):
            assert_expected_test_predictions(res["test"]["predicted_labels"], [1, 0])


if __name__ == "__main__":
    unittest.main()
