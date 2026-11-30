"""Unit tests for Language detection - character n-grams baseline comparison (R41-T043)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestLanguageDetectionBaseline(unittest.TestCase):
    """Offline, CPU-only tests for majority baseline and training-only fit."""

    def test_literal_synthetic_fixture_contract(self) -> None:
        payload = pipeline.load_fixture()
        self.assertTrue(payload["is_synthetic"])
        self.assertEqual(payload["fixture_label"], "synthetic_text_pipeline_fixture")
        self.assertIn("pipeline fixture", payload["disclaimer"].lower())

        records = payload["records"]
        self.assertEqual([r["record_id"] for r in records], ["t1", "t2", "t3", "t4", "t5", "t6"])
        self.assertEqual(
            [r["text"] for r in records],
            ["red apple", "green apple", "blue sky", "dark sky", "red fruit", "blue cloud"],
        )
        self.assertEqual([r["label"] for r in records], [1, 1, 0, 0, 1, 0])

    def test_majority_baseline_uses_training_data_only(self) -> None:
        train = [
            {"record_id": "t1", "text": "red apple", "label": 1},
            {"record_id": "t2", "text": "green apple", "label": 1},
            {"record_id": "t3", "text": "blue sky", "label": 0},
            {"record_id": "t5", "text": "red fruit", "label": 1},
        ]
        # Even if held-out records are all 0 (or mutated), majority baseline only reflects train.
        model = pipeline.MajorityClassBaseline().fit(train)
        self.assertEqual(model.majority_label, 1)
        self.assertEqual(model.class_counts, {0: 1, 1: 3})
        self.assertEqual(model.predict([{"record_id": "t4", "text": "dark sky", "label": 0}]), [1])

    def test_majority_baseline_deterministic_tie_break_and_failure_cases(self) -> None:
        tied = [
            {"record_id": "a", "text": "one", "label": 1},
            {"record_id": "b", "text": "zero", "label": 0},
        ]
        model = pipeline.MajorityClassBaseline().fit(tied)
        self.assertEqual(model.majority_label, 0)

        with self.assertRaises(ValueError):
            pipeline.MajorityClassBaseline().fit([])
        with self.assertRaises(RuntimeError):
            pipeline.MajorityClassBaseline().predict([{"record_id": "x", "text": "hi", "label": 0}])
        with self.assertRaises(ValueError):
            pipeline.validate_records([{"record_id": "x", "text": "hi", "label": True}])

    def test_split_leakage_and_unknown_id_rejection(self) -> None:
        records = pipeline.validate_records(pipeline.load_fixture()["records"])
        with self.assertRaises(ValueError):
            pipeline.validate_splits(
                records,
                {"train": ["t1", "t2", "t3", "t5"], "validation": ["t5"], "test": ["t6"]},
            )
        with self.assertRaises(ValueError):
            pipeline.validate_splits(
                records,
                {"train": ["t1", "t2", "t3"], "validation": ["t4"], "test": ["t6"]},
            )

    def test_end_to_end_baseline_comparison_and_determinism(self) -> None:
        run_a = pipeline.run_pipeline(seed=42)
        run_b = pipeline.run_pipeline(seed=42)
        self.assertEqual(run_a, run_b)
        self.assertEqual(
            run_a["evaluation_scope"],
            "pipeline_verification_only_not_real_world_performance",
        )
        self.assertEqual(run_a["majority_baseline"]["majority_label"], 1)
        self.assertEqual(run_a["majority_baseline"]["train_class_counts"], {0: 1, 1: 3})
        self.assertAlmostEqual(
            run_a["majority_baseline"]["metrics"]["train"]["accuracy"], 0.75, places=9
        )
        self.assertAlmostEqual(
            run_a["majority_baseline"]["metrics"]["validation"]["accuracy"], 0.0, places=9
        )
        self.assertAlmostEqual(
            run_a["majority_baseline"]["metrics"]["test"]["accuracy"], 0.0, places=9
        )

        # Character n-gram model learns on train only (no validation/test leakage)
        self.assertGreater(run_a["char_ngram_nb"]["vocab_size"], 0)
        self.assertAlmostEqual(
            run_a["char_ngram_nb"]["metrics"]["validation"]["accuracy"], 1.0, places=9
        )
        self.assertAlmostEqual(
            run_a["char_ngram_nb"]["metrics"]["test"]["accuracy"], 1.0, places=9
        )


if __name__ == "__main__":
    unittest.main()
