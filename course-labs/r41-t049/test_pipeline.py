"""Unit tests for regression input perturbation & robustness checks (R41-T049)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline


class TestR41T049InputPerturbation(unittest.TestCase):
    """Offline, CPU-only, bounded tests for course-labs/r41-t049."""

    def test_literal_deterministic_formula_fixture(self) -> None:
        records = pipeline.load_fixture()
        self.assertEqual(len(records), 6)
        self.assertEqual([r.record_id for r in records], ["r1", "r2", "r3", "r4", "r5", "r6"])
        self.assertEqual([r.x1 for r in records], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual([r.x2 for r in records], [1.0] * 6)
        self.assertEqual([r.target for r in records], [1.0, 3.0, 5.0, 7.0, 9.0, 11.0])
        for rec in records:
            self.assertEqual(rec.target, 2.0 * rec.x1 + 1.0)
            self.assertIn("deterministic_formula_fixture", rec.data_origin)

    def test_record_order_perturbation_preserves_id_aligned_results(self) -> None:
        result = pipeline.run_perturbation_smoke(seed=42)
        valid = result["valid_perturbation"]

        # Deliberate failure hook for non-zero exit verification when requested.
        if os.environ.get("R41_T049_FORCE_FAILURE") == "1":
            self.assertEqual(valid["max_id_aligned_prediction_diff"], 999.0)

        self.assertNotEqual(valid["baseline_input_order"], valid["perturbed_input_order"])
        self.assertEqual(
            sorted(valid["baseline_input_order"]),
            sorted(valid["perturbed_input_order"]),
        )
        self.assertTrue(valid["temporal_split_preserved"])
        self.assertEqual(valid["baseline_params"], valid["perturbed_params"])
        self.assertEqual(valid["max_id_aligned_prediction_diff"], 0.0)
        self.assertTrue(valid["invariance_preserved"])

        self.assertEqual(valid["splits"]["train"]["aligned_record_ids"], ["r1", "r2", "r3", "r4"])
        self.assertEqual(valid["splits"]["validation"]["aligned_record_ids"], ["r5"])
        self.assertEqual(valid["splits"]["test"]["aligned_record_ids"], ["r6"])
        self.assertEqual(valid["splits"]["train"]["predictions"], [1.0, 3.0, 5.0, 7.0])
        self.assertEqual(valid["splits"]["validation"]["predictions"], [9.0])
        self.assertEqual(valid["splits"]["test"]["predictions"], [11.0])

    def test_rejects_missing_field_and_shape_mismatch(self) -> None:
        with self.assertRaises(pipeline.MissingFieldError):
            pipeline.load_records_from_dicts([{"record_id": "r1", "x1": 0, "target": 1}])

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_csv = Path(tmpdir) / "missing_col.csv"
            bad_csv.write_text("record_id,x1,target\nr1,0,1\n", encoding="utf-8")
            with self.assertRaises(pipeline.MissingFieldError):
                pipeline.load_fixture(bad_csv)

        records = pipeline.load_fixture()
        splits = pipeline.build_chronological_splits(records)
        model = pipeline.DeterministicLinearRegressor().fit(splits["train"])
        with self.assertRaises(pipeline.ShapeMismatchError):
            model.predict_batch([(0.0,)])
        with self.assertRaises(pipeline.ShapeMismatchError):
            model.predict_batch([(0.0, 1.0, 2.0)])

    def test_rejects_unseen_non_numeric_token_and_temporal_split_violation(self) -> None:
        with self.assertRaises(pipeline.InvalidFeatureValueError):
            pipeline.load_records_from_dicts(
                [{"record_id": "r1", "x1": "organic_avocado", "x2": 1, "target": 1}]
            )

        records = pipeline.load_fixture()
        # Swapping r4 (train) and r6 (test) violates chronological order
        bad_splits = {
            "train": [records[0], records[1], records[2], records[5]],
            "validation": [records[4]],
            "test": [records[3]],
        }
        with self.assertRaises(pipeline.TemporalOrderError):
            pipeline.validate_chronological_splits(bad_splits)

    def test_unfitted_model_and_empty_batch_rejected(self) -> None:
        model = pipeline.DeterministicLinearRegressor()
        with self.assertRaises(RuntimeError):
            model.predict_batch([(0.0, 1.0)])

        records = pipeline.load_fixture()
        splits = pipeline.build_chronological_splits(records)
        model.fit(splits["train"])
        with self.assertRaises(pipeline.ShapeMismatchError):
            model.predict_batch([])


if __name__ == "__main__":
    unittest.main()
