"""Unit tests for the Concrete strength regression data contract (R41-T041)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestConcreteStrengthDataContract(unittest.TestCase):
    """Offline, CPU-only verification tests for schema validation and fixture results."""

    def test_valid_synthetic_fixture_passes_and_matches_literal_contract(self) -> None:
        payload = pipeline.load_fixture()
        self.assertTrue(payload["is_synthetic"])
        self.assertEqual(payload["fixture_label"], "synthetic_deterministic_formula_fixture")
        self.assertIn("pipeline verification", payload["disclaimer"].lower())

        records = payload["records"]
        self.assertEqual(len(records), 6)
        self.assertEqual([r["record_id"] for r in records], ["r1", "r2", "r3", "r4", "r5", "r6"])
        self.assertEqual([r["x1"] for r in records], [0, 1, 2, 3, 4, 5])
        self.assertEqual([r["x2"] for r in records], [1, 1, 1, 1, 1, 1])
        self.assertEqual([r["target"] for r in records], [2 * r["x1"] + 1 for r in records])

        self.assertEqual(payload["splits"]["train"], ["r1", "r2", "r3", "r4"])
        self.assertEqual(payload["splits"]["validation"], ["r5"])
        self.assertEqual(payload["splits"]["test"], ["r6"])

        result = pipeline.validate_records(records, raise_on_error=True)
        self.assertTrue(result.valid)
        self.assertEqual(result.total_records, 6)
        self.assertEqual(len(result.valid_records), 6)
        self.assertEqual(len(result.failures), 0)

    def test_missing_and_invalid_record_id_failures(self) -> None:
        bad_rows = [
            {"x1": 0, "x2": 1, "target": 1},
            {"record_id": None, "x1": 1, "x2": 1, "target": 3},
            {"record_id": "   ", "x1": 2, "x2": 1, "target": 5},
            {"record_id": 101, "x1": 3, "x2": 1, "target": 7},
        ]
        result = pipeline.validate_records(bad_rows)
        self.assertFalse(result.valid)
        self.assertEqual(result.total_records, 4)
        self.assertEqual(len(result.valid_records), 0)
        self.assertEqual(len(result.failures), 4)

        for failure in result.failures:
            self.assertEqual(failure.field, "record_id")
            self.assertIsNone(failure.record_id)

        self.assertIn("missing required field", result.failures[0].reason)
        self.assertIn("None", result.failures[1].reason)
        self.assertIn("empty or whitespace", result.failures[2].reason)
        self.assertIn("int", result.failures[3].reason)

    def test_duplicate_record_id_fails_with_specific_reason_and_no_silent_drop(self) -> None:
        rows = [
            {"record_id": "r1", "x1": 0, "x2": 1, "target": 1},
            {"record_id": "r2", "x1": 1, "x2": 1, "target": 3},
            {"record_id": "r2", "x1": 2, "x2": 1, "target": 5},
            {"record_id": "r3", "x1": 3, "x2": 1, "target": 7},
        ]
        result = pipeline.validate_records(rows)
        self.assertFalse(result.valid)
        self.assertEqual(result.total_records, 4)
        self.assertEqual(len(result.valid_records), 3)
        self.assertEqual(len(result.failures), 1)

        failure = result.failures[0]
        self.assertEqual(failure.row_index, 2)
        self.assertEqual(failure.record_id, "r2")
        self.assertEqual(failure.field, "record_id")
        self.assertIn("duplicate record_id 'r2'", failure.reason)
        self.assertIn("row 1", failure.reason)

    def test_malformed_numeric_text_and_tensor_data_failures(self) -> None:
        rows = [
            {"record_id": "bad_text", "x1": "not_a_number", "x2": 1, "target": 1},
            {"record_id": "bad_num_str", "x1": 1, "x2": "1.0", "target": 3},
            {"record_id": "bad_tensor_list", "x1": [2.0, 3.0], "x2": 1, "target": 5},
            {"record_id": "bad_tensor_dict", "x1": 3, "x2": 1, "target": {"tensor": [7.0]}},
            {"record_id": "bad_bool", "x1": True, "x2": 1, "target": 1},
            {"record_id": "bad_nan", "x1": math.nan, "x2": 1, "target": 1},
            {"record_id": "bad_inf", "x1": 4, "x2": math.inf, "target": 9},
            {"record_id": "bad_none", "x1": 5, "x2": 1, "target": None},
        ]
        result = pipeline.validate_records(rows)
        self.assertFalse(result.valid)
        self.assertEqual(result.total_records, 8)
        self.assertEqual(len(result.valid_records), 0)
        self.assertEqual(len(result.failures), 8)

        by_id = {f.record_id: f for f in result.failures}
        self.assertEqual(by_id["bad_text"].field, "x1")
        self.assertIn("text data", by_id["bad_text"].reason)

        self.assertEqual(by_id["bad_num_str"].field, "x2")
        self.assertIn("text data", by_id["bad_num_str"].reason)

        self.assertEqual(by_id["bad_tensor_list"].field, "x1")
        self.assertIn("tensor/sequence", by_id["bad_tensor_list"].reason)

        self.assertEqual(by_id["bad_tensor_dict"].field, "target")
        self.assertIn("tensor/sequence/mapping", by_id["bad_tensor_dict"].reason)

        self.assertEqual(by_id["bad_bool"].field, "x1")
        self.assertIn("bool", by_id["bad_bool"].reason)

        self.assertEqual(by_id["bad_nan"].field, "x1")
        self.assertIn("non-finite", by_id["bad_nan"].reason)

        self.assertEqual(by_id["bad_inf"].field, "x2")
        self.assertIn("non-finite", by_id["bad_inf"].reason)

        self.assertEqual(by_id["bad_none"].field, "target")
        self.assertIn("None", by_id["bad_none"].reason)

        with self.assertRaises(pipeline.ContractValidationError) as ctx:
            pipeline.validate_records(rows, raise_on_error=True)
        self.assertEqual(len(ctx.exception.result.failures), 8)

    def test_missing_feature_and_unexpected_field_failures(self) -> None:
        rows = [
            {"record_id": "missing_x2", "x1": 1, "target": 3},
            {"record_id": "extra_col", "x1": 2, "x2": 1, "target": 5, "leak": 99},
        ]
        result = pipeline.validate_records(rows)
        self.assertFalse(result.valid)
        self.assertEqual(len(result.failures), 2)
        self.assertEqual(result.failures[0].record_id, "missing_x2")
        self.assertEqual(result.failures[0].field, "x2")
        self.assertIn("missing required field", result.failures[0].reason)

        self.assertEqual(result.failures[1].record_id, "extra_col")
        self.assertEqual(result.failures[1].field, "leak")
        self.assertIn("unexpected field", result.failures[1].reason)

    def test_split_separation_rejects_overlap_and_missing_records(self) -> None:
        payload = pipeline.load_fixture()
        valid_records = pipeline.validate_records(payload["records"]).valid_records

        with self.assertRaises(ValueError) as overlap_ctx:
            pipeline.validate_splits(
                valid_records,
                {
                    "train": ["r1", "r2", "r3", "r4"],
                    "validation": ["r4", "r5"],
                    "test": ["r6"],
                },
            )
        self.assertIn("Split leakage", str(overlap_ctx.exception))

        with self.assertRaises(ValueError) as unassigned_ctx:
            pipeline.validate_splits(
                valid_records,
                {
                    "train": ["r1", "r2", "r3"],
                    "validation": ["r5"],
                    "test": ["r6"],
                },
            )
        self.assertIn("Unassigned", str(unassigned_ctx.exception))

    def test_deterministic_pipeline_verification_result(self) -> None:
        run_a = pipeline.run_pipeline(seed=42)
        run_b = pipeline.run_pipeline(seed=42)
        self.assertEqual(run_a, run_b)

        self.assertEqual(
            run_a["evaluation_scope"],
            "pipeline_verification_only_not_real_world_performance",
        )
        self.assertTrue(run_a["is_synthetic"])
        self.assertEqual(
            run_a["split_ids"],
            {"train": ["r1", "r2", "r3", "r4"], "validation": ["r5"], "test": ["r6"]},
        )

        self.assertAlmostEqual(run_a["model"]["weight_x1"], 2.0, places=9)
        self.assertAlmostEqual(run_a["model"]["weight_x2"], 0.0, places=9)
        self.assertAlmostEqual(run_a["model"]["bias"], 1.0, places=9)

        self.assertAlmostEqual(run_a["metrics"]["validation"]["mae"], 0.0, places=9)
        self.assertAlmostEqual(
            run_a["metrics"]["validation"]["predictions"][0]["y_pred"],
            9.0,
            places=9,
        )
        self.assertAlmostEqual(run_a["metrics"]["test"]["mae"], 0.0, places=9)
        self.assertAlmostEqual(
            run_a["metrics"]["test"]["predictions"][0]["y_pred"],
            11.0,
            places=9,
        )


if __name__ == "__main__":
    unittest.main()
