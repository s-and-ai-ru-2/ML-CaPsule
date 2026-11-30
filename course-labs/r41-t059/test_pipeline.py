"""Unit tests for R41-T059 time-series interface robustness."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (  # noqa: E402
    align_and_validate_records,
    load_fixture,
    permute_record_delivery_order,
    run_forecast_pipeline,
)


class TestR41T059Robustness(unittest.TestCase):
    def test_literal_fixture_and_chronological_splits(self) -> None:
        fixture = load_fixture()
        self.assertTrue(fixture["is_synthetic"])
        records = fixture["records"]
        self.assertEqual([r["record_id"] for r in records], [f"d{i}" for i in range(1, 11)])
        self.assertEqual([r["value"] for r in records], [10, 12, 11, 13, 15, 14, 16, 18, 17, 19])

        res = run_forecast_pipeline(records)
        self.assertEqual(res["splits"]["train"], ["d1", "d2", "d3", "d4", "d5", "d6"])
        self.assertEqual(res["splits"]["validation"], ["d7", "d8"])
        self.assertEqual(res["splits"]["test"], ["d9", "d10"])
        self.assertEqual(res["validation"]["prediction_shape"], [2])
        self.assertEqual(res["test"]["prediction_shape"], [2])

    def test_valid_record_order_change_preserves_result_after_id_alignment(self) -> None:
        canonical = load_fixture()["records"]
        permuted = permute_record_delivery_order(canonical, seed=42)
        self.assertNotEqual([r["record_id"] for r in permuted], [r["record_id"] for r in canonical])

        baseline_result = run_forecast_pipeline(canonical)
        aligned_result = run_forecast_pipeline(permuted)
        self.assertEqual(baseline_result, aligned_result)

    def test_unsupported_inputs_are_rejected(self) -> None:
        canonical = load_fixture()["records"]

        # Missing field
        missing_field = copy.deepcopy(canonical)
        del missing_field[3]["value"]
        with self.assertRaises(ValueError):
            align_and_validate_records(missing_field)

        # Unseen / non-numeric string token
        unseen_token = copy.deepcopy(canonical)
        unseen_token[4]["value"] = "MISSING_TOKEN"
        with self.assertRaises(ValueError):
            align_and_validate_records(unseen_token)

        # Shape mismatch (truncated sequence)
        with self.assertRaises(ValueError):
            align_and_validate_records(canonical[:8])

        # Duplicate record ID
        dup_id = copy.deepcopy(canonical)
        dup_id[1]["record_id"] = "d1"
        with self.assertRaises(ValueError):
            align_and_validate_records(dup_id)

    def test_deliberate_expected_change_fails(self) -> None:
        res = run_forecast_pipeline()
        with self.assertRaises(AssertionError):
            self.assertEqual(res["test"]["predicted_values"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
