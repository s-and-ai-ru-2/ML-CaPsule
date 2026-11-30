"""Unit tests for training-only numeric preprocessing contract (R41-T045)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestIrisKnnPreprocessingContract(unittest.TestCase):
    """Offline, CPU-only tests for preprocessing contract and anti-contamination."""

    def test_literal_eight_row_fixture_contract(self) -> None:
        payload = pipeline.load_fixture()
        self.assertTrue(payload["is_synthetic"])
        self.assertEqual(payload["fixture_label"], "synthetic_stratified_preprocessing_fixture")
        self.assertIn("not observations from the uci iris dataset", payload["disclaimer"].lower())

        records = payload["records"]
        self.assertEqual(len(records), 8)
        self.assertEqual([r["x1"] for r in records], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([r["x2"] for r in records], [1] * 8)
        self.assertEqual([r["label"] for r in records], [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(len({r["record_id"] for r in records}), 8)
        self.assertEqual(len({r["group_id"] for r in records}), 8)

    def test_output_values_dtype_and_shape_asserted(self) -> None:
        report_a = pipeline.run_pipeline(seed=42)
        report_b = pipeline.run_pipeline(seed=42)
        self.assertEqual(report_a, report_b)
        self.assertEqual(
            report_a["evaluation_scope"],
            "pipeline_verification_only_not_real_world_performance",
        )

        # Training x1=[0,2,4,6] -> mean=3.0, std=sqrt(5.0); x2=[1,1,1,1] -> mean=1.0, scale=1.0
        self.assertEqual(report_a["fitted_params"]["mean"], [3.0, 1.0])
        self.assertAlmostEqual(report_a["fitted_params"]["scale"][0], math.sqrt(5.0), places=9)
        self.assertEqual(report_a["fitted_params"]["scale"][1], 1.0)

        payload = pipeline.load_fixture()
        splits = pipeline.validate_stratified_splits(
            pipeline.validate_records(payload["records"]), payload["splits"]
        )
        prep = pipeline.NumericPreprocessor().fit(splits["train"])
        X_val = prep.transform(splits["validation"])
        X_test = prep.transform(splits["test"])

        self.assertEqual(X_val.dtype, np.float64)
        self.assertEqual(X_val.shape, (2, 2))
        self.assertEqual(X_test.dtype, np.float64)
        self.assertEqual(X_test.shape, (2, 2))

        inv_sqrt5 = 1.0 / math.sqrt(5.0)
        np.testing.assert_allclose(X_val, np.array([[-2.0 * inv_sqrt5, 0.0], [2.0 * inv_sqrt5, 0.0]]))
        np.testing.assert_allclose(X_test, np.array([[0.0, 0.0], [4.0 * inv_sqrt5, 0.0]]))

        self.assertAlmostEqual(report_a["splits"]["validation"]["accuracy"], 1.0, places=9)
        self.assertAlmostEqual(report_a["splits"]["test"]["accuracy"], 1.0, places=9)

    def test_transform_cannot_fit_on_held_out_input(self) -> None:
        payload = pipeline.load_fixture()
        splits = pipeline.validate_stratified_splits(
            pipeline.validate_records(payload["records"]), payload["splits"]
        )
        prep = pipeline.NumericPreprocessor().fit(splits["train"])
        mean_before = prep.mean_.copy()
        scale_before = prep.scale_.copy()

        # Calling transform on extreme held-out values cannot alter fitted parameters.
        extreme_heldout = [
            {"record_id": "h1", "group_id": "gh1", "x1": 1_000_000, "x2": 500, "label": 1}
        ]
        out = prep.transform(extreme_heldout)
        self.assertEqual(out.dtype, np.float64)
        self.assertEqual(out.shape, (1, 2))
        np.testing.assert_array_equal(prep.mean_, mean_before)
        np.testing.assert_array_equal(prep.scale_, scale_before)

        # Calling transform without fitting or refitting a fitted instance must fail.
        with self.assertRaises(RuntimeError):
            pipeline.NumericPreprocessor().transform(extreme_heldout)
        with self.assertRaises(RuntimeError):
            prep.fit(splits["validation"], split_name="train")
        with self.assertRaises(pipeline.ContaminationError):
            pipeline.NumericPreprocessor().fit(splits["validation"], split_name="validation")

    def test_contamination_fixture_and_contract_violations_rejected(self) -> None:
        payload = pipeline.load_fixture()
        records = pipeline.validate_records(payload["records"])

        # Deliberate contamination: overlapping record_id across train & test
        with self.assertRaises(pipeline.ContaminationError):
            pipeline.validate_stratified_splits(
                records,
                {
                    "train": ["r1", "r3", "r5", "r7"],
                    "validation": ["r2", "r6"],
                    "test": ["r7", "r8"],
                },
            )

        # Deliberate contamination: held-out row shares group_id with training row
        contaminated_heldout = [
            {"record_id": "r9", "group_id": "g1", "x1": 9, "x2": 1, "label": 1}
        ]
        with self.assertRaises(pipeline.ContaminationError):
            pipeline.assert_no_split_contamination(records[:4], contaminated_heldout)

        # Feature order validation
        prep = pipeline.NumericPreprocessor().fit(records[:4])
        with self.assertRaises(ValueError):
            prep.transform(records[4:6], feature_order=("x2", "x1"))

        # Label set validation & missing-value policy rejection
        with self.assertRaises(ValueError):
            pipeline.validate_records(
                [{"record_id": "bad_lbl", "group_id": "gb", "x1": 1, "x2": 1, "label": 2}]
            )
        with self.assertRaises(ValueError):
            pipeline.validate_records(
                [{"record_id": "bad_nan", "group_id": "gb", "x1": math.nan, "x2": 1, "label": 0}]
            )
        with self.assertRaises(ValueError):
            pipeline.validate_records(
                [{"record_id": "bad_none", "group_id": "gb", "x1": 1, "x2": None, "label": 0}]
            )


if __name__ == "__main__":
    unittest.main()
