"""Unit tests for R41-T035 explicit train-only preprocessing contract."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import subprocess
import sys
import unittest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from pipeline import (
    ExplicitNumericPreprocessor,
    FEATURE_ORDER,
    OUTPUT_DTYPE,
    PreprocessingContaminationError,
    PreprocessingContractError,
    load_fixture,
    run_preprocessing_pipeline,
)


class ExplicitPreprocessingContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = load_fixture()

    def test_fixture_explicitly_labeled_synthetic_and_deterministic_formula(self) -> None:
        self.assertEqual(self.fixture["data_origin"], "synthetic")
        self.assertTrue(self.fixture["is_synthetic"])
        self.assertTrue(self.fixture["pipeline_verification_only"])
        self.assertFalse(self.fixture["real_dataset_substitute"])
        self.assertEqual(self.fixture["fixture_label"], "deterministic_formula_fixture")
        self.assertEqual(self.fixture["splits"]["train"], ["r1", "r2", "r3", "r4"])
        self.assertEqual(self.fixture["splits"]["validation"], ["r5"])
        self.assertEqual(self.fixture["splits"]["test"], ["r6"])

    def test_output_values_dtype_shape_and_feature_order(self) -> None:
        result = run_preprocessing_pipeline(self.fixture)
        params = result["fitted_parameters"]
        # Train x1 = [0, 1, 2, 3] -> mean = 1.5, std = sqrt(1.25)
        expected_std_x1 = math.sqrt(1.25)
        self.assertAlmostEqual(params["impute_means"]["x1"], 1.5, places=12)
        self.assertAlmostEqual(params["scale_means"]["x1"], 1.5, places=12)
        self.assertAlmostEqual(params["scale_stds"]["x1"], expected_std_x1, places=12)
        self.assertAlmostEqual(params["scale_means"]["x2"], 1.0, places=12)
        self.assertAlmostEqual(params["scale_stds"]["x2"], 1.0, places=12)

        train_out = result["transformed_splits"]["train"]
        val_out = result["transformed_splits"]["validation"]
        test_out = result["transformed_splits"]["test"]

        self.assertEqual(train_out["shape"], [4, 2])
        self.assertEqual(val_out["shape"], [1, 2])
        self.assertEqual(test_out["shape"], [1, 2])
        for split_out in (train_out, val_out, test_out):
            self.assertEqual(split_out["dtype"], OUTPUT_DTYPE)
            self.assertEqual(tuple(split_out["feature_order"]), FEATURE_ORDER)
            for row in split_out["values"]:
                self.assertEqual(len(row), 2)
                for cell in row:
                    self.assertIs(type(cell), float)
                    self.assertTrue(math.isfinite(cell))

        # Verify exact transformed values on r5 (x1=4 -> 2.5/sqrt(1.25)) and r6 (x1=5 -> 3.5/sqrt(1.25))
        self.assertAlmostEqual(val_out["values"][0][0], 2.5 / expected_std_x1, places=12)
        self.assertAlmostEqual(val_out["values"][0][1], 0.0, places=12)
        self.assertAlmostEqual(test_out["values"][0][0], 3.5 / expected_std_x1, places=12)
        self.assertAlmostEqual(test_out["values"][0][1], 0.0, places=12)
        self.assertAlmostEqual(val_out["mae"], 0.0, places=12)
        self.assertAlmostEqual(test_out["mae"], 0.0, places=12)

    def test_fitting_on_held_out_input_is_impossible_via_transform(self) -> None:
        train_rows = [r for r in self.fixture["records"] if r["split"] == "train"]
        pre = ExplicitNumericPreprocessor().fit(train_rows, held_out_ids=["r5", "r6"])

        snapshot_impute = dict(pre.impute_means_)
        snapshot_means = dict(pre.scale_means_)
        snapshot_stds = dict(pre.scale_stds_)
        snapshot_ids = pre.fitted_train_ids

        # Expose public transform with missing values and extreme held-out values:
        # fitted parameters must remain read-only and completely unchanged.
        held_out_probe = [
            {"record_id": "r5", "x1": None, "x2": 1.0, "target": 9.0},
            {"record_id": "r6", "x1": 9999.0, "x2": -500.0, "target": 11.0},
        ]
        transformed = pre.transform(held_out_probe)

        self.assertEqual(dict(pre.impute_means_), snapshot_impute)
        self.assertEqual(dict(pre.scale_means_), snapshot_means)
        self.assertEqual(dict(pre.scale_stds_), snapshot_stds)
        self.assertEqual(pre.fitted_train_ids, snapshot_ids)
        # Missing x1 on r5 was imputed using train mean (1.5) -> scaled value == 0.0
        self.assertAlmostEqual(transformed.values[0][0], 0.0, places=12)

        # Public parameter properties return read-only MappingProxyType views
        with self.assertRaises(TypeError):
            pre.scale_means_["x1"] = 99.0  # type: ignore[index]

    def test_deliberate_contamination_fixture_is_rejected(self) -> None:
        contam = self.fixture["deliberate_contamination_fixture"]
        by_id = {r["record_id"]: r for r in self.fixture["records"]}
        contam_rows = [by_id[rid] for rid in contam["fit_record_ids"]]

        with self.assertRaises(PreprocessingContaminationError):
            ExplicitNumericPreprocessor().fit(
                contam_rows, held_out_ids=contam["held_out_record_ids"]
            )

        # Even without held_out_ids argument, split="validation"/"test" tags in fit() are rejected
        with self.assertRaises(PreprocessingContaminationError):
            ExplicitNumericPreprocessor().fit(contam_rows)

    def test_rejects_malformed_schema_and_unfitted_transform(self) -> None:
        with self.assertRaises(RuntimeError):
            ExplicitNumericPreprocessor().transform(self.fixture["records"])

        bad_records = copy.deepcopy(self.fixture["records"])
        bad_records[0]["x1"] = "not-a-number"
        with self.assertRaises(PreprocessingContractError):
            ExplicitNumericPreprocessor().fit(bad_records[:4])

    def test_deliberate_expected_result_change_fails_nonzero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(LAB_DIR / "run_checks.py"), "--simulate-expected-mismatch"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("CHECK FAILED", proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
