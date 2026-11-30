"""Unit tests for R41-T033 training-mean baseline comparison pipeline."""

from __future__ import annotations

import copy
from pathlib import Path
import subprocess
import sys
import unittest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from pipeline import (
    BaselineContractError,
    SimpleTrainLinearModel,
    TrainingMeanBaseline,
    load_fixture,
    partition_explicit_splits,
    run_baseline_comparison,
)


class DeterministicFormulaBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = load_fixture()

    def test_fixture_explicitly_labeled_deterministic_formula_and_synthetic(self) -> None:
        self.assertEqual(self.fixture["data_origin"], "synthetic")
        self.assertTrue(self.fixture["is_synthetic"])
        self.assertTrue(self.fixture["pipeline_verification_only"])
        self.assertFalse(self.fixture["real_dataset_substitute"])
        self.assertEqual(self.fixture["fixture_label"], "deterministic_formula_fixture")
        self.assertEqual(self.fixture["splits"]["train"], ["r1", "r2", "r3", "r4"])
        self.assertEqual(self.fixture["splits"]["validation"], ["r5"])
        self.assertEqual(self.fixture["splits"]["test"], ["r6"])

        rows = self.fixture["records"]
        self.assertEqual([r["x1"] for r in rows], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertTrue(all(r["x2"] == 1.0 for r in rows))
        self.assertEqual([r["target"] for r in rows], [1.0, 3.0, 5.0, 7.0, 9.0, 11.0])

    def test_training_mean_baseline_uses_only_train_rows(self) -> None:
        result = run_baseline_comparison(self.fixture)
        # Train targets are [1, 3, 5, 7] -> mean = 4.0 (NOT 6.0 across all 6 rows)
        self.assertAlmostEqual(result["training_mean_baseline_value"], 4.0, places=12)

        val_eval = result["evaluations"]["validation"]
        self.assertEqual(val_eval["y_true"], [9.0])
        self.assertEqual(val_eval["baseline_predictions"], [4.0])
        self.assertAlmostEqual(val_eval["baseline_metrics"]["mae"], 5.0, places=12)

        test_eval = result["evaluations"]["test"]
        self.assertEqual(test_eval["y_true"], [11.0])
        self.assertEqual(test_eval["baseline_predictions"], [4.0])
        self.assertAlmostEqual(test_eval["baseline_metrics"]["mae"], 7.0, places=12)

        # Linear model fitted on train recovers y = 2*x1 + 1 -> zero error on held-out r5, r6
        self.assertAlmostEqual(result["linear_model_weights"][0], 2.0, places=12)
        self.assertAlmostEqual(result["linear_model_weights"][1], 1.0, places=12)
        self.assertAlmostEqual(val_eval["linear_model_metrics"]["mae"], 0.0, places=12)
        self.assertAlmostEqual(test_eval["linear_model_metrics"]["mae"], 0.0, places=12)

    def test_held_out_target_mutation_cannot_affect_fitted_baseline_parameters(self) -> None:
        perturbed = copy.deepcopy(self.fixture)
        for rec in perturbed["records"]:
            if rec["record_id"] in ("r5", "r6"):
                rec["target"] = 10000.0

        clean_res = run_baseline_comparison(self.fixture)
        perturbed_res = run_baseline_comparison(perturbed)
        self.assertEqual(
            clean_res["training_mean_baseline_value"],
            perturbed_res["training_mean_baseline_value"],
        )
        self.assertEqual(
            clean_res["linear_model_weights"],
            perturbed_res["linear_model_weights"],
        )

    def test_rejects_overlapping_splits_and_invalid_inputs(self) -> None:
        bad_splits = {
            "train": ["r1", "r2", "r3", "r4"],
            "validation": ["r4", "r5"],  # r4 leaked from train
            "test": ["r6"],
        }
        with self.assertRaises(BaselineContractError):
            partition_explicit_splits(self.fixture["records"], bad_splits)

        with self.assertRaises(BaselineContractError):
            TrainingMeanBaseline().fit([])

        bad_records = copy.deepcopy(self.fixture["records"])
        bad_records[0]["target"] = float("nan")
        with self.assertRaises(BaselineContractError):
            partition_explicit_splits(bad_records, self.fixture["splits"])

        with self.assertRaises(RuntimeError):
            TrainingMeanBaseline().predict([])
        with self.assertRaises(RuntimeError):
            SimpleTrainLinearModel().predict([])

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
