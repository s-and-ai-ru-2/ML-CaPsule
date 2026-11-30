"""Unit tests for R41-T034 regression metric verification & cross-checking."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import unittest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from pipeline import (
    MetricContractError,
    compute_grouped_mae_averaging,
    compute_mae,
    compute_mape,
    compute_r2,
    independent_crosscheck_metrics,
    load_fixture,
    run_metric_verification,
)


class RegressionMetricContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = load_fixture()

    def test_fixture_labeled_synthetic_and_deterministic_formula(self) -> None:
        self.assertEqual(self.fixture["data_origin"], "synthetic")
        self.assertTrue(self.fixture["is_synthetic"])
        self.assertTrue(self.fixture["pipeline_verification_only"])
        self.assertFalse(self.fixture["real_dataset_substitute"])
        self.assertEqual(self.fixture["fixture_label"], "deterministic_formula_fixture")
        self.assertEqual(self.fixture["splits"]["train"], ["r1", "r2", "r3", "r4"])
        self.assertEqual(self.fixture["splits"]["validation"], ["r5"])
        self.assertEqual(self.fixture["splits"]["test"], ["r6"])

    def test_concrete_mae_anchor_truth_123_prediction_132_equals_two_thirds(self) -> None:
        truth = [1.0, 2.0, 3.0]
        pred = [1.0, 3.0, 2.0]
        metrics = independent_crosscheck_metrics(truth, pred)
        self.assertAlmostEqual(metrics["mae"], 2.0 / 3.0, places=14)
        self.assertAlmostEqual(metrics["mae_crosscheck"], 2.0 / 3.0, places=14)
        self.assertEqual(metrics["mae_exact_fraction"], "2/3")
        self.assertTrue(metrics["crosscheck_passed"])

    def test_explicit_zero_denominator_behaviors(self) -> None:
        # Empty input -> zero sample denominator
        with self.assertRaises(MetricContractError):
            compute_mae([], [])

        # R^2 with constant target (SS_tot == 0)
        val_none, status_none = compute_r2([9.0], [4.0], zero_denominator="return_none")
        self.assertIsNone(val_none)
        self.assertEqual(status_none, "undefined_zero_variance")

        val_sk_exact, status_sk = compute_r2(
            [5.0, 5.0], [5.0, 5.0], zero_denominator="sklearn_convention"
        )
        self.assertEqual(val_sk_exact, 1.0)
        self.assertEqual(status_sk, "zero_variance_fallback")

        val_sk_miss, _ = compute_r2(
            [5.0, 5.0], [4.0, 6.0], zero_denominator="sklearn_convention"
        )
        self.assertEqual(val_sk_miss, 0.0)

        with self.assertRaises(MetricContractError):
            compute_r2([9.0], [4.0], zero_denominator="raise")

        # MAPE with zero truth
        with self.assertRaises(MetricContractError):
            compute_mape([0.0, 2.0], [1.0, 2.0], zero_denominator="raise")
        mape_none, mape_status = compute_mape(
            [0.0, 2.0], [1.0, 2.0], zero_denominator="return_none"
        )
        self.assertIsNone(mape_none)
        self.assertEqual(mape_status, "undefined_zero_truth")

    def test_micro_vs_macro_averaging_definitions(self) -> None:
        # Group A: 4 samples with errors [1, 1, 1, 1] -> MAE = 1.0
        # Group B: 1 sample with error [6] -> MAE = 6.0
        # Micro MAE = (4*1 + 6) / 5 = 2.0; Macro MAE = (1.0 + 6.0) / 2 = 3.5
        avg = compute_grouped_mae_averaging(
            {
                "group_a": ([0, 0, 0, 0], [1, 1, 1, 1]),
                "group_b": ([0], [6]),
            }
        )
        self.assertAlmostEqual(avg["micro_mae"], 2.0, places=14)
        self.assertAlmostEqual(avg["macro_mae"], 3.5, places=14)

    def test_deterministic_formula_fixture_evaluation_and_single_sample_r2(self) -> None:
        report = run_metric_verification(self.fixture)
        self.assertAlmostEqual(report["metric_anchor_verification"]["mae"], 2.0 / 3.0, places=14)
        # Single-sample validation r5 and test r6 have SS_tot == 0 -> R^2 explicitly undefined
        val_ols = report["split_evaluations"]["validation"]["ols_metrics"]
        test_ols = report["split_evaluations"]["test"]["ols_metrics"]
        self.assertAlmostEqual(val_ols["mae"], 0.0, places=12)
        self.assertAlmostEqual(test_ols["mae"], 0.0, places=12)
        self.assertIsNone(val_ols["r2"])
        self.assertEqual(val_ols["r2_status"], "undefined_zero_variance")
        self.assertIsNone(test_ols["r2"])
        self.assertEqual(test_ols["r2_status"], "undefined_zero_variance")

        # Train split has 4 points -> R^2 for OLS = 1.0, R^2 for training-mean baseline = 0.0
        train_ols = report["split_evaluations"]["train"]["ols_metrics"]
        train_base = report["split_evaluations"]["train"]["training_mean_baseline_metrics"]
        self.assertAlmostEqual(train_ols["r2"], 1.0, places=12)
        self.assertAlmostEqual(train_base["r2"], 0.0, places=12)
        self.assertTrue(math.isfinite(report["micro_vs_macro_averaging"]["micro_mae"]))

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
