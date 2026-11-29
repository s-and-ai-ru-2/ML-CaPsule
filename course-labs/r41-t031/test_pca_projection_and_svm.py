"""Unit tests for collinear PCA projection/reconstruction and bounded PCA+SVM pipeline."""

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

from pca_svm_pipeline import (
    PurePythonPCA,
    SyntheticSplitData,
    assert_collinear_projection_matches,
    component_alignment_metrics,
    generate_synthetic_pca_svm_splits,
    load_collinear_fixture,
    run_synthetic_pca_svm_pipeline,
    verify_collinear_projection,
)
from schema_validator import SchemaValidationError


class CollinearPCAProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = load_collinear_fixture()
        cls.expected_unit = (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))

    def test_fixture_is_explicitly_labeled_synthetic(self) -> None:
        self.assertEqual(self.fixture["data_origin"], "synthetic")
        self.assertTrue(self.fixture["is_synthetic"])
        self.assertTrue(self.fixture["pipeline_verification_only"])
        self.assertFalse(self.fixture["real_dataset_substitute"])
        self.assertIn("pipeline verification", self.fixture["disclaimer"].lower())

    def test_collinear_four_points_projection_and_reconstruction(self) -> None:
        result = verify_collinear_projection(self.fixture["records"])
        expected_points = [[-2.0, -2.0], [-1.0, -1.0], [1.0, 1.0], [2.0, 2.0]]

        assert_collinear_projection_matches(
            result,
            expected_points=expected_points,
            expected_unit_vector=self.expected_unit,
            expected_mean=(0.0, 0.0),
            tol=1e-9,
        )
        self.assertLess(result["max_abs_reconstruction_error"], 1e-12)
        self.assertLess(result["reconstruction_rmse"], 1e-12)
        self.assertAlmostEqual(
            result["component_alignment"]["abs_cosine_similarity"], 1.0, places=12
        )

    def test_reversed_component_sign_recovers_exact_points(self) -> None:
        points = [[-2.0, -2.0], [-1.0, -1.0], [1.0, 1.0], [2.0, 2.0]]
        pca = PurePythonPCA(n_components=1).fit(points)
        pca_flipped = pca.with_flipped_component_sign(0)

        assert pca.components_ is not None and pca_flipped.components_ is not None
        self.assertAlmostEqual(pca_flipped.components_[0][0], -pca.components_[0][0], places=12)
        self.assertAlmostEqual(pca_flipped.components_[0][1], -pca.components_[0][1], places=12)

        z_pos = pca.transform(points)
        z_neg = pca_flipped.transform(points)
        for p_pos, p_neg in zip(z_pos, z_neg):
            self.assertAlmostEqual(p_neg[0], -p_pos[0], places=12)

        rec_pos = pca.inverse_transform(z_pos)
        rec_neg = pca_flipped.inverse_transform(z_neg)
        for orig, r_pos, r_neg in zip(points, rec_pos, rec_neg):
            for j in range(2):
                self.assertAlmostEqual(r_pos[j], orig[j], places=12)
                self.assertAlmostEqual(r_neg[j], orig[j], places=12)

        alignment_neg = component_alignment_metrics(
            pca_flipped.components_[0], self.expected_unit
        )
        self.assertEqual(alignment_neg["matched_sign"], "-")
        self.assertLess(alignment_neg["min_distance_up_to_sign"], 1e-12)

    def test_deliberate_expected_result_change_fails(self) -> None:
        result = verify_collinear_projection(self.fixture["records"])
        tampered_points = [[-2.0, -2.0], [-1.0, -1.0], [1.0, 1.0], [2.0, 99.0]]
        with self.assertRaises(AssertionError):
            assert_collinear_projection_matches(
                result,
                expected_points=tampered_points,
                expected_unit_vector=self.expected_unit,
                tol=1e-9,
            )

        with self.assertRaises(AssertionError):
            assert_collinear_projection_matches(
                result,
                expected_points=[[-2.0, -2.0], [-1.0, -1.0], [1.0, 1.0], [2.0, 2.0]],
                expected_unit_vector=(1.0, 0.0),
                tol=1e-9,
            )

        run_checks = LAB_DIR / "run_checks.py"
        proc = subprocess.run(
            [sys.executable, str(run_checks), "--simulate-expected-mismatch"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("AssertionError", proc.stdout + proc.stderr)


class SyntheticPCASVMSeparationTests(unittest.TestCase):
    def test_fixed_seed_reproducibility_and_explicit_labels(self) -> None:
        res_a = run_synthetic_pca_svm_pipeline(seed=42)
        res_b = run_synthetic_pca_svm_pipeline(seed=42)
        self.assertEqual(res_a, res_b)
        self.assertTrue(res_a["is_synthetic"])
        self.assertTrue(res_a["pipeline_verification_only"])
        self.assertFalse(res_a["real_dataset_substitute"])
        self.assertTrue(res_a["split_disjoint_verified"])
        self.assertEqual(res_a["pca_fit_scope"], "train_only")
        self.assertEqual(res_a["split_sizes"], {"train": 24, "validation": 12, "test": 12})
        self.assertGreaterEqual(res_a["train_accuracy"], 0.9)
        self.assertGreaterEqual(res_a["validation_accuracy"], 0.9)
        self.assertGreaterEqual(res_a["test_accuracy"], 0.9)

    def test_no_test_leakage_into_pca_or_hyperparameter_selection(self) -> None:
        baseline_splits = generate_synthetic_pca_svm_splits(seed=42)
        perturbed_test_records = copy.deepcopy(baseline_splits.test_records)
        perturbed_test_labels = {
            rid: 1 - label for rid, label in baseline_splits.test_labels.items()
        }

        perturbed_splits = SyntheticSplitData(
            metadata=dict(baseline_splits.metadata),
            train_records=baseline_splits.train_records,
            train_labels=baseline_splits.train_labels,
            validation_records=baseline_splits.validation_records,
            validation_labels=baseline_splits.validation_labels,
            test_records=perturbed_test_records,
            test_labels=perturbed_test_labels,
        )

        res_base = run_synthetic_pca_svm_pipeline(baseline_splits, seed=42)
        res_pert = run_synthetic_pca_svm_pipeline(perturbed_splits, seed=42)

        self.assertEqual(res_base["pca_mean_train"], res_pert["pca_mean_train"])
        self.assertEqual(res_base["pca_component_train"], res_pert["pca_component_train"])
        self.assertEqual(
            res_base["validation_model_selection"], res_pert["validation_model_selection"]
        )
        self.assertEqual(res_base["selected_C"], res_pert["selected_C"])
        self.assertNotEqual(res_base["test_accuracy"], res_pert["test_accuracy"])

    def test_rejects_overlapping_split_ids_and_invalid_split_records(self) -> None:
        splits = generate_synthetic_pca_svm_splits(seed=42)
        leaking_val = copy.deepcopy(splits.validation_records)
        leaking_labels = dict(splits.validation_labels)
        leaked_id = splits.train_records[0]["record_id"]
        leaking_val[0]["record_id"] = leaked_id
        leaking_labels[leaked_id] = 0

        overlapping_splits = SyntheticSplitData(
            metadata=dict(splits.metadata),
            train_records=splits.train_records,
            train_labels=splits.train_labels,
            validation_records=leaking_val,
            validation_labels=leaking_labels,
            test_records=splits.test_records,
            test_labels=splits.test_labels,
        )
        with self.assertRaises(ValueError):
            run_synthetic_pca_svm_pipeline(overlapping_splits, seed=42)

        bad_val = copy.deepcopy(splits.validation_records)
        bad_val[0]["x2"] = "malformed_text"
        bad_splits = SyntheticSplitData(
            metadata=dict(splits.metadata),
            train_records=splits.train_records,
            train_labels=splits.train_labels,
            validation_records=bad_val,
            validation_labels=splits.validation_labels,
            test_records=splits.test_records,
            test_labels=splits.test_labels,
        )
        with self.assertRaises(SchemaValidationError):
            run_synthetic_pca_svm_pipeline(bad_splits, seed=42)


if __name__ == "__main__":
    unittest.main()
