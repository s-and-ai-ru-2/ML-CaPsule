"""Unit tests for metric correctness and 4x4 image smoke fixture (R41-T044)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestFashionMnistMetricCorrectness(unittest.TestCase):
    """Offline, CPU-only tests for averaging, zero-denominator, and smoke fixture metrics."""

    def test_literal_4x4_image_fixture_contract(self) -> None:
        payload = pipeline.load_fixture()
        self.assertTrue(payload["is_synthetic"])
        self.assertEqual(payload["fixture_label"], "synthetic_4x4_grayscale_smoke_fixture")
        self.assertIn("cpu smoke fixture", payload["disclaimer"].lower())

        records = payload["records"]
        self.assertEqual(len(records), 6)
        zeros = [r for r in records if r["label"] == 0]
        diags = [r for r in records if r["label"] == 1]
        self.assertEqual(len(zeros), 3)
        self.assertEqual(len(diags), 3)

        expected_diag = [
            [255, 0, 0, 0],
            [0, 255, 0, 0],
            [0, 0, 255, 0],
            [0, 0, 0, 255],
        ]
        for rec in zeros:
            self.assertEqual(rec["pixels"], [[0] * 4 for _ in range(4)])
        for rec in diags:
            self.assertEqual(rec["pixels"], expected_diag)
        self.assertEqual(len({r["record_id"] for r in records}), 6)
        self.assertEqual(len({r["group_id"] for r in records}), 6)

    def test_canonical_classification_and_regression_metric_checks(self) -> None:
        # Done-when canonical classification: truth=[1,1,0,0], pred=[1,0,1,0] -> P=R=0.5
        for avg in ("binary", "macro", "micro"):
            res = pipeline.compute_classification_metrics(
                [1, 1, 0, 0], [1, 0, 1, 0], average=avg, zero_division=0.0
            )
            self.assertAlmostEqual(res["precision"], 0.5, places=9)
            self.assertAlmostEqual(res["recall"], 0.5, places=9)
            self.assertAlmostEqual(res["f1"], 0.5, places=9)
            self.assertAlmostEqual(res["accuracy"], 0.5, places=9)

        cross = pipeline.independent_binary_metric_crosscheck([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertAlmostEqual(cross["precision"], 0.5, places=9)
        self.assertAlmostEqual(cross["recall"], 0.5, places=9)

        # Done-when canonical regression: truth=[1,2,3], pred=[1,3,2] -> MAE=2/3
        mae = pipeline.compute_regression_mae([1, 2, 3], [1, 3, 2])
        self.assertAlmostEqual(mae, 2.0 / 3.0, places=9)

    def test_averaging_differences_and_zero_denominator_policies(self) -> None:
        # Imbalanced case: binary vs macro differ explicitly
        truth = [1, 1, 1, 0]
        pred = [1, 1, 0, 0]
        binary_res = pipeline.compute_classification_metrics(truth, pred, average="binary")
        macro_res = pipeline.compute_classification_metrics(truth, pred, average="macro")
        micro_res = pipeline.compute_classification_metrics(truth, pred, average="micro")
        self.assertAlmostEqual(binary_res["precision"], 1.0, places=9)
        self.assertAlmostEqual(binary_res["recall"], 2.0 / 3.0, places=9)
        self.assertAlmostEqual(macro_res["precision"], 0.75, places=9)  # (1.0 + 0.5) / 2
        self.assertAlmostEqual(macro_res["recall"], (2.0 / 3.0 + 1.0) / 2.0, places=9)
        self.assertAlmostEqual(micro_res["accuracy"], 0.75, places=9)

        # Zero denominator: no predicted positives and no true positives -> TP=FP=FN=0
        z0 = pipeline.compute_classification_metrics(
            [0, 0], [0, 0], average="binary", pos_label=1, zero_division=0.0
        )
        self.assertEqual(z0["precision"], 0.0)
        self.assertEqual(z0["recall"], 0.0)
        self.assertEqual(z0["f1"], 0.0)

        z1 = pipeline.compute_classification_metrics(
            [0, 0], [0, 0], average="binary", pos_label=1, zero_division=1.0
        )
        self.assertEqual(z1["precision"], 1.0)
        self.assertEqual(z1["recall"], 1.0)

        with self.assertRaises(ZeroDivisionError):
            pipeline.compute_classification_metrics(
                [0, 0], [0, 0], average="binary", pos_label=1, zero_division="raise"
            )

    def test_failure_cases_and_group_leakage_rejected(self) -> None:
        with self.assertRaises(ValueError):
            pipeline.compute_classification_metrics([1, 0], [1])
        with self.assertRaises(ValueError):
            pipeline.compute_regression_mae([1, True], [1, 2])
        with self.assertRaises(ValueError):
            pipeline.validate_image_records(
                [
                    {
                        "record_id": "bad",
                        "group_id": "g1",
                        "pixels": [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 256]],
                        "label": 0,
                    }
                ]
            )

        records = pipeline.validate_image_records(pipeline.load_fixture()["records"])
        records[1]["group_id"] = "g1"  # Share g1 across train (img1) and validation (img2)
        with self.assertRaises(ValueError) as ctx:
            pipeline.validate_group_disjoint_splits(
                records,
                {"train": ["img1", "img4"], "validation": ["img2", "img5"], "test": ["img3", "img6"]},
            )
        self.assertIn("Group leakage", str(ctx.exception))

    def test_end_to_end_smoke_pipeline_and_crosscheck(self) -> None:
        run_a = pipeline.run_pipeline(seed=42)
        run_b = pipeline.run_pipeline(seed=42)
        self.assertEqual(run_a, run_b)
        self.assertEqual(
            run_a["evaluation_scope"],
            "pipeline_verification_only_not_real_world_performance",
        )
        for split_name in ("train", "validation", "test"):
            split_m = run_a["smoke_fixture_metrics"][split_name]
            self.assertAlmostEqual(
                split_m["binary"]["precision"], split_m["crosscheck"]["precision"], places=9
            )
            self.assertAlmostEqual(
                split_m["binary"]["recall"], split_m["crosscheck"]["recall"], places=9
            )
            self.assertAlmostEqual(
                split_m["binary"]["f1"], split_m["crosscheck"]["f1"], places=9
            )


if __name__ == "__main__":
    unittest.main()
