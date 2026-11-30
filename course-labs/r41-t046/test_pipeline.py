"""Unit tests for the bounded CPU gradient boosting smoke test (R41-T046)."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline


class TestR41T046SmokePipeline(unittest.TestCase):
    """Offline, CPU-only, bounded tests for course-labs/r41-t046."""

    def test_literal_synthetic_fixture_schema_and_values(self) -> None:
        records = pipeline.load_fixture()
        self.assertEqual(len(records), 8)
        self.assertEqual([r.x1 for r in records], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        self.assertEqual([r.x2 for r in records], [1.0] * 8)
        self.assertEqual([r.label for r in records], [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(
            [r.record_id for r in records],
            [f"rec-0{i}" for i in range(8)],
        )
        self.assertEqual(
            [r.group_id for r in records],
            ["grp-0", "grp-1", "grp-2", "grp-3", "grp-0", "grp-1", "grp-2", "grp-3"],
        )
        for rec in records:
            self.assertIn("synthetic", rec.data_origin.lower())

    def test_fixed_stratified_split_separation(self) -> None:
        records = pipeline.load_fixture()
        splits = pipeline.build_fixed_stratified_split(records)

        self.assertEqual([r.record_id for r in splits["train"]], ["rec-00", "rec-01", "rec-04", "rec-05"])
        self.assertEqual([r.record_id for r in splits["validation"]], ["rec-02", "rec-06"])
        self.assertEqual([r.record_id for r in splits["test"]], ["rec-03", "rec-07"])

        for split_name, expected_len in (("train", 4), ("validation", 2), ("test", 2)):
            part = splits[split_name]
            self.assertEqual(len(part), expected_len)
            self.assertEqual(sum(r.label for r in part), expected_len // 2)

        train_groups = {r.group_id for r in splits["train"]}
        val_groups = {r.group_id for r in splits["validation"]}
        test_groups = {r.group_id for r in splits["test"]}
        self.assertTrue(train_groups.isdisjoint(val_groups))
        self.assertTrue(train_groups.isdisjoint(test_groups))
        self.assertTrue(val_groups.isdisjoint(test_groups))

    def test_smoke_run_outputs_shapes_step_count_and_determinism(self) -> None:
        run_a = pipeline.run_smoke_pipeline(seed=42, n_steps=5, learning_rate=0.5)
        run_b = pipeline.run_smoke_pipeline(seed=42, n_steps=5, learning_rate=0.5)
        self.assertEqual(run_a, run_b)

        self.assertEqual(run_a["data_origin"], pipeline.SYNTHETIC_ORIGIN_LABEL)
        self.assertEqual(run_a["claim_scope"], pipeline.CLAIM_SCOPE_LABEL)
        self.assertLessEqual(run_a["bounds"]["actual_samples"], 32)
        self.assertEqual(run_a["bounds"]["recorded_step_count"], 5)
        self.assertLessEqual(run_a["bounds"]["recorded_step_count"], 20)

        model_info = run_a["model"]
        self.assertFalse(model_info["is_constant_naive_baseline"])
        self.assertEqual(len(model_info["loss_history"]), 5)
        for loss in model_info["loss_history"]:
            self.assertTrue(math.isfinite(loss))

        # Deliberate failure hook for non-zero exit verification when requested.
        if os.environ.get("R41_T046_FORCE_FAILURE") == "1":
            self.assertEqual(run_a["bounds"]["recorded_step_count"], 999)

        expected_lengths = {"train": 4, "validation": 2, "test": 2}
        for split_name, expected_len in expected_lengths.items():
            split_result = model_info["splits"][split_name]
            self.assertEqual(split_result["prediction_shape"], [expected_len])
            self.assertEqual(split_result["probability_shape"], [expected_len, 2])
            self.assertTrue(math.isfinite(split_result["log_loss"]))
            self.assertEqual(len(split_result["predictions"]), expected_len)
            for pred in split_result["predictions"]:
                self.assertIn(pred, (0, 1))
            for p0, p1 in split_result["probabilities"]:
                self.assertTrue(math.isfinite(p0) and math.isfinite(p1))
                self.assertAlmostEqual(p0 + p1, 1.0, places=5)
                self.assertGreaterEqual(p0, 0.0)
                self.assertGreaterEqual(p1, 0.0)

        # Verify monotonic training loss decrease and concrete deterministic predictions.
        self.assertLess(model_info["loss_history"][-1], model_info["loss_history"][0])
        self.assertEqual(model_info["splits"]["train"]["predictions"], [0, 0, 1, 1])
        self.assertEqual(model_info["splits"]["validation"]["predictions"], [0, 1])
        self.assertEqual(model_info["splits"]["test"]["predictions"], [1, 1])

    def test_constant_naive_baseline_is_explicitly_labelled(self) -> None:
        run = pipeline.run_smoke_pipeline()
        baseline = run["naive_baseline"]
        self.assertTrue(baseline["is_constant_naive_baseline"])
        self.assertEqual(baseline["model_kind"], "constant_naive_prior_baseline")
        self.assertEqual(baseline["splits"]["test"]["prediction_shape"], [2])
        self.assertTrue(math.isfinite(baseline["splits"]["test"]["log_loss"]))

    def test_rejects_excessive_samples_and_steps(self) -> None:
        records = pipeline.load_fixture()
        oversized = [
            pipeline.SampleRecord(
                record_id=f"extra-{i}",
                group_id=f"grp-{i % 4}",
                x1=float(i),
                x2=1.0,
                label=i % 2,
            )
            for i in range(33)
        ]
        with self.assertRaises(ValueError):
            pipeline.validate_sample_budget(oversized)

        with self.assertRaises(ValueError):
            pipeline.GradientBoostingSmokeClassifier(n_steps=21)
        with self.assertRaises(ValueError):
            pipeline.GradientBoostingSmokeClassifier(n_steps=0)
        with self.assertRaises(ValueError):
            pipeline.GradientBoostingSmokeClassifier(learning_rate=0.0)

        # Ensure fixture remains valid and untouched.
        self.assertEqual(len(records), 8)

    def test_rejects_group_leakage_and_bad_schema(self) -> None:
        records = pipeline.load_fixture()
        leaked_splits = {
            "train": records[:4],
            "validation": [records[4], records[5]],
            "test": [records[6], records[7]],
        }
        with self.assertRaises(ValueError):
            pipeline.validate_split_separation(leaked_splits)

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_csv = Path(tmpdir) / "bad.csv"
            bad_csv.write_text("record_id,x1,label\nr1,0,0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pipeline.load_fixture(bad_csv)

    def test_unfitted_model_predict_raises(self) -> None:
        model = pipeline.GradientBoostingSmokeClassifier()
        with self.assertRaises(RuntimeError):
            model.predict([(0.0, 1.0)])


if __name__ == "__main__":
    unittest.main()
