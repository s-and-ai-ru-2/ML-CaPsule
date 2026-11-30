"""Unit tests for regression error-analysis reporting (R41-T048)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline


class TestR41T048ErrorAnalysis(unittest.TestCase):
    """Offline, CPU-only, bounded tests for course-labs/r41-t048."""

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

    def test_explicit_train_validation_test_split_isolation(self) -> None:
        records = pipeline.load_fixture()
        splits = pipeline.build_formula_split(records)
        self.assertEqual([r.record_id for r in splits["train"]], ["r1", "r2", "r3", "r4"])
        self.assertEqual([r.record_id for r in splits["validation"]], ["r5"])
        self.assertEqual([r.record_id for r in splits["test"]], ["r6"])

        leaked = {
            "train": records[:4],
            "validation": [records[3], records[4]],
            "test": [records[5]],
        }
        with self.assertRaises(ValueError):
            pipeline.validate_split_separation(leaked)

    def test_clean_predictions_produce_zero_error_rows(self) -> None:
        result = pipeline.run_error_analysis_smoke()
        clean = result["clean_baseline_report"]
        self.assertEqual(clean["error_rows"], [])
        self.assertEqual(clean["aggregate"]["total_evaluated"], 6)
        self.assertEqual(clean["aggregate"]["correct_count"], 6)
        self.assertEqual(clean["aggregate"]["error_count"], 0)
        self.assertEqual(clean["aggregate"]["counts_by_reason"], {})
        self.assertEqual(clean["aggregate"]["mae"], 0.0)

    def test_injected_wrong_prediction_appears_and_correct_excluded(self) -> None:
        result = pipeline.run_error_analysis_smoke(injected_overrides={"r6": 17.0})
        report = result["injected_error_report"]
        rows = report["error_rows"]
        agg = report["aggregate"]

        # Deliberate failure hook for non-zero exit verification when requested.
        if os.environ.get("R41_T048_FORCE_FAILURE") == "1":
            self.assertEqual(agg["error_count"], 999)

        # Only r6 (injected wrong prediction) appears; correct predictions r1..r5 do not.
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["record_id"], "r6")
        self.assertEqual(row["split"], "test")
        self.assertEqual(row["expected_value"], 11.0)
        self.assertEqual(row["predicted_value"], 17.0)
        self.assertEqual(row["abs_error"], 6.0)
        self.assertEqual(row["reason_category"], "injected_wrong_prediction")
        self.assertEqual(row["error_direction"], "overprediction")

        reported_ids = {item["record_id"] for item in rows}
        for correct_id in ("r1", "r2", "r3", "r4", "r5"):
            self.assertNotIn(correct_id, reported_ids)

        # Aggregate counts match detailed rows strictly.
        self.assertEqual(agg["total_evaluated"], 6)
        self.assertEqual(agg["correct_count"], 5)
        self.assertEqual(agg["error_count"], len(rows))
        self.assertEqual(sum(agg["counts_by_reason"].values()), len(rows))
        self.assertEqual(agg["counts_by_reason"], {"injected_wrong_prediction": 1})
        self.assertEqual(sum(agg["counts_by_split"].values()), len(rows))
        self.assertEqual(agg["counts_by_split"]["test"], 1)

    def test_multiple_error_categories_and_aggregate_consistency(self) -> None:
        records = pipeline.load_fixture()
        splits = pipeline.build_formula_split(records)
        preds = {rec.record_id: rec.target for rec in records}
        # Inject one deliberate error on r6 and perturb r5 as a natural model underprediction
        preds["r6"] = 15.0
        preds["r5"] = 6.5

        report = pipeline.build_error_analysis_report(
            splits=splits,
            predictions_by_id=preds,
            injected_error_ids={"r6"},
        )
        agg = report["aggregate"]
        rows = report["error_rows"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(agg["error_count"], 2)
        self.assertEqual(agg["correct_count"], 4)
        self.assertEqual(
            agg["counts_by_reason"],
            {"model_underprediction": 1, "injected_wrong_prediction": 1},
        )
        self.assertEqual(sum(agg["counts_by_reason"].values()), agg["error_count"])
        self.assertEqual(sum(agg["counts_by_split"].values()), agg["error_count"])

    def test_rejects_bad_schema_unknown_injection_id_and_unfitted_model(self) -> None:
        with self.assertRaises(ValueError):
            pipeline.run_error_analysis_smoke(injected_overrides={"r99": 0.0})

        unfitted = pipeline.DeterministicLinearRegressor()
        rec = pipeline.FormulaRecord(record_id="r1", x1=0.0, x2=1.0, target=1.0)
        with self.assertRaises(RuntimeError):
            unfitted.predict([rec])

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_csv = Path(tmpdir) / "bad.csv"
            bad_csv.write_text("record_id,x1,target\nr1,0,1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pipeline.load_fixture(bad_csv)


if __name__ == "__main__":
    unittest.main()
