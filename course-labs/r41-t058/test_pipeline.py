"""Unit tests for R41-T058 RFM clustering and error-analysis report."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (  # noqa: E402
    assign_nearest_centroids,
    build_error_analysis_report,
    load_fixture,
    run_error_analysis_smoke,
    validate_records,
    validate_splits,
)


class TestR41T058RFMErrorAnalysis(unittest.TestCase):
    def test_literal_fixture_and_nearest_centroid_assignments(self) -> None:
        fixture = load_fixture()
        self.assertTrue(fixture["is_synthetic"])
        records = fixture["records"]
        coords = [(r["x1"], r["x2"]) for r in records]
        self.assertEqual(coords, [(0, 0), (0, 1), (1, 0), (5, 5), (5, 6), (6, 5)])

        assignments = assign_nearest_centroids(records, fixture["fixed_centroids"])
        self.assertEqual(assignments, [0, 0, 0, 1, 1, 1])
        self.assertEqual(assignments, fixture["expected_assignments"])

        splits = validate_splits(records, fixture["explicit_splits"])
        self.assertEqual(set(splits.keys()), {"train", "validation", "test"})

    def test_injected_wrong_prediction_appears_and_correct_excluded(self) -> None:
        res = run_error_analysis_smoke(injected_error_id="p3", injected_wrong_cluster=1)
        clean = res["clean_report"]
        self.assertEqual(clean["summary"]["error_count"], 0)
        self.assertEqual(clean["summary"]["correct_count"], 6)
        self.assertEqual(clean["error_rows"], [])

        report = res["injected_error_report"]
        summary = report["summary"]
        rows = report["error_rows"]
        self.assertEqual(summary["total_records"], 6)
        self.assertEqual(summary["correct_count"], 5)
        self.assertEqual(summary["error_count"], 1)
        self.assertEqual(len(rows), summary["error_count"])
        self.assertEqual(sum(summary["counts_by_reason"].values()), summary["error_count"])

        self.assertEqual(
            rows[0],
            {
                "record_id": "p3",
                "expected_value": 0,
                "predicted_value": 1,
                "reason_category": "deliberately_injected_wrong_prediction",
            },
        )
        reported_ids = {r["record_id"] for r in rows}
        self.assertEqual(reported_ids, {"p3"})
        for correct_id in ("p1", "p2", "p4", "p5", "p6"):
            self.assertNotIn(correct_id, reported_ids)

    def test_failure_cases_validation_and_leakage(self) -> None:
        with self.assertRaises(ValueError):
            validate_records([])

        with self.assertRaises(ValueError):
            validate_records([{"record_id": "p1", "x1": 0}])

        fixture = load_fixture()
        with self.assertRaises(ValueError):
            validate_splits(
                fixture["records"],
                {"train": ["p1", "p4"], "validation": ["p4", "p5"], "test": ["p3", "p6"]},
            )

        with self.assertRaises(ValueError):
            build_error_analysis_report(fixture["records"], [0, 0, 0], [0, 0, 0])

    def test_deliberate_expected_change_fails(self) -> None:
        res = run_error_analysis_smoke()
        with self.assertRaises(AssertionError):
            self.assertEqual(res["nearest_centroid_assignments"], [1, 1, 1, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
