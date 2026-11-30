"""Unit tests for leakage-free deterministic split manifests (R41-T042)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestImdbSplitLeakagePrevention(unittest.TestCase):
    """Offline, CPU-only tests for deterministic manifests and isolation guarantees."""

    def test_literal_synthetic_fixture_contract(self) -> None:
        payload = pipeline.load_fixture()
        self.assertTrue(payload["is_synthetic"])
        self.assertEqual(payload["fixture_label"], "synthetic_text_pipeline_fixture")
        self.assertIn("pipeline verification", payload["disclaimer"].lower())

        records = payload["records"]
        self.assertEqual([r["record_id"] for r in records], ["t1", "t2", "t3", "t4", "t5", "t6"])
        self.assertEqual(
            [r["text"] for r in records],
            ["red apple", "green apple", "blue sky", "dark sky", "red fruit", "blue cloud"],
        )
        self.assertEqual([r["label"] for r in records], [1, 1, 0, 0, 1, 0])

    def test_deterministic_disjoint_manifest_and_persistence(self) -> None:
        payload = pipeline.load_fixture()
        records = payload["records"]

        manifest_a = pipeline.build_split_manifest(records, seed=42)
        manifest_b = pipeline.build_split_manifest(list(reversed(records)), seed=42)

        self.assertEqual(manifest_a["splits"], manifest_b["splits"])
        self.assertEqual(manifest_a["manifest_digest"], manifest_b["manifest_digest"])
        self.assertEqual(
            manifest_a["evaluation_scope"],
            "pipeline_verification_only_not_real_world_performance",
        )

        train_set = set(manifest_a["splits"]["train"])
        val_set = set(manifest_a["splits"]["validation"])
        test_set = set(manifest_a["splits"]["test"])
        self.assertEqual(len(train_set) + len(val_set) + len(test_set), 6)
        self.assertTrue(train_set.isdisjoint(val_set))
        self.assertTrue(train_set.isdisjoint(test_set))
        self.assertTrue(val_set.isdisjoint(test_set))
        self.assertEqual(train_set | val_set | test_set, {"t1", "t2", "t3", "t4", "t5", "t6"})

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "manifest.json"
            pipeline.write_manifest(manifest_a, out_path)
            reloaded = json.loads(out_path.read_text(encoding="utf-8"))
            partitioned = pipeline.validate_split_manifest(records, reloaded)
            self.assertEqual(len(partitioned["train"]), 4)
            self.assertEqual(len(partitioned["validation"]), 1)
            self.assertEqual(len(partitioned["test"]), 1)

    def test_rejects_overlapping_record_ids_and_missing_records(self) -> None:
        records = pipeline.load_fixture()["records"]

        with self.assertRaises(pipeline.SplitLeakageError) as overlap_ctx:
            pipeline.validate_split_manifest(
                records,
                {
                    "splits": {
                        "train": ["t1", "t2", "t3", "t4"],
                        "validation": ["t4", "t5"],
                        "test": ["t6"],
                    }
                },
            )
        self.assertIn("Overlapping record_id 't4'", str(overlap_ctx.exception))

        with self.assertRaises(pipeline.SplitLeakageError) as missing_ctx:
            pipeline.validate_split_manifest(
                records,
                {
                    "splits": {
                        "train": ["t1", "t2", "t3"],
                        "validation": ["t5"],
                        "test": ["t6"],
                    }
                },
            )
        self.assertIn("missing from split manifest", str(missing_ctx.exception).lower())

    def test_group_and_user_isolation_preserved_and_leakage_rejected(self) -> None:
        base_records = pipeline.load_fixture()["records"]
        groups = ["uA", "uA", "uB", "uB", "uC", "uD"]
        grouped_records = [
            {**rec, "user_id": grp} for rec, grp in zip(base_records, groups)
        ]

        manifest = pipeline.build_split_manifest(grouped_records, seed=42)
        self.assertEqual(manifest["isolation_mode"], "group_isolated:user_id")
        partitioned = pipeline.validate_split_manifest(grouped_records, manifest)

        split_users = {
            split_name: {row["user_id"] for row in rows}
            for split_name, rows in partitioned.items()
        }
        self.assertTrue(split_users["train"].isdisjoint(split_users["validation"]))
        self.assertTrue(split_users["train"].isdisjoint(split_users["test"]))
        self.assertTrue(split_users["validation"].isdisjoint(split_users["test"]))

        # Deliberate group leakage: t1 (uA) in train and t2 (uA) in validation
        leaked_manifest = {
            "splits": {
                "train": ["t1", "t3", "t4", "t5"],
                "validation": ["t2"],
                "test": ["t6"],
            }
        }
        with self.assertRaises(pipeline.SplitLeakageError) as ctx:
            pipeline.validate_split_manifest(grouped_records, leaked_manifest)
        self.assertIn("Group leakage", str(ctx.exception))

    def test_chronological_time_series_splits_and_leakage_rejection(self) -> None:
        base_records = pipeline.load_fixture()["records"]
        timestamps = [
            "2026-01-03T00:00:00Z",
            "2026-01-01T00:00:00Z",
            "2026-01-05T00:00:00Z",
            "2026-01-02T00:00:00Z",
            "2026-01-06T00:00:00Z",
            "2026-01-04T00:00:00Z",
        ]
        ts_records = [
            {**rec, "timestamp": ts} for rec, ts in zip(base_records, timestamps)
        ]

        manifest = pipeline.build_split_manifest(ts_records, seed=42)
        self.assertEqual(manifest["isolation_mode"], "chronological")
        self.assertEqual(manifest["splits"]["train"], ["t2", "t4", "t1", "t6"])
        self.assertEqual(manifest["splits"]["validation"], ["t3"])
        self.assertEqual(manifest["splits"]["test"], ["t5"])

        # Deliberate temporal leakage: t5 (Jan 6) placed in train before t3 (Jan 5) in validation
        bad_time_manifest = {
            "splits": {
                "train": ["t2", "t4", "t1", "t5"],
                "validation": ["t3"],
                "test": ["t6"],
            }
        }
        with self.assertRaises(pipeline.SplitLeakageError) as ctx:
            pipeline.validate_split_manifest(ts_records, bad_time_manifest)
        self.assertIn("Chronological leakage", str(ctx.exception))

    def test_text_record_validation_and_logistic_regression_verification(self) -> None:
        with self.assertRaises(ValueError):
            pipeline.validate_text_records(
                [
                    {"record_id": "t1", "text": "red apple", "label": True},
                    {"record_id": "t2", "text": "blue sky", "label": 0},
                    {"record_id": "t3", "text": "dark sky", "label": 0},
                ]
            )

        report_a = pipeline.run_pipeline(seed=42)
        report_b = pipeline.run_pipeline(seed=42)
        self.assertEqual(report_a, report_b)
        self.assertEqual(
            report_a["evaluation_scope"],
            "pipeline_verification_only_not_real_world_performance",
        )
        self.assertEqual(report_a["metrics"]["train"]["count"], 4)
        self.assertEqual(report_a["metrics"]["validation"]["count"], 1)
        self.assertEqual(report_a["metrics"]["test"]["count"], 1)
        self.assertAlmostEqual(report_a["metrics"]["validation"]["accuracy"], 1.0, places=9)
        self.assertAlmostEqual(report_a["metrics"]["test"]["accuracy"], 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
