"""Unit tests for R41-T032 deterministic split manifest and fixed-centroid k-means checks."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from pipeline import (
    BoundedKMeans,
    SplitManifestError,
    assign_nearest_centroids,
    build_deterministic_split_manifest,
    generate_synthetic_grouped_records,
    load_fixture,
    run_bounded_pipeline,
    validate_split_manifest,
    write_split_manifest,
)


class SeedsKMeansFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = load_fixture()

    def test_fixture_is_explicitly_labeled_synthetic(self) -> None:
        self.assertEqual(self.fixture["data_origin"], "synthetic")
        self.assertTrue(self.fixture["is_synthetic"])
        self.assertTrue(self.fixture["pipeline_verification_only"])
        self.assertFalse(self.fixture["real_dataset_substitute"])
        self.assertIn("pipeline verification", self.fixture["disclaimer"].lower())

    def test_six_points_fixed_centroid_assignments(self) -> None:
        records = self.fixture["records"]
        centroids = self.fixture["fixed_centroids"]
        expected = self.fixture["expected_nearest_centroid_assignments"]
        self.assertEqual(len(records), 6)
        self.assertEqual(centroids, [[0.0, 0.0], [5.0, 5.0]])
        self.assertEqual(expected, [0, 0, 0, 1, 1, 1])

        actual = assign_nearest_centroids(records, centroids)
        self.assertEqual(actual, expected)


class SplitManifestIsolationTests(unittest.TestCase):
    def test_repeated_runs_produce_identical_disjoint_manifest(self) -> None:
        records = generate_synthetic_grouped_records(seed=42)
        m1 = build_deterministic_split_manifest(records, seed=42, mode="group")
        m2 = build_deterministic_split_manifest(records, seed=42, mode="group")

        self.assertEqual(m1["splits"], m2["splits"])
        self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])

        s_train = set(m1["splits"]["train"])
        s_val = set(m1["splits"]["validation"])
        s_test = set(m1["splits"]["test"])
        self.assertTrue(s_train.isdisjoint(s_val))
        self.assertTrue(s_train.isdisjoint(s_test))
        self.assertTrue(s_val.isdisjoint(s_test))
        self.assertEqual(len(s_train) + len(s_val) + len(s_test), len(records))

    def test_manifest_writes_exact_record_ids(self) -> None:
        records = self.load_standard_fixture_without_groups()
        manifest = build_deterministic_split_manifest(records, seed=42, mode="standard")
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "split_manifest.json"
            written_path = write_split_manifest(manifest, out_path)
            loaded = json.loads(written_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["splits"], manifest["splits"])
            all_ids = (
                loaded["splits"]["train"]
                + loaded["splits"]["validation"]
                + loaded["splits"]["test"]
            )
            self.assertEqual(sorted(all_ids), sorted(r["record_id"] for r in records))

    def load_standard_fixture_without_groups(self) -> list[dict]:
        fixture = load_fixture()
        return [
            {"record_id": r["record_id"], "x1": r["x1"], "x2": r["x2"]}
            for r in fixture["records"]
        ]

    def test_rejects_overlapping_record_ids(self) -> None:
        records = self.load_standard_fixture_without_groups()
        manifest = build_deterministic_split_manifest(records, seed=42, mode="standard")
        corrupted = copy.deepcopy(manifest)
        # Intentionally duplicate a train record_id into test
        leaked_id = corrupted["splits"]["train"][0]
        corrupted["splits"]["test"].append(leaked_id)
        with self.assertRaises(SplitManifestError) as ctx:
            validate_split_manifest(records, corrupted)
        self.assertIn("overlap", str(ctx.exception).lower())

    def test_group_and_user_isolation_rejects_cross_split_group(self) -> None:
        records = generate_synthetic_grouped_records(seed=42)
        manifest = build_deterministic_split_manifest(records, seed=42, mode="group")

        by_id = {r["record_id"]: r for r in records}
        train_groups = {by_id[rid]["group_id"] for rid in manifest["splits"]["train"]}
        val_groups = {by_id[rid]["group_id"] for rid in manifest["splits"]["validation"]}
        test_groups = {by_id[rid]["group_id"] for rid in manifest["splits"]["test"]}
        self.assertTrue(train_groups.isdisjoint(val_groups))
        self.assertTrue(train_groups.isdisjoint(test_groups))
        self.assertTrue(val_groups.isdisjoint(test_groups))

        # Now move one record from a group in train into test -> group leakage must fail
        leaked = copy.deepcopy(manifest)
        moved_id = leaked["splits"]["train"].pop()
        leaked["splits"]["test"].append(moved_id)
        with self.assertRaises(SplitManifestError) as ctx:
            validate_split_manifest(records, leaked)
        self.assertIn("group leakage", str(ctx.exception).lower())

    def test_chronological_split_and_rejects_out_of_order_timestamps(self) -> None:
        fixture = load_fixture()
        records = [
            {
                "record_id": r["record_id"],
                "x1": r["x1"],
                "x2": r["x2"],
                "timestamp": r["timestamp"],
            }
            for r in fixture["records"]
        ]
        manifest = build_deterministic_split_manifest(
            records, seed=42, ratios=(0.5, 0.25, 0.25), mode="chronological"
        )
        by_id = {r["record_id"]: r for r in records}
        train_ts = [by_id[rid]["timestamp"] for rid in manifest["splits"]["train"]]
        val_ts = [by_id[rid]["timestamp"] for rid in manifest["splits"]["validation"]]
        test_ts = [by_id[rid]["timestamp"] for rid in manifest["splits"]["test"]]
        self.assertLess(max(train_ts), min(val_ts))
        self.assertLess(max(val_ts), min(test_ts))

        # Swap an early train ID with a late test ID -> chronological leakage must fail
        corrupted = copy.deepcopy(manifest)
        corrupted["splits"]["train"][0], corrupted["splits"]["test"][-1] = (
            corrupted["splits"]["test"][-1],
            corrupted["splits"]["train"][0],
        )
        with self.assertRaises(SplitManifestError) as ctx:
            validate_split_manifest(records, corrupted, require_chronological=True)
        self.assertIn("chronological leakage", str(ctx.exception).lower())

    def test_train_only_kmeans_fit_independent_of_held_out_data(self) -> None:
        res_clean = run_bounded_pipeline(seed=42, mode="group")
        records = generate_synthetic_grouped_records(seed=42)
        manifest = res_clean["manifest"]
        by_id = {r["record_id"]: copy.deepcopy(r) for r in records}

        # Perturb held-out test coordinates wildly; train-fitted centroids must be identical.
        for rid in manifest["splits"]["test"]:
            by_id[rid]["x1"] = 9999.0
            by_id[rid]["x2"] = -9999.0

        train_recs = [by_id[rid] for rid in manifest["splits"]["train"]]
        km_perturbed = BoundedKMeans(n_clusters=2, seed=42).fit(train_recs)
        self.assertEqual([list(c) for c in km_perturbed.centroids_], res_clean["centroids"])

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
