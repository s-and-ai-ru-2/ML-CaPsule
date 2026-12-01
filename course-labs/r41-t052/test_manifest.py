import unittest

from fixture import FIXTURE_MANIFEST, SYNTHETIC_ROWS
from manifest import build_manifest, validate_manifest


RECORD_IDS = tuple(row["record_id"] for row in SYNTHETIC_ROWS)


class SplitManifestTests(unittest.TestCase):
    def test_exact_fixture_splits_are_stable_across_runs(self):
        first = build_manifest()
        second = build_manifest()

        self.assertEqual(first, FIXTURE_MANIFEST)
        self.assertEqual(first, second)
        validate_manifest(RECORD_IDS, first)

    def test_overlapping_ids_are_rejected(self):
        manifest = build_manifest()
        manifest["validation"] = ("r4", "r5")

        with self.assertRaisesRegex(ValueError, "overlaps train and validation"):
            validate_manifest(RECORD_IDS, manifest)

    def test_missing_and_unknown_ids_are_rejected(self):
        missing = build_manifest()
        missing["test"] = ()
        with self.assertRaisesRegex(ValueError, "split must not be empty"):
            validate_manifest(RECORD_IDS, missing)

        unknown = build_manifest()
        unknown["test"] = ("r7",)
        with self.assertRaisesRegex(ValueError, "unknown record ID"):
            validate_manifest(RECORD_IDS, unknown)

    def test_group_and_user_entities_cannot_cross_splits(self):
        groups = {record_id: record_id for record_id in RECORD_IDS}
        groups["r5"] = groups["r1"]
        with self.assertRaisesRegex(ValueError, "group .* crosses train and validation"):
            validate_manifest(RECORD_IDS, build_manifest(), groups=groups)

        users = {record_id: record_id for record_id in RECORD_IDS}
        users["r6"] = users["r2"]
        with self.assertRaisesRegex(ValueError, "user .* crosses train and test"):
            validate_manifest(RECORD_IDS, build_manifest(), users=users)

    def test_chronological_time_splits_accept_order_and_reject_leakage(self):
        times = {
            "r1": "2026-01-01",
            "r2": "2026-01-02",
            "r3": "2026-01-03",
            "r4": "2026-01-04",
            "r5": "2026-01-05",
            "r6": "2026-01-06",
        }
        validate_manifest(RECORD_IDS, build_manifest(), times=times)

        times["r5"] = "2026-01-04"
        with self.assertRaisesRegex(ValueError, "strictly chronological"):
            validate_manifest(RECORD_IDS, build_manifest(), times=times)

    def test_missing_group_and_time_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "group missing values"):
            validate_manifest(
                RECORD_IDS,
                build_manifest(),
                groups={"r1": "a"},
            )
        with self.assertRaisesRegex(ValueError, "time missing values"):
            validate_manifest(RECORD_IDS, build_manifest(), times={})

    def test_timezone_mixing_is_rejected(self):
        times = {
            "r1": "2026-01-01T00:00:00",
            "r2": "2026-01-02T00:00:00+00:00",
            "r3": "2026-01-03T00:00:00",
            "r4": "2026-01-04T00:00:00",
            "r5": "2026-01-05T00:00:00",
            "r6": "2026-01-06T00:00:00",
        }
        with self.assertRaisesRegex(ValueError, "timezone-aware or naive"):
            validate_manifest(RECORD_IDS, build_manifest(), times=times)


if __name__ == "__main__":
    unittest.main()
