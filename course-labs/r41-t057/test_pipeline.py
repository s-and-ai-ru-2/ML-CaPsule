"""Unit tests for R41-T057 serializable time-series configuration and regression pipeline."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (  # noqa: E402
    load_config,
    load_fixture,
    run_regression_pipeline,
    save_config,
    validate_config,
    validate_records,
)


class TestR41T057ConfigAndRegression(unittest.TestCase):
    def test_literal_fixture_and_chronological_splits(self) -> None:
        fixture = load_fixture()
        self.assertTrue(fixture["is_synthetic"])
        records = fixture["records"]
        self.assertEqual([r["record_id"] for r in records], [f"d{i}" for i in range(1, 11)])
        self.assertEqual([r["value"] for r in records], [10, 12, 11, 13, 15, 14, 16, 18, 17, 19])

        cfg = load_config(records=records)
        self.assertEqual(cfg["split_ids"]["train"], ["d1", "d2", "d3", "d4", "d5", "d6"])
        self.assertEqual(cfg["split_ids"]["validation"], ["d7", "d8"])
        self.assertEqual(cfg["split_ids"]["test"], ["d9", "d10"])
        self.assertFalse(cfg["algorithm_settings"]["shuffle"])

    def test_reloaded_config_reconstructs_exact_split_and_predictions(self) -> None:
        original = run_regression_pipeline()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = Path(tmpdir) / "reloaded_config.json"
            save_config(original["config"], tmp_cfg)
            reloaded = run_regression_pipeline(config_path=tmp_cfg)

        self.assertEqual(original["splits"], reloaded["splits"])
        self.assertEqual(original["weights"], reloaded["weights"])
        self.assertEqual(original["validation"]["predicted_values"], reloaded["validation"]["predicted_values"])
        self.assertEqual(original["test"]["predicted_values"], reloaded["test"]["predicted_values"])
        self.assertEqual(original["test"]["prediction_shape"], [2])

    def test_rejects_unknown_field_and_contradictory_settings(self) -> None:
        records = load_fixture()["records"]
        base_cfg = load_config(records=records)

        unknown_top = copy.deepcopy(base_cfg)
        unknown_top["unexpected_field"] = True
        with self.assertRaises(ValueError):
            validate_config(unknown_top, records=records)

        shuffled = copy.deepcopy(base_cfg)
        shuffled["algorithm_settings"]["shuffle"] = True
        with self.assertRaises(ValueError):
            validate_config(shuffled, records=records)

        bad_version = copy.deepcopy(base_cfg)
        bad_version["schema_version"] = "9.9.9"
        with self.assertRaises(ValueError):
            validate_config(bad_version, records=records)

        overlapping = copy.deepcopy(base_cfg)
        overlapping["split_ids"]["validation"] = ["d6", "d8"]
        with self.assertRaises(ValueError):
            validate_config(overlapping, records=records)

    def test_rejects_incompatible_input_shape(self) -> None:
        records = load_fixture()["records"]
        cfg = load_config(records=records)

        with self.assertRaises(ValueError):
            validate_config(cfg, records=records[:8])

        bad_row = copy.deepcopy(records)
        bad_row[0]["extra_col"] = 99
        with self.assertRaises(ValueError):
            validate_records(bad_row)

    def test_deliberate_expected_change_fails(self) -> None:
        result = run_regression_pipeline()
        with self.assertRaises(AssertionError):
            self.assertEqual(result["test"]["predicted_values"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
