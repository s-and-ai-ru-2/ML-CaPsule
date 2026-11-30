"""Unit tests for configuration reproducibility & feature selection (R41-T047)."""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline


class TestR41T047ConfigReproducibility(unittest.TestCase):
    """Offline, CPU-only, bounded tests for course-labs/r41-t047."""

    def test_literal_synthetic_fixture_schema_and_values(self) -> None:
        records = pipeline.load_fixture()
        self.assertEqual(len(records), 8)
        self.assertEqual([r.x1 for r in records], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        self.assertEqual([r.x2 for r in records], [1.0] * 8)
        self.assertEqual([r.label for r in records], [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual([r.record_id for r in records], [f"rec-0{i}" for i in range(8)])
        self.assertEqual(
            [r.group_id for r in records],
            ["grp-0", "grp-1", "grp-2", "grp-3", "grp-0", "grp-1", "grp-2", "grp-3"],
        )
        for rec in records:
            self.assertIn("synthetic", rec.data_origin.lower())

    def test_reloaded_config_reconstructs_same_split_and_predictions(self) -> None:
        original_cfg = pipeline.load_config(pipeline.DEFAULT_CONFIG_PATH)
        first_run = pipeline.run_from_config(original_cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            copy_path = Path(tmpdir) / "reloaded_config.json"
            pipeline.serialize_config(original_cfg, copy_path)
            reloaded_cfg = pipeline.load_config(copy_path)

        self.assertEqual(original_cfg, reloaded_cfg)
        self.assertEqual(original_cfg.digest(), reloaded_cfg.digest())

        second_run = pipeline.run_from_config(reloaded_cfg)
        self.assertEqual(first_run, second_run)

        # Deliberate failure hook for non-zero exit verification when requested.
        if os.environ.get("R41_T047_FORCE_FAILURE") == "1":
            self.assertEqual(first_run["selected_features"], ["nonexistent_feature"])

        self.assertEqual(first_run["schema_version"], "1.0.0")
        self.assertEqual(first_run["seed"], 42)
        self.assertEqual(first_run["feature_ordering"], ["x1", "x2"])
        self.assertEqual(first_run["selected_features"], ["x1"])
        self.assertIn("python_version", first_run["recorded_environment_versions"])
        self.assertIn("platform", first_run["recorded_environment_versions"])

        self.assertEqual(first_run["splits"]["train"]["record_ids"], ["rec-00", "rec-01", "rec-04", "rec-05"])
        self.assertEqual(first_run["splits"]["validation"]["record_ids"], ["rec-02", "rec-06"])
        self.assertEqual(first_run["splits"]["test"]["record_ids"], ["rec-03", "rec-07"])
        self.assertEqual(first_run["splits"]["train"]["predictions"], [0, 0, 1, 1])
        self.assertEqual(first_run["splits"]["validation"]["predictions"], [0, 1])
        self.assertEqual(first_run["splits"]["test"]["predictions"], [1, 1])

        for split_name, expected_len in (("train", 4), ("validation", 2), ("test", 2)):
            part = first_run["splits"][split_name]
            self.assertEqual(part["prediction_shape"], [expected_len])
            self.assertEqual(part["probability_shape"], [expected_len, 2])
            self.assertTrue(math.isfinite(part["log_loss"]))

    def test_rejects_unknown_config_fields_and_bad_schema_version(self) -> None:
        base = pipeline.build_default_config().to_dict()

        unknown_top = copy.deepcopy(base)
        unknown_top["unexpected_field"] = True
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.validate_config_dict(unknown_top)

        unknown_nested = copy.deepcopy(base)
        unknown_nested["algorithm_settings"]["mystery_param"] = 123
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.validate_config_dict(unknown_nested)

        bad_schema = copy.deepcopy(base)
        bad_schema["schema_version"] = "9.9.9"
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.validate_config_dict(bad_schema)

    def test_rejects_contradictory_settings_and_split_leakage(self) -> None:
        base = pipeline.build_default_config().to_dict()

        # top_k exceeds len(feature_ordering)
        too_many_k = copy.deepcopy(base)
        too_many_k["algorithm_settings"]["top_k"] = 3
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.validate_config_dict(too_many_k)

        # Duplicate feature in feature_ordering
        dup_feat = copy.deepcopy(base)
        dup_feat["feature_ordering"] = ["x1", "x1"]
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.validate_config_dict(dup_feat)

        # Overlapping group_id across train and test
        leaky_splits = copy.deepcopy(base)
        leaky_splits["split_ids"]["test"]["group_ids"] = ["grp-0"]
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.validate_config_dict(leaky_splits)

        # Contradictory min_variance filters out constant x2 so top_k=2 cannot succeed
        impossible_k = copy.deepcopy(base)
        impossible_k["algorithm_settings"]["top_k"] = 2
        cfg = pipeline.validate_config_dict(impossible_k)
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.run_from_config(cfg)

    def test_rejects_incompatible_input_shape(self) -> None:
        cfg = pipeline.build_default_config()
        records = pipeline.load_fixture()
        splits = pipeline.reconstruct_splits(records, cfg)
        model = pipeline.ReproducibleFeatureSelectionPipeline(cfg).fit(splits["train"])

        # Wrong feature vector width (1 instead of 2, or 3 instead of 2)
        with self.assertRaises(pipeline.InputShapeError):
            model.predict([(0.0,)])
        with self.assertRaises(pipeline.InputShapeError):
            model.predict_proba([(0.0, 1.0, 2.0)])

        # Missing required CSV feature column
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_csv = Path(tmpdir) / "bad_shape.csv"
            bad_csv.write_text("record_id,group_id,x1,label\nr0,g0,0,0\n", encoding="utf-8")
            with self.assertRaises(pipeline.InputShapeError):
                pipeline.load_fixture(bad_csv, required_features=cfg.feature_ordering)

    def test_rejects_oversized_fixture_and_unfitted_predict(self) -> None:
        cfg = pipeline.build_default_config()
        unfitted = pipeline.ReproducibleFeatureSelectionPipeline(cfg)
        with self.assertRaises(RuntimeError):
            unfitted.predict([(0.0, 1.0)])

        with tempfile.TemporaryDirectory() as tmpdir:
            big_csv = Path(tmpdir) / "oversized.csv"
            lines = ["record_id,group_id,x1,x2,label,data_origin"]
            for i in range(33):
                lines.append(f"rec-{i:02d},grp-{i % 4},{i},1,{i % 2},synthetic_smoke_fixture")
            big_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(pipeline.InputShapeError):
                pipeline.load_fixture(big_csv)

    def test_config_file_on_disk_matches_canonical_contract(self) -> None:
        raw = json.loads(pipeline.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        cfg = pipeline.validate_config_dict(raw)
        self.assertEqual(cfg.feature_ordering, ("x1", "x2"))
        self.assertEqual(cfg.algorithm_settings.top_k, 1)


if __name__ == "__main__":
    unittest.main()
