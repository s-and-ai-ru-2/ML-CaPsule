"""Unit tests for saved time-series pipeline interface (R41-T050)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline


class TestR41T050SavedPipeline(unittest.TestCase):
    """Offline, CPU-only, bounded tests for course-labs/r41-t050."""

    def test_literal_synthetic_fixture_and_chronological_splits(self) -> None:
        records = pipeline.load_fixture()
        self.assertEqual([r.record_id for r in records], [f"d{i}" for i in range(1, 11)])
        self.assertEqual(
            [r.value for r in records],
            [10.0, 12.0, 11.0, 13.0, 15.0, 14.0, 16.0, 18.0, 17.0, 19.0],
        )
        for rec in records:
            self.assertIn("deterministic_synthetic_fixture", rec.data_origin)

        splits = pipeline.split_chronological(records)
        self.assertEqual([r.record_id for r in splits["train"]], ["d1", "d2", "d3", "d4", "d5", "d6"])
        self.assertEqual([r.record_id for r in splits["validation"]], ["d7", "d8"])
        self.assertEqual([r.record_id for r in splits["test"]], ["d9", "d10"])

    def test_save_reload_json_equivalence_without_training_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_path = Path(tmpdir) / "saved_pipeline.json"
            result = pipeline.run_saved_pipeline_smoke(artifact_path, seed=42)

            # Deliberate failure hook for non-zero exit verification when requested.
            if os.environ.get("R41_T050_FORCE_FAILURE") == "1":
                self.assertEqual(result["max_before_after_diff"], 999.0)

            self.assertTrue(result["within_tolerance"])
            self.assertLessEqual(result["max_before_after_diff"], pipeline.PREDICTION_TOLERANCE)
            self.assertEqual(result["before_save"]["validation"], result["after_reload"]["validation"])
            self.assertEqual(result["before_save"]["test"], result["after_reload"]["test"])

            # Verify standalone inference from JSON file only (no fixture/training data needed)
            reloaded = pipeline.SavedTimeSeriesPipeline.load(artifact_path)
            standalone_preds = reloaded.predict(
                [
                    {"record_id": "d11", "timestamp": "2026-01-11"},
                    {"record_id": "d12", "timestamp": "2026-01-12"},
                ]
            )
            self.assertEqual(len(standalone_preds), 2)
            self.assertGreater(standalone_preds[1]["predicted_value"], standalone_preds[0]["predicted_value"])

            artifact_json = json.loads(artifact_path.read_text(encoding="utf-8"))
            self.assertFalse(artifact_json["requires_training_data_at_inference"])
            self.assertFalse(artifact_json["requires_credentials_at_inference"])
            self.assertEqual(artifact_json["schema_version"], pipeline.SCHEMA_VERSION)

    def test_rejects_untrusted_pickle_and_bad_artifact_extensions(self) -> None:
        records = pipeline.load_fixture()
        splits = pipeline.split_chronological(records)
        model = pipeline.SavedTimeSeriesPipeline(seed=42).fit(splits["train"])

        with tempfile.TemporaryDirectory() as tmpdir:
            pkl_path = Path(tmpdir) / "model.pkl"
            with self.assertRaises(pipeline.UnsafeSerializationError):
                model.save(pkl_path)
            pkl_path.write_bytes(b"\x80\x04\x95")
            with self.assertRaises(pipeline.UnsafeSerializationError):
                pipeline.SavedTimeSeriesPipeline.load(pkl_path)

            disguised_json = Path(tmpdir) / "disguised.json"
            disguised_json.write_bytes(b"\x80\x04\x95binary_pickle_payload")
            with self.assertRaises(pipeline.UnsafeSerializationError):
                pipeline.SavedTimeSeriesPipeline.load(disguised_json)

            txt_path = Path(tmpdir) / "model.txt"
            with self.assertRaises(pipeline.ArtifactSchemaError):
                model.save(txt_path)

    def test_rejects_schema_version_and_artifact_contract_mismatches(self) -> None:
        records = pipeline.load_fixture()
        splits = pipeline.split_chronological(records)
        model = pipeline.SavedTimeSeriesPipeline(seed=42).fit(splits["train"])

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_path = Path(tmpdir) / "saved_pipeline.json"
            model.save(artifact_path)
            payload = json.loads(artifact_path.read_text(encoding="utf-8"))

            bad_version = dict(payload)
            bad_version["schema_version"] = "2.0.0"
            bad_version_path = Path(tmpdir) / "bad_version.json"
            bad_version_path.write_text(json.dumps(bad_version), encoding="utf-8")
            with self.assertRaises(pipeline.SchemaVersionError):
                pipeline.SavedTimeSeriesPipeline.load(bad_version_path)

            bad_params = json.loads(json.dumps(payload))
            del bad_params["parameters"]["slope_std"]
            bad_params_path = Path(tmpdir) / "bad_params.json"
            bad_params_path.write_text(json.dumps(bad_params), encoding="utf-8")
            with self.assertRaises(pipeline.ArtifactSchemaError):
                pipeline.SavedTimeSeriesPipeline.load(bad_params_path)

            bad_input_schema = json.loads(json.dumps(payload))
            bad_input_schema["input_schema"]["required_fields"] = ["record_id"]
            bad_schema_path = Path(tmpdir) / "bad_schema.json"
            bad_schema_path.write_text(json.dumps(bad_input_schema), encoding="utf-8")
            with self.assertRaises(pipeline.ArtifactSchemaError):
                pipeline.SavedTimeSeriesPipeline.load(bad_schema_path)

    def test_rejects_invalid_inference_inputs_and_shuffled_splits(self) -> None:
        records = pipeline.load_fixture()
        splits = pipeline.split_chronological(records)
        model = pipeline.SavedTimeSeriesPipeline(seed=42).fit(splits["train"])

        # Missing required timestamp
        with self.assertRaises(pipeline.InputSchemaError):
            model.predict([{"record_id": "d7"}])

        # Invalid ISO date format
        with self.assertRaises(pipeline.InputSchemaError):
            model.predict([{"record_id": "d7", "timestamp": "07-01-2026"}])

        # Non-monotonic inference timestamps
        with self.assertRaises(pipeline.InputSchemaError):
            model.predict(
                [
                    {"record_id": "d8", "timestamp": "2026-01-08"},
                    {"record_id": "d7", "timestamp": "2026-01-07"},
                ]
            )

        # Shuffled records violate chronological split contract
        shuffled = list(records)
        shuffled[2], shuffled[7] = shuffled[7], shuffled[2]
        with self.assertRaises(pipeline.SplitOrderError):
            pipeline.split_chronological(shuffled)


if __name__ == "__main__":
    unittest.main()
