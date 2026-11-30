"""Unit tests for R41-T060 JSON-serialized text topic clustering pipeline."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (  # noqa: E402
    PREDICTION_TOLERANCE,
    fit_text_topic_model,
    load_fixture,
    load_model_json,
    partition_splits,
    predict,
    run_topic_pipeline,
    save_model_json,
)


class TestR41T060TextSerialization(unittest.TestCase):
    def test_literal_fixture_and_explicit_splits(self) -> None:
        fixture = load_fixture()
        self.assertTrue(fixture["is_synthetic"])
        records = fixture["records"]
        self.assertEqual([r["record_id"] for r in records], ["t1", "t2", "t3", "t4", "t5", "t6"])
        self.assertEqual(
            [r["text"] for r in records],
            ["red apple", "green apple", "blue sky", "dark sky", "red fruit", "blue cloud"],
        )
        self.assertEqual([r["label"] for r in records], [1, 1, 0, 0, 1, 0])

        splits = partition_splits(records, fixture["explicit_splits"])
        self.assertEqual([r["record_id"] for r in splits["train"]], ["t1", "t2", "t3", "t4"])
        self.assertEqual([r["record_id"] for r in splits["validation"]], ["t5"])
        self.assertEqual([r["record_id"] for r in splits["test"]], ["t6"])

    def test_save_reload_json_agrees_within_tolerance_without_training_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "topic_model.json"
            res = run_topic_pipeline(model_output_path=model_path)
            self.assertTrue(model_path.exists())
            reloaded_model = load_model_json(model_path)

            # Inference works standalone using only reloaded JSON and unlabelled records
            standalone = predict([{"record_id": "new_1", "text": "red apple"}], reloaded_model)
            self.assertEqual(standalone["predicted_labels"], [1])

        self.assertLessEqual(res["max_reload_prob_diff"], PREDICTION_TOLERANCE)
        self.assertEqual(
            res["validation"]["before_reload"]["predicted_labels"],
            res["validation"]["after_reload"]["predicted_labels"],
        )
        self.assertEqual(res["validation"]["after_reload"]["predicted_labels"], [1])
        self.assertEqual(
            res["test"]["before_reload"]["predicted_labels"],
            res["test"]["after_reload"]["predicted_labels"],
        )
        self.assertEqual(res["test"]["after_reload"]["predicted_labels"], [0])

    def test_schema_version_mismatch_and_pickle_rejected(self) -> None:
        fixture = load_fixture()
        splits = partition_splits(fixture["records"], fixture["explicit_splits"])
        model = fit_text_topic_model(splits["train"])

        with tempfile.TemporaryDirectory() as tmpdir:
            pkl_path = Path(tmpdir) / "unsafe.pkl"
            with self.assertRaises(ValueError):
                save_model_json(model, pkl_path)
            with self.assertRaises(ValueError):
                load_model_json(pkl_path)

            bad_ver_path = Path(tmpdir) / "bad_version.json"
            bad_model = copy.deepcopy(model)
            bad_model["schema_version"] = "2.0.0"
            bad_ver_path.write_text(json.dumps(bad_model), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model_json(bad_ver_path)

        with self.assertRaises(ValueError):
            predict([{"record_id": "x1"}], model)

        with self.assertRaises(ValueError):
            predict([{"record_id": "x1", "text": ""}], model)

        with self.assertRaises(ValueError):
            predict([{"record_id": "x1", "text": "red", "unexpected": 123}], model)

    def test_deliberate_expected_change_fails(self) -> None:
        res = run_topic_pipeline()
        with self.assertRaises(AssertionError):
            self.assertEqual(res["test"]["after_reload"]["predicted_labels"], [1])


if __name__ == "__main__":
    unittest.main()
