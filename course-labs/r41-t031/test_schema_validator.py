"""Unit tests for the (record_id, x1, x2) projection input schema validator."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from schema_validator import (
    SchemaValidationError,
    require_valid_projection_records,
    validate_projection_records,
)


class _DummyTensor:
    """Minimal duck-typed tensor object without external dependencies."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape
        self.ndim = len(shape)


class SchemaValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        fixture_path = LAB_DIR / "fixtures" / "collinear_fixture.json"
        with open(fixture_path, "r", encoding="utf-8") as handle:
            cls.fixture = json.load(handle)

    def test_valid_collinear_fixture_passes(self) -> None:
        report = validate_projection_records(self.fixture["records"])
        self.assertTrue(report.is_valid, msg=report.format_failures())
        self.assertEqual(report.total_records, 4)
        self.assertEqual(report.valid_count, 4)
        self.assertEqual(report.rejected_count, 0)
        self.assertEqual(report.failures, ())
        validated = require_valid_projection_records(self.fixture["records"])
        self.assertEqual([r.record_id for r in validated], [
            "collinear-01",
            "collinear-02",
            "collinear-03",
            "collinear-04",
        ])

    def test_missing_and_invalid_record_ids_report_exact_reasons(self) -> None:
        records = [
            {"x1": -2.0, "x2": -2.0},
            {"record_id": None, "x1": -1.0, "x2": -1.0},
            {"record_id": "", "x1": 1.0, "x2": 1.0},
            {"record_id": "   ", "x1": 2.0, "x2": 2.0},
            {"record_id": "bad\nid", "x1": 0.0, "x2": 0.0},
            {"record_id": 101, "x1": 0.0, "x2": 0.0},
            {"record_id": True, "x1": 0.0, "x2": 0.0},
        ]
        report = validate_projection_records(records)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.total_records, len(records))
        self.assertEqual(report.valid_count, 0)
        self.assertEqual(report.rejected_count, len(records))
        self.assertEqual(len(report.failures), len(records))
        for idx, failure in enumerate(report.failures):
            self.assertEqual(failure.record_index, idx)
            self.assertEqual(failure.field, "record_id")
            self.assertTrue(len(failure.reason) > 0)
        self.assertIn("missing required field", report.failures[0].reason)
        self.assertIn("null/None", report.failures[1].reason)
        self.assertIn("empty or whitespace-only", report.failures[2].reason)
        self.assertIn("empty or whitespace-only", report.failures[3].reason)
        self.assertIn("control characters", report.failures[4].reason)
        self.assertIn("string", report.failures[5].reason)
        self.assertIn("bool", report.failures[6].reason)

    def test_malformed_numeric_data_fails_with_specific_reasons(self) -> None:
        records = [
            {"record_id": "num-nan", "x1": math.nan, "x2": 1.0},
            {"record_id": "num-inf", "x1": 1.0, "x2": math.inf},
            {"record_id": "num-ninf", "x1": -math.inf, "x2": 1.0},
            {"record_id": "num-bool", "x1": True, "x2": False},
            {"record_id": "num-complex", "x1": complex(1.0, 2.0), "x2": 0.0},
            {"record_id": "num-none", "x1": 1.0, "x2": None},
        ]
        report = validate_projection_records(records)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.valid_count, 0)
        self.assertEqual(report.rejected_count, len(records))

        failures_by_id = [(f.record_id, f.field, f.reason) for f in report.failures]
        self.assertIn(("num-nan", "x1", "malformed numeric data: 'x1' is NaN"), failures_by_id)
        self.assertTrue(
            any(rid == "num-inf" and fld == "x2" and "Infinity" in rsn for rid, fld, rsn in failures_by_id)
        )
        self.assertTrue(
            any(rid == "num-ninf" and fld == "x1" and "Infinity" in rsn for rid, fld, rsn in failures_by_id)
        )
        # num-bool has TWO invalid numeric fields; both must be reported.
        bool_fields = [fld for rid, fld, rsn in failures_by_id if rid == "num-bool" and "boolean" in rsn]
        self.assertEqual(bool_fields, ["x1", "x2"])
        self.assertTrue(
            any(rid == "num-complex" and fld == "x1" and "complex" in rsn for rid, fld, rsn in failures_by_id)
        )
        self.assertTrue(
            any(rid == "num-none" and fld == "x2" and "None" in rsn for rid, fld, rsn in failures_by_id)
        )

    def test_malformed_text_data_fails_with_specific_reasons(self) -> None:
        records = [
            {"record_id": "txt-word", "x1": "not_a_number", "x2": 1.0},
            {"record_id": "txt-empty", "x1": 1.0, "x2": "   "},
            {"record_id": "txt-numstr", "x1": "1.5", "x2": 2.0},
            {"record_id": "bad\ud800surrogate", "x1": 1.0, "x2": 2.0},
        ]
        report = validate_projection_records(records)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.rejected_count, 4)
        self.assertEqual(report.failures[0].record_id, "txt-word")
        self.assertEqual(report.failures[0].field, "x1")
        self.assertIn("malformed text data", report.failures[0].reason)
        self.assertEqual(report.failures[1].record_id, "txt-empty")
        self.assertEqual(report.failures[1].field, "x2")
        self.assertIn("empty/whitespace", report.failures[1].reason)
        self.assertEqual(report.failures[2].record_id, "txt-numstr")
        self.assertEqual(report.failures[2].field, "x1")
        self.assertIn("malformed text data", report.failures[2].reason)
        self.assertEqual(report.failures[3].field, "record_id")
        self.assertIn("Unicode surrogates", report.failures[3].reason)

    def test_malformed_tensor_data_fails_with_specific_reasons(self) -> None:
        records = [
            {"record_id": "ten-list", "x1": [1.0, 2.0], "x2": 1.0},
            {"record_id": "ten-nested", "x1": 1.0, "x2": [[1.0, 2.0], [3.0, 4.0]]},
            {"record_id": "ten-tuple", "x1": (1.0,), "x2": 2.0},
            {"record_id": "ten-duck", "x1": _DummyTensor((2, 2)), "x2": 2.0},
            {"record_id": _DummyTensor((1,)), "x1": 1.0, "x2": 2.0},
        ]
        report = validate_projection_records(records)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.rejected_count, len(records))
        for failure in report.failures:
            self.assertIn("tensor", failure.reason)
        self.assertEqual(report.failures[0].record_id, "ten-list")
        self.assertEqual(report.failures[0].field, "x1")
        self.assertEqual(report.failures[1].record_id, "ten-nested")
        self.assertEqual(report.failures[1].field, "x2")
        self.assertEqual(report.failures[3].record_id, "ten-duck")
        self.assertIn("shape=(2, 2)", report.failures[3].reason)
        self.assertEqual(report.failures[4].field, "record_id")

    def test_duplicate_record_id_and_mixed_batch_never_silently_dropped(self) -> None:
        records = [
            {"record_id": "dup-01", "x1": -2.0, "x2": -2.0},
            {"record_id": "ok-02", "x1": -1.0, "x2": -1.0},
            {"record_id": "dup-01", "x1": 1.0, "x2": 1.0},
            {"record_id": "bad-03", "x1": "bad", "x2": [1, 2]},
            {"record_id": "ok-04", "x1": 2.0, "x2": 2.0},
        ]
        report = validate_projection_records(records)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.total_records, 5)
        self.assertEqual(report.valid_count, 3)
        self.assertEqual(report.rejected_count, 2)
        self.assertEqual(report.valid_count + report.rejected_count, report.total_records)

        # Duplicate at index 2 and two field failures on bad-03 at index 3 must all be reported.
        self.assertEqual(len(report.failures), 3)
        dup_failure = report.failures[0]
        self.assertEqual(dup_failure.record_index, 2)
        self.assertEqual(dup_failure.record_id, "dup-01")
        self.assertEqual(dup_failure.field, "record_id")
        self.assertIn("duplicate record_id", dup_failure.reason)
        self.assertIn("index 0", dup_failure.reason)

        bad_failures = [f for f in report.failures if f.record_id == "bad-03"]
        self.assertEqual([(f.field, f.record_index) for f in bad_failures], [("x1", 3), ("x2", 3)])

        with self.assertRaises(SchemaValidationError) as ctx:
            require_valid_projection_records(records)
        msg = str(ctx.exception)
        self.assertIn("dup-01", msg)
        self.assertIn("bad-03", msg)

    def test_missing_fields_unexpected_fields_and_non_mapping_records(self) -> None:
        records = [
            {"record_id": "missing-xy"},
            {"record_id": "typo-x2", "x1": 1.0, "x_2": 2.0},
            ["not-a-dict", 1.0, 2.0],
        ]
        report = validate_projection_records(records)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.rejected_count, 3)
        self.assertEqual(
            [(f.record_index, f.record_id, f.field) for f in report.failures],
            [
                (0, "missing-xy", "x1"),
                (0, "missing-xy", "x2"),
                (1, "typo-x2", "x2"),
                (1, "typo-x2", "x_2"),
                (2, None, "<record>"),
            ],
        )

    def test_empty_batch_and_single_mapping_rejection(self) -> None:
        empty_report = validate_projection_records([])
        self.assertFalse(empty_report.is_valid)
        self.assertEqual(len(empty_report.batch_failures), 1)
        self.assertEqual(empty_report.batch_failures[0].field, "<batch>")

        with self.assertRaises(TypeError):
            validate_projection_records({"record_id": "single", "x1": 1.0, "x2": 2.0})


if __name__ == "__main__":
    unittest.main()
